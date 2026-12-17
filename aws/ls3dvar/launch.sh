#!/usr/bin/env bash
# aws/ls3dvar/launch.sh: run one LS-3DVar case (e.g. the Florida panhandle) on a GPU EC2 instance.
#
# Run from a checkout of this repo on your workstation, signed in with SSO or a named profile
# (no access keys):   aws sso login --profile mantari
#
#   aws/ls3dvar/launch.sh --case fl_panhandle_20261124                   # blocks (default)
#   aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --control pca     # hybrid PCA
#   aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --control pca --env "SIGMA_B=3 CORR_LENGTH=2"
#   aws/ls3dvar/launch.sh --cycle "2026-11-20T12 2026-11-20T17" --env "DOMAIN=fl_panhandle HOLDOUT=0/5"
#
# It uploads this checkout's code (wxldas/ docker/ cases/ scripts/realtime/), launches one instance
# with aws/ls3dvar/user_data.body.sh, and returns. The instance pulls the wxdas bundle (image, weights,
# example data) from S3, runs the case in the container with this code mounted over the image's copy,
# copies the results to S3 and terminates itself. Nothing in this repo or on the instance holds
# credentials: the instance uses its IAM instance profile.
#
# Options [defaults]:
#   --case NAME            preset in cases/NAME.env                     (or --cycle)
#   --cycle "START END"    explicit period, YYYY-MM-DDTHH; set DOMAIN with --env
#   --control blocks|pca   analysis control vector                     [blocks]
#   --env "K=V K=V"        extra container settings: SIGMA_B NMODES CORR_LENGTH LATENT_SEA_WEIGHT EOF_FILE HOLDOUT
#                          LEADS VERIFY EXP_NAME ASOS_SKIP_SYNC ...; also SYNC_NPZ=1 (copy forecast
#                          npz to S3) and FIGS=0 (skip make_slide_figs)
#   --bundle-s3 URI        wxdas bundle: a .tar/.tar.gz or a prefix     [s3://mantari-cast1/wxdas_df24c0f.tar]
#   --data-seed NAME       bundle data folder to start from; its staged hours are reused
#                          [ls3dvar-fl for fl_* cases, ls3dvar-socal for socal*, else none]
#   --out-s3 URI           results prefix                               [s3://mantari-cast1/ls3dvar-runs]
#   --instance-type TYPE   GPU instance                                 [g5.xlarge: A10G 24 GB]
#   --instance-profile N   IAM instance profile                         [hrrrcast-runner]
#   --profile NAME         AWS CLI profile                              [$AWS_PROFILE or mantari]
#   --region REGION                                                     [us-east-1]
#   --volume-size GB       root EBS                                     [300]
#   --max-hours H          watchdog: the instance stops after H hours   [6]
#   --key-name NAME        EC2 key pair, for SSH debugging              [none]
#   --subnet-id ID / --security-group-ids IDS                           [account defaults]
#   --keep                 don't terminate when done (watchdog still applies)
#   --dry-run              print the plan and the user-data; launch nothing
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CASE="" CYCLE="" CONTROL=blocks RUN_ENV=""
BUNDLE_S3=s3://mantari-cast1/wxdas_df24c0f.tar
DATA_SEED=auto
OUT_BASE=s3://mantari-cast1/ls3dvar-runs
ITYPE=g5.xlarge IPROFILE=hrrrcast-runner REGION=us-east-1 VOLUME=300 MAX_HOURS=6
KEY="" SUBNET="" SGS="" KEEP=0 DRY=0
PROFILE=${AWS_PROFILE:-mantari}

die() { echo "error: $*" >&2; exit 1; }
while [[ $# -gt 0 ]]; do
  case $1 in
    --case) CASE=$2; shift 2 ;;
    --cycle) CYCLE=$2; shift 2 ;;
    --control) CONTROL=$2; shift 2 ;;
    --env) RUN_ENV="$RUN_ENV $2"; shift 2 ;;
    --bundle-s3) BUNDLE_S3=$2; shift 2 ;;
    --data-seed) DATA_SEED=$2; shift 2 ;;
    --out-s3) OUT_BASE=${2%/}; shift 2 ;;
    --instance-type) ITYPE=$2; shift 2 ;;
    --instance-profile) IPROFILE=$2; shift 2 ;;
    --profile) PROFILE=$2; shift 2 ;;
    --region) REGION=$2; shift 2 ;;
    --volume-size) VOLUME=$2; shift 2 ;;
    --max-hours) MAX_HOURS=$2; shift 2 ;;
    --key-name) KEY=$2; shift 2 ;;
    --subnet-id) SUBNET=$2; shift 2 ;;
    --security-group-ids) SGS=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done
[[ -n $CASE || -n $CYCLE ]] || die "give --case NAME or --cycle \"START END\""
[[ -z $CASE || -f $REPO/cases/$CASE.env ]] || die "no cases/$CASE.env (have: $(ls "$REPO/cases" | sed 's/\.env$//' | xargs))"
[[ $CONTROL == blocks || $CONTROL == pca || $CONTROL == hybrid ]] || die "--control blocks|pca"
[[ $CONTROL == hybrid ]] && CONTROL=pca
for kv in $RUN_ENV; do [[ $kv =~ ^[A-Z_][A-Z0-9_]*=[^\'\"\ ]*$ ]] || die "--env: bad item '$kv' (NAME=value, no quotes/spaces)"; done
if [[ $DATA_SEED == auto ]]; then
  case ${CASE:-x} in fl_*) DATA_SEED=ls3dvar-fl ;; socal*) DATA_SEED=ls3dvar-socal ;; *) DATA_SEED="" ;; esac
fi
export AWS_PROFILE=$PROFILE AWS_DEFAULT_REGION=$REGION
command -v aws >/dev/null || die "aws CLI not found"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME=${CASE:-cycle}_${CONTROL}
RUN_ID=${NAME}_${STAMP}
OUT_S3=$OUT_BASE/$RUN_ID
CODE_S3=$OUT_S3/code.tar.gz
VERSION="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo nogit)$(git -C "$REPO" diff --quiet 2>/dev/null || echo +dirty)"

# ---- preflight (read-only) ---------------------------------------------------
echo "[preflight] profile=$PROFILE region=$REGION"
aws sts get-caller-identity --query Arn --output text \
  || die "not signed in: aws sso login --profile $PROFILE"
aws s3 ls "$BUNDLE_S3" >/dev/null || die "bundle not readable: $BUNDLE_S3"
OUT_BUCKET=$(echo "${OUT_BASE#s3://}" | cut -d/ -f1)
aws s3api head-bucket --bucket "$OUT_BUCKET" || die "output bucket not reachable: $OUT_BUCKET"
aws iam get-instance-profile --instance-profile-name "$IPROFILE" >/dev/null 2>&1 \
  || echo "[preflight] WARNING: can't read instance profile $IPROFILE (it may still exist; the launch will tell)"
AMI=$(aws ssm get-parameter --region "$REGION" \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query Parameter.Value --output text) || die "AMI lookup failed"

# ---- user-data: settings block + body ----------------------------------------
UD=$(mktemp); trap 'rm -f "$UD" "${CODE_TGZ:-}"' EXIT
{
  echo "#!/bin/bash"
  for v in RUN_ID BUNDLE_S3 CODE_S3 OUT_S3 CASE CONTROL DATA_SEED MAX_HOURS; do
    printf 'export %s=%q\n' "$v" "${!v}"
  done
  printf 'export CYCLE_ARGS=%q RUN_ENV=%q KEEP_INSTANCE=%q\n' "$CYCLE" "${RUN_ENV# }" "$KEEP"
  cat "$REPO/aws/ls3dvar/user_data.body.sh"
} > "$UD"
(( $(wc -c < "$UD") < 16000 )) || die "user-data over 16 KB"

cat <<EOF

  run id      $RUN_ID
  code        $REPO  ($VERSION)  -> $CODE_S3
  what        ${CASE:+case $CASE}${CYCLE:+cycle $CYCLE}   control=$CONTROL   env:${RUN_ENV:- none}
  bundle      $BUNDLE_S3   data seed: ${DATA_SEED:-none} (staged from scratch if the bundle has no such folder)
  instance    $ITYPE  $AMI  profile $IPROFILE  ${VOLUME} GB  watchdog ${MAX_HOURS} h  $([[ $KEEP == 1 ]] && echo keep || echo terminate)
  results     $OUT_S3/
EOF
if [[ $DRY == 1 ]]; then echo; echo "--- user-data (dry run, nothing launched) ---"; cat "$UD"; exit 0; fi

# ---- code ---------------------------------------------------------------------
CODE_TGZ=$(mktemp --suffix .tar.gz); VDIR=$(mktemp -d)
echo "$VERSION $STAMP" > "$VDIR/CODE_VERSION"
tar -czf "$CODE_TGZ" --exclude '__pycache__' --exclude '*.pyc' \
    -C "$VDIR" CODE_VERSION -C "$REPO" wxldas run docker cases scripts/realtime
rm -rf "$VDIR"
aws s3 cp --only-show-errors "$CODE_TGZ" "$CODE_S3"

# ---- launch -------------------------------------------------------------------
ARGS=(--region "$REGION" --image-id "$AMI" --instance-type "$ITYPE"
      --iam-instance-profile "Name=$IPROFILE"
      --instance-initiated-shutdown-behavior terminate
      --metadata-options "HttpTokens=required,HttpEndpoint=enabled"
      --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]"
      --user-data "file://$UD"
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ls3dvar-$NAME},{Key=Project,Value=ls3dvar},{Key=RunId,Value=$RUN_ID}]"
      --count 1 --query 'Instances[0].InstanceId' --output text)
[[ -n $KEY ]] && ARGS+=(--key-name "$KEY")
[[ -n $SUBNET ]] && ARGS+=(--subnet-id "$SUBNET")
[[ -n $SGS ]] && ARGS+=(--security-group-ids $SGS)
IID=$(aws ec2 run-instances "${ARGS[@]}") || die "launch failed (capacity: try --instance-type g6.xlarge or another --subnet-id)"

cat <<EOF

launched $IID
  status     aws s3 cp $OUT_S3/status.txt -        (running | success | failed(rc=N))
  log        aws s3 cp $OUT_S3/run.log -           (uploaded at the end; live: SSH or SSM)
  live log   aws ssm start-session --target $IID   then: sudo tail -f /var/log/ls3dvar-run.log
  results    aws s3 sync $OUT_S3/ ./$RUN_ID/
  stop now   aws ec2 terminate-instances --instance-ids $IID
EOF
