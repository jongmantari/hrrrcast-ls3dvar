# aws/ls3dvar/user_data.body.sh: first-boot script for one LS-3DVar container run on EC2.
#
# launch.sh prepends a block of `export NAME=value` lines (the run settings) and passes the
# result as user-data. Runs once as root on the AWS Deep Learning Base GPU AMI (Ubuntu 22.04,
# NVIDIA driver, Docker and the NVIDIA Container Toolkit preinstalled). It:
#   1. downloads the wxdas bundle (Docker image, weights, example data) from S3,
#   2. overlays the launch checkout's code (wxldas/, docker/, cases/) on the image,
#   3. runs `run.sh case $CASE` (or `cycle START END`) with CONTROL=blocks|pca,
#   4. copies the experiment, the rendered configs and the logs to $OUT_S3,
#   5. terminates the instance, whatever happened (unless KEEP_INSTANCE=1).
# Settings (from launch.sh): RUN_ID BUNDLE_S3 CODE_S3 OUT_S3 CASE CYCLE_ARGS DATA_SEED
#   CONTROL KEEP_INSTANCE MAX_HOURS RUN_ENV (space-separated NAME=value, passed to the container)
set -uo pipefail

ROOT=${ROOT:-/opt/wxdas}
LOG=${LOG:-/var/log/ls3dvar-run.log}
exec > >(tee -a "$LOG") 2>&1
echo "=== LS-3DVar run $RUN_ID starting $(date -u +%FT%TZ) ==="

TOKEN=$(curl -fsS -m 5 -X PUT http://169.254.169.254/latest/api/token \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 3600" || true)
md() { curl -fsS -m 5 -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1" || echo unknown; }
INSTANCE_ID=$(md instance-id); REGION=$(md placement/region); ITYPE=$(md instance-type)
export AWS_DEFAULT_REGION=$REGION
echo "instance=$INSTANCE_ID type=$ITYPE region=$REGION"

# hard stop: a forgotten GPU instance is the expensive failure
shutdown -h "+$(( ${MAX_HOURS:-6} * 60 ))" "LS-3DVar watchdog" || true

STATUS=unknown
DATA=$ROOT/data
finish() {
  local rc=$?
  [[ $STATUS == unknown ]] && STATUS=$([[ $rc -eq 0 ]] && echo success || echo "failed(rc=$rc)")
  echo "=== $RUN_ID finished: $STATUS at $(date -u +%FT%TZ) ==="
  local excl=(--exclude "*/background.npz" --exclude "*/fcst_*.npz")   # large; SYNC_NPZ=1 keeps them
  [[ ${SYNC_NPZ:-0} == 1 ]] && excl=()
  [[ -d $DATA/experiments ]] && aws s3 sync --only-show-errors "$DATA/experiments" "$OUT_S3/experiments" "${excl[@]}" || true
  [[ -d $DATA/slide_fig ]] && aws s3 sync --only-show-errors "$DATA/slide_fig" "$OUT_S3/slide_fig" || true
  [[ -d $DATA/runs ]] && aws s3 sync --only-show-errors "$DATA/runs" "$OUT_S3/runs" \
      --exclude "*" --include "*/config/*.yaml" --include "*.log" || true
  printf '%s\n' "$STATUS" > /tmp/status.txt
  aws s3 cp --only-show-errors /tmp/status.txt "$OUT_S3/status.txt" || true
  aws s3 cp --only-show-errors "$LOG" "$OUT_S3/run.log" || true
  if [[ ${KEEP_INSTANCE:-0} != 1 ]]; then
    aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" --region "$REGION" >/dev/null \
      || shutdown -h now
  else
    echo "KEEP_INSTANCE=1: leaving $INSTANCE_ID running (watchdog still stops it after ${MAX_HOURS:-6} h)"
  fi
}
trap finish EXIT
set -e

printf 'running\n' > /tmp/status.txt
aws s3 cp --only-show-errors /tmp/status.txt "$OUT_S3/status.txt" || true

# ---- 1. bundle --------------------------------------------------------------
mkdir -p "$ROOT" && cd "$ROOT"
free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
echo "[bundle] $BUNDLE_S3  (free disk ${free_gb} GB)"
if [[ $BUNDLE_S3 == *.tar || $BUNDLE_S3 == *.tar.gz || $BUNDLE_S3 == *.tgz ]]; then
  aws s3 cp --only-show-errors "$BUNDLE_S3" - | tar -x $( [[ $BUNDLE_S3 == *gz ]] && echo -z ) -f -
  # the tarball holds one top folder (wxdas/); use it as the bundle root
  top=$(find "$ROOT" -mindepth 1 -maxdepth 2 -name run.sh -printf '%h\n' | head -1)
  [[ -n $top ]] || { echo "no run.sh in $BUNDLE_S3" >&2; exit 3; }
  B=$top
else
  aws s3 sync --only-show-errors "${BUNDLE_S3%/}/" "$ROOT/bundle/"
  B=$ROOT/bundle
fi
cd "$B"
[[ -f SHA256SUMS ]] && { sha256sum -c SHA256SUMS --quiet && echo "[bundle] checksums ok"; }
img=$(ls hrrrcast-ls3dvar_*.tar.gz | head -1)
echo "[bundle] docker load $img"
docker load < "$img"
rm -f "$img"                                  # ~5 GB back

# ---- 2. code overlay (this launch's checkout) --------------------------------
OVERLAY=()
if [[ -n ${CODE_S3:-} ]]; then
  mkdir -p "$ROOT/code"
  aws s3 cp --only-show-errors "$CODE_S3" - | tar -xz -C "$ROOT/code"
  for d in wxldas run docker cases scripts/realtime; do
    [[ -d $ROOT/code/$d ]] && OVERLAY+=(-v "$ROOT/code/$d:/opt/hrrrcast/$d:ro")
  done
  cp "$ROOT/code/docker/run.sh" "$B/run.sh"   # wrapper that passes CONTROL etc.
  chmod +x "$B/run.sh"
  echo "[code] overlay $(cat "$ROOT/code/CODE_VERSION" 2>/dev/null): ${OVERLAY[*]}"
fi

# ---- 3. data folder ----------------------------------------------------------
if [[ -n ${DATA_SEED:-} && -d $B/$DATA_SEED ]]; then
  mv "$B/$DATA_SEED" "$DATA"                  # staged hours are reused, missing ones staged
else
  [[ -n ${DATA_SEED:-} ]] && echo "[data] no $DATA_SEED in the bundle (bundles from build_bundle.sh carry no data): staging from scratch"
  mkdir -p "$DATA"
fi
mkdir -p "$DATA/logs"

# ---- 4. run -----------------------------------------------------------------
docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L || { echo "Docker cannot see the GPU" >&2; exit 4; }
export DATA_DIR=$DATA MODELS_DIR=$B/models/net-diffusion CONTROL
export DOCKER_ARGS="${OVERLAY[*]:-}"
for kv in ${RUN_ENV:-}; do export "$kv"; done
cd "$B"
./run.sh check
if [[ -n ${CASE:-} ]]; then
  ./run.sh case "$CASE"
else
  ./run.sh cycle $CYCLE_ARGS
fi
STATUS=success

# ---- 5. slide figures (optional; the script ships in the ls3dvar-fl data folder) ----
if [[ ${FIGS:-1} == 1 && -n ${CASE:-} && -f $DATA/make_slide_figs.py ]]; then
  dom=$(grep -m1 '^DOMAIN=' "$ROOT/code/cases/$CASE.env" 2>/dev/null | cut -d= -f2)
  exp=${EXP_NAME:-${CASE}_${CONTROL}}
  ./run.sh python /data/make_slide_figs.py --exp "experiments/$dom/$exp" --domain "$dom" \
    || echo "[figs] make_slide_figs failed (run is still a success)"
fi
