#!/usr/bin/env bash
# build_bundle.sh: rebuild the hrrrcast-ls3dvar image from the committed code (HEAD) and package a new
# wxdas bundle next to the old one, optionally uploading it to S3. The old bundle and its S3 copies
# are never changed.
#
#   docker/build_bundle.sh                       # build, test, package into ~/wxdas_build/wxdas (+ .tar)
#   docker/build_bundle.sh --upload              # ... and upload (SSO profile; no access keys)
#
# Options:
#   --old-bundle DIR   unpacked current bundle (models/, ls3dvar-* data folders, README.md)  [~/wxdas]
#   --out DIR          where the new bundle is assembled                                      [~/wxdas_build]
#   --upload           copy to S3: BUCKET/wxdas_<commit>.tar and BUCKET/handoff/wxdas_<commit>/
#   --bucket URI       [s3://mantari-cast1]
#   --profile NAME     AWS CLI profile [$AWS_PROFILE or mantari]
#   --skip-build       reuse an existing image hrrrcast-ls3dvar:<commit>
#   --no-gpu-check     skip './run.sh check' with the new image (needs the GPU)
#   --no-tar           assemble the folder only (no single .tar; --upload then syncs the folder only)
#   --allow-dirty      build even with uncommitted changes (they are NOT in the image: it is built from HEAD)
#
# What it does
#   1. git archive HEAD -> clean build context (no .git, no weights, no local files) + CODE_VERSION
#   2. docker build -> hrrrcast-ls3dvar:<commit> and :latest
#   3. tests in the image: code version, case presets, test_bmatrix (CPU), then run.sh check (GPU)
#   4. new bundle: image tar.gz, source snapshot, run.sh, README (tag updated), SHA256SUMS;
#      models/ and the ls3dvar-* data folders are hard-linked from the old bundle (no extra disk)
#   5. optional upload; prints the launch.sh command for the new bundle
set -euo pipefail

OLD=$HOME/wxdas
OUT=$HOME/wxdas_build
BUCKET=s3://mantari-cast1
PROFILE=${AWS_PROFILE:-mantari}
UPLOAD=0 BUILD=1 GPUCHECK=1 MKTAR=1 DIRTY_OK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --old-bundle) OLD=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --upload) UPLOAD=1; shift ;;
    --bucket) BUCKET=${2%/}; shift 2 ;;
    --profile) PROFILE=$2; shift 2 ;;
    --skip-build) BUILD=0; shift ;;
    --no-gpu-check) GPUCHECK=0; shift ;;
    --no-tar) MKTAR=0; shift ;;
    --allow-dirty) DIRTY_OK=1; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
die() { echo "!! $*" >&2; exit 1; }
step() { echo; echo "=== $* ($(date +%H:%M:%S))"; }

REPO=$(cd "$(dirname "$0")/.." && git rev-parse --show-toplevel)
cd "$REPO"
SHA=$(git rev-parse --short=7 HEAD)
IMG=hrrrcast-ls3dvar:$SHA
NAME=wxdas_$SHA

# ---- 0. checks -----------------------------------------------------------------------------------
step "checks"
echo "repo    $REPO  ($(git branch --show-current) @ $SHA: $(git log -1 --format=%s))"
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
  git status --short --untracked-files=no | head
  ((DIRTY_OK)) || die "uncommitted changes: commit them (the image is built from HEAD) or pass --allow-dirty"
  echo "   (--allow-dirty: these changes are NOT in the image)"
fi
tracked_big=$(git ls-files | grep -E '\.(keras|h5|npz|grib2|nc4?)$' | grep -v normalize-stats || true)
[[ -z $tracked_big ]] || echo "note: large files tracked in git go into the image: $tracked_big"
[[ -f $OLD/models/net-diffusion/model.keras ]] || die "no $OLD/models/net-diffusion/model.keras: unpack the current bundle
   (aws s3 cp $BUCKET/wxdas_df24c0f.tar . --profile $PROFILE && tar xf wxdas_df24c0f.tar) or pass --old-bundle"
mapfile -t SEEDS < <(cd "$OLD" && ls -d ls3dvar-*/ 2>/dev/null | sed 's#/$##')
echo "old     $OLD  (data folders: ${SEEDS[*]:-none})"
old_img=$(cd "$OLD" && ls hrrrcast-ls3dvar_*.tar.gz 2>/dev/null | head -1 || true)
OLD_TAG=$(sed -n 's/^hrrrcast-ls3dvar_\(.*\)\.tar\.gz$/\1/p' <<<"$old_img")
OLD_TAG=${OLD_TAG:-df24c0f}
[[ $OLD_TAG != "$SHA" ]] || die "the old bundle is already $SHA"
[[ ! -e $OUT/wxdas ]] || die "$OUT/wxdas exists: remove it or pass another --out"
mkdir -p "$OUT"
avail=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
echo "out     $OUT  (free ${avail} GB; needs about 6 GB for the image tar, plus the bundle size again for the .tar)"
((avail >= 15)) || die "less than 15 GB free in $OUT"
docker info >/dev/null 2>&1 || die "Docker is not running (WSL: sudo service docker start)"
if ((UPLOAD)); then
  aws sts get-caller-identity --profile "$PROFILE" >/dev/null 2>&1 || die "not signed in: aws sso login --profile $PROFILE"
  ! aws s3 ls "$BUCKET/$NAME.tar" --profile "$PROFILE" >/dev/null 2>&1 || die "$BUCKET/$NAME.tar exists already"
fi

# ---- 1-2. build ----------------------------------------------------------------------------------
if ((BUILD)); then
  step "build $IMG from HEAD"
  CTX=$(mktemp -d)
  trap 'rm -rf "$CTX"' EXIT
  git archive HEAD | tar -x -C "$CTX"
  echo "ls3dvar $SHA $(git log -1 --format=%cI) $(git branch --show-current)" > "$CTX/CODE_VERSION"
  docker build -f "$CTX/docker/Dockerfile" -t "$IMG" -t hrrrcast-ls3dvar:latest "$CTX"
else
  docker image inspect "$IMG" >/dev/null 2>&1 || die "--skip-build: no image $IMG"
  docker tag "$IMG" hrrrcast-ls3dvar:latest
fi

# ---- 3. tests --------------------------------------------------------------------------------------
step "tests in the image"
v=$(docker run --rm --entrypoint cat "$IMG" /opt/hrrrcast/CODE_VERSION)
echo "code      $v"; [[ $v == *" $SHA "* ]] || die "image code version '$v' is not $SHA"
docker run --rm --entrypoint grep "$IMG" -q "case NAME" /opt/hrrrcast/docker/entrypoint.sh || die "entrypoint without 'case'"
docker run --rm "$IMG" cases | sed 's/^/cases     /'
# _entrypoint.sh is micromamba's wrapper: it activates the conda env (python, TensorFlow) and runs the command
tlog=$(mktemp)
docker run --rm --entrypoint /usr/local/bin/_entrypoint.sh "$IMG" python -m ls3dvar.tests.test_bmatrix > "$tlog" 2>&1 || true
n=$(grep -c '^ok' "$tlog" || true)
echo "bmatrix   $n of 7 tests ok"
[[ $n == 7 ]] || { grep -v '^[WI]0000' "$tlog" | tail -15 >&2; die "test_bmatrix failed in the image (output above)"; }
rm -f "$tlog"
if ((GPUCHECK)); then
  seed=${SEEDS[0]:-}
  [[ -n $seed ]] || die "no data folder for the GPU check (or pass --no-gpu-check)"
  DATA_DIR=$OLD/$seed MODELS_DIR=$OLD/models/net-diffusion IMAGE=$IMG docker/run.sh check \
    || die "run.sh check failed with the new image"
fi

# ---- 4. bundle -------------------------------------------------------------------------------------
step "assemble $OUT/wxdas"
B=$OUT/wxdas
mkdir -p "$B/source"
link() { cp -al "$1" "$2" 2>/dev/null || cp -a "$1" "$2"; }   # hard links on the same disk, else a copy
link "$OLD/models" "$B/models"
for s in "${SEEDS[@]}"; do link "$OLD/$s" "$B/$s"; done
cp docker/run.sh "$B/run.sh"; chmod +x "$B/run.sh"
if [[ -f $OLD/README.md ]]; then
  { echo "<!-- bundle $NAME: image and source rebuilt from $SHA ($(date -u +%F)); weights and data as $OLD_TAG -->"
    sed "s/$OLD_TAG/$SHA/g" "$OLD/README.md"; } > "$B/README.md"
fi
git archive --prefix=hrrrcast-ls3dvar/ HEAD | gzip > "$B/source/hrrrcast-ls3dvar_$SHA.tar.gz"
echo "docker save (a few minutes)"
gz=gzip; command -v pigz >/dev/null && gz=pigz
docker save "$IMG" hrrrcast-ls3dvar:latest | $gz > "$B/hrrrcast-ls3dvar_$SHA.tar.gz"
(cd "$B" && sha256sum "hrrrcast-ls3dvar_$SHA.tar.gz" "source/hrrrcast-ls3dvar_$SHA.tar.gz" models/net-diffusion/* > SHA256SUMS)
du -sh "$B"/* | sed 's/^/  /'
if ((MKTAR)); then
  step "tar $OUT/$NAME.tar"
  tar -cf "$OUT/$NAME.tar" -C "$OUT" wxdas
  ls -lh "$OUT/$NAME.tar"
fi

# ---- 5. upload -------------------------------------------------------------------------------------
if ((UPLOAD)); then
  step "upload"
  ((MKTAR)) && aws s3 cp "$OUT/$NAME.tar" "$BUCKET/$NAME.tar" --profile "$PROFILE"
  aws s3 sync "$B/" "$BUCKET/handoff/$NAME/" --profile "$PROFILE"
fi

step "done"
cat <<EOF
image    $IMG  (also :latest)
bundle   $B$( ((MKTAR)) && echo "   tar: $OUT/$NAME.tar" )
$( ((UPLOAD)) && echo "s3       $BUCKET/$NAME.tar  and  $BUCKET/handoff/$NAME/" || echo "not uploaded (rerun with --skip-build --upload, or copy by hand)")

AWS run with the new bundle:
  aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --bundle-s3 $BUCKET/$NAME.tar --data-seed ls3dvar-fl
To make it the default, change BUNDLE_S3 in aws/ls3dvar/launch.sh (and wxdas_$OLD_TAG in the docs) and commit.
EOF
