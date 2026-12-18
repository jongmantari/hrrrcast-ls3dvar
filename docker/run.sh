#!/usr/bin/env bash
# run.sh: run the hrrrcast-ls3dvar container (no repo checkout needed; copied to the top of the bundle)
#   DATA_DIR=./ls3dvar-socal ./run.sh check
#   DATA_DIR=./ls3dvar-fl ./run.sh case fl_panhandle_20261124                 # preset: domain, period, hold-out
#   DATA_DIR=./ls3dvar-fl CONTROL=pca ./run.sh case fl_panhandle_20261124     # hybrid PCA analysis
#   DATA_DIR=./ls3dvar-fl DOMAIN=fl_panhandle ./run.sh cycle 2026-11-24T12 2026-11-24T13
# Settings (env, optional): DOMAIN START END HOLDOUT LEADS VERIFY SKIP_PREP ASOS_SKIP_SYNC EXP_NAME
#                           CONTROL (blocks|pca) BLOCKS (default|none) SIGMA_B NMODES CORR_LENGTH EOF_FILE EOF_SAVE
#                           LATENT_SEA_WEIGHT LATENT_TAPER
#                           IMAGE MODELS_DIR NV_CACHE
#                           DOCKER_ARGS (extra docker run options, e.g. "-v $PWD/wxldas:/opt/hrrrcast/wxldas")
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-hrrrcast-ls3dvar:latest}
MODELS_DIR=${MODELS_DIR:-$here/models/net-diffusion}
DATA_DIR=${DATA_DIR:?set DATA_DIR to a data folder, e.g. DATA_DIR=$here/ls3dvar-socal}
NV_CACHE=${NV_CACHE:-$HOME/.nv/ComputeCache}
mkdir -p "$DATA_DIR" "$NV_CACHE"
[[ -f $MODELS_DIR/model.keras ]] || { echo "no $MODELS_DIR/model.keras (set MODELS_DIR)" >&2; exit 2; }
tty=(); [[ -t 1 ]] && tty=(-t)
envs=()
for v in DOMAIN START END HOLDOUT LEADS VERIFY SKIP_PREP ASOS_SKIP_SYNC EXP_NAME \
         CONTROL BLOCKS REFC_BOUND CLIP_FLOOR OBS_ERRORS BLOCK_SIGMAS REFC_ERR BIAS_CORR BIAS_VARS BIAS_MEMORY LS3DVAR_ALLOW_CPU SIGMA_B NMODES CORR_LENGTH EOF_FILE EOF_SAVE LATENT_SEA_WEIGHT LATENT_TAPER; do
  envs+=(-e "$v")            # passed only when set on the host
done
exec docker run --rm "${tty[@]}" --gpus all --shm-size 8g \
  --user "$(id -u):$(id -g)" \
  -v "$(cd "$MODELS_DIR" && pwd)":/models:ro \
  -v "$(cd "$DATA_DIR" && pwd)":/data \
  -v "$NV_CACHE":/cache/nv \
  "${envs[@]}" \
  ${DOCKER_ARGS:-} \
  "$IMAGE" "$@"
