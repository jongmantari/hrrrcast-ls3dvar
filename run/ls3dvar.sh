#!/usr/bin/env bash
# run/ls3dvar.sh: LS-3DVar runner. The same script runs in the container (its entrypoint) and in your own
# environment (conda env with environment.yaml or aws/conda-linux-64.lock):
#   container:  DATA_DIR=... ./run.sh case fl_panhandle_20261124        (docker/run.sh starts this script)
#   own env:    DATA=~/ls3dvar-data run/ls3dvar.sh case fl_panhandle_20261124
#               (MODELS defaults to <repo>/net-diffusion, PYTHONPATH and HRRRCAST_REPO are set from the repo)
# Commands:
#   check                      GPU / env / mounts sanity
#   stage  START [END]         HRRR+GFS reference (cropped to domain, no DA)
#   mrms   START [END]         MRMS REFC staging
#   asos   START [END]         IEM ASOS mirror for domain networks -> IODA
#   obsdb  START [END]         render obsdb template + build_obsdb_cycles
#   cycle  START [END]         stage -> mrms -> asos -> obsdb -> run_cycles (analysis, forecasts, verification)
#                              SKIP_PREP=1 reuses staged inputs
#   case   NAME                a preset from cases/NAME.env (domain, period, hold-out), then 'cycle'
#   cases                      list the presets
#   shell | <any command>
# Times: YYYY-MM-DDTHH (UTC). END defaults to START.
# Analysis: CONTROL=blocks (default; surface state blocks) | pca (hybrid: latent EOF B + blocks)
#           BLOCKS=default | none (with CONTROL=pca: the latent part alone)
#           REFC_BOUND=off | sigma dBZ (REFC >= 0 as a penalty in J)   CLIP_FLOOR=true | false
#           OBS_ERRORS="t2m=1.1,d2m=0.8,ps=42,u10=1,v10=1"  BLOCK_SIGMAS="T2M=0.6,D2M=0.7,PRES=35,U10=0.8,V10=0.8"
#           REFC_ERR=3 (REFC pseudo-obs error, dBZ)   (defaults: run/config/analysis.template.yaml)
#           BIAS_CORR=off | on (background bias correction)   BIAS_VARS=t2m | t2m,d2m   BIAS_MEMORY=0.5
set -euo pipefail

# ---- where things are: container defaults, or worked out from this script's checkout -------------------
REPO=${HRRRCAST_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}    # /opt/hrrrcast in the image
export HRRRCAST_REPO=$REPO
RT=$REPO/scripts/realtime
case ":${PYTHONPATH:-}:" in
  *":$REPO/wxldas:"*) ;;
  *) export PYTHONPATH="$REPO/wxldas:$REPO${PYTHONPATH:+:$PYTHONPATH}" ;;   # the ls3dvar package
esac
export DATA=${DATA:-/data}
if [[ ${1:-} != cases && ${1:-} != shell ]] && ! mkdir -p "$DATA" 2>/dev/null; then
  echo "cannot use DATA=$DATA: set DATA to your data folder (outside the container, e.g. DATA=~/ls3dvar-data)" >&2
  exit 2
fi
if [[ -z ${MODELS:-} ]]; then                                  # weights: /models in the container, else the repo's
  if [[ -e /models/model.keras ]]; then MODELS=/models; else MODELS=$REPO/net-diffusion; fi
fi
export MODELS
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$HOME/.nv/ComputeCache}   # /cache/nv in the image

# ---- case preset (before the domain: the case names it). Env set by the caller wins.
if [[ ${1:-} == cases ]]; then
  for f in "$REPO"/cases/*.env; do
    printf '%-28s %s\n' "$(basename "$f" .env)" "$(grep -m1 '^#' "$f" | sed 's/^# *//')"
  done
  exit 0
fi
if [[ ${1:-} == case ]]; then
  export CASE=${2:?usage: case NAME   (see: cases)}
  CASEFILE=$REPO/cases/$CASE.env
  [[ -f $CASEFILE ]] || { echo "no case $CASEFILE; available: $(ls "$REPO/cases" | sed 's/\.env$//' | xargs)" >&2; exit 2; }
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    v=${v%%#*}; v=$(echo "$v" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/')
    if [[ $k == DOMAIN ]]; then       # a case's domain is part of the case (images < 2026-12 set DOMAIN=socal)
      [[ -n ${DOMAIN:-} && $DOMAIN != "$v" ]] && echo "[case] DOMAIN=$DOMAIN ignored: case $CASE is $v" >&2
      export DOMAIN=$v
    else
      [[ -n ${!k:-} ]] || export "$k=$v"
    fi
  done < "$CASEFILE"
fi
DOMAIN=${DOMAIN:-socal}

# ---- domain -----------------------------------------------------------------
DOMFILE=${DOMAIN_FILE:-$REPO/domains/$DOMAIN.env}
[[ -f $DOMFILE ]] || { echo "no domain file $DOMFILE" >&2; exit 2; }
set -a; source "$DOMFILE"; set +a
export SUB_BBOX SUB_HALO=${SUB_HALO:-40}
export RUN_BASE=${RUN_BASE:-$DATA/runs/$DOMAIN}
export ASOS_IODA_DIR=${ASOS_IODA_DIR:-$DATA/ioda/asos/$DOMAIN}   # per domain; tempest/grenade shared
mkdir -p "$RUN_BASE" "$DATA/obsdb/$DOMAIN" "$DATA/ioda" "$CUDA_CACHE_PATH"

# ---- model weights: $MODELS -> $REPO/net-diffusion (run_cycle.sh reads it there; weights are not in the image)
NET_DIR=${NET_DIR:-$REPO/net-diffusion}
if [[ -d $MODELS && -e $MODELS/model.keras && $(cd "$MODELS" && pwd -P) != $(mkdir -p "$NET_DIR" && cd "$NET_DIR" && pwd -P) ]]; then
  for f in "$MODELS"/*; do
    t=$NET_DIR/$(basename "$f")
    # replace missing files and git-lfs pointer stubs, keep real local files
    if [[ ! -e $t ]] || { [[ -f $t && ! -L $t ]] && head -c 40 "$t" | grep -q "git-lfs"; }; then ln -sfn "$f" "$t"; fi
  done
fi

# ---- hooks (override by env if a script's CLI differs) ------------------------
STAGE_CMD=${STAGE_CMD:-"$RT/stage_reference.sh"}
MRMS_CMD=${MRMS_CMD:-"python $RT/mrms_stage.py"}
ASOS_SYNC_CMD=${ASOS_SYNC_CMD:-"python $RT/sync_iem_asos.py"}
ASOS_IODA_CMD=${ASOS_IODA_CMD:-"python $RT/iem/iem_to_ioda.py"}   # IEM csv -> iem_asos_obs_*.nc4
ASOS_SYNC_ARGS=${ASOS_SYNC_ARGS:-"--workers 3"}   # + --months N back to START (do_asos) unless set here
OBSDB_CMD=${OBSDB_CMD:-"python $RT/build_obsdb_cycles.py"}
CYCLE_CMD=${CYCLE_CMD:-"python -m ls3dvar.cli.run_cycles run"}   # wxldas cycle driver (foreground), takes the experiment yaml
export LEADS=${LEADS:-"[1, 2, 3]"}          # forecast leads [h] from each analysis
export HOLDOUT=${HOLDOUT:-null}             # "0/5" = withhold 1/5 of stations for verification; null = use all
export VERIFY=${VERIFY:-true}

# ---- analysis control vector (rendered into analysis.template.yaml) ----------
case ${CONTROL:=blocks} in
  blocks)     CONTROL_VECTOR=blocks ;;
  pca|hybrid) CONTROL=pca; CONTROL_VECTOR=pca ;;
  *) echo "CONTROL=$CONTROL: use blocks or pca (hybrid)" >&2; exit 2 ;;
esac
export CONTROL CONTROL_VECTOR
export SIGMA_B=${SIGMA_B:-5.0} NMODES=${NMODES:-65} CORR_LENGTH=${CORR_LENGTH:-1.0}
export LATENT_SEA_WEIGHT=${LATENT_SEA_WEIGHT:-1.0} LATENT_TAPER=${LATENT_TAPER:-10}
export EOF_FILE=${EOF_FILE:-null} EOF_SAVE=${EOF_SAVE:-null}
case ${BLOCKS:=default} in   # default: the six surface blocks of analysis.template.yaml; none: latent only
  default) ;;
  none) [[ $CONTROL == pca ]] || { echo "BLOCKS=none needs CONTROL=pca (latent only)" >&2; exit 2; } ;;
  *) echo "BLOCKS=$BLOCKS: use default or none" >&2; exit 2 ;;
esac
export BLOCKS
# REFC >= 0 dBZ: REFC_BOUND = penalty sigma in dBZ (constrained minimization) or off; CLIP_FLOOR clips after
case ${REFC_BOUND:=off} in
  off) CONSTRAINTS="[]" ;;
  *[!0-9.]*|'') echo "REFC_BOUND=$REFC_BOUND: a sigma in dBZ (e.g. 1) or off" >&2; exit 2 ;;
  *) CONSTRAINTS="[{var: REFC, min: 0.0, sigma: $REFC_BOUND}]" ;;
esac
case ${CLIP_FLOOR:=true} in true|false) ;; *) echo "CLIP_FLOOR=$CLIP_FLOOR: true or false" >&2; exit 2 ;; esac
export REFC_BOUND CONSTRAINTS CLIP_FLOOR
# background bias correction: BIAS_CORR=on adds the smoothed mean O-B (BIAS_VARS: t2m, d2m) over land before the solve
case ${BIAS_CORR:=off} in on) BIAS_CORR=true ;; off) BIAS_CORR=false ;;
  *) echo "BIAS_CORR=$BIAS_CORR: on or off" >&2; exit 2 ;; esac
case ${BIAS_MEMORY:=0.5} in *[!0-9.]*|'') echo "BIAS_MEMORY=$BIAS_MEMORY: 0 to 1" >&2; exit 2 ;; esac
BIAS_VARIABLES="{"
: "${BIAS_VARS:=t2m}"
IFS=, read -ra _bv <<< "$BIAS_VARS"
for v in "${_bv[@]}"; do
  case $v in t2m) BIAS_VARIABLES+="t2m: T2M, " ;; d2m) BIAS_VARIABLES+="d2m: D2M, " ;;
    *) echo "BIAS_VARS=$BIAS_VARS: t2m and/or d2m, comma separated" >&2; exit 2 ;; esac
done
BIAS_VARIABLES="${BIAS_VARIABLES%, }}"
export BIAS_CORR BIAS_MEMORY BIAS_VARS BIAS_VARIABLES

hours() {  # START END -> list of YYYY-MM-DDTHH
  local t; t=$(date -u -d "${1/T/ } UTC" +%s); local e; e=$(date -u -d "${2/T/ } UTC" +%s)
  while (( t <= e )); do date -u -d "@$t" +%Y-%m-%dT%H; t=$((t+3600)); done
}

tune() {  # tune CONFIG: apply OBS_ERRORS, BLOCK_SIGMAS, REFC_ERR to a rendered analysis config (comments kept)
  python - "$1" <<'PY3'
import os, re, sys
path = sys.argv[1]
lines = open(path).read().split("\n")
alias = {"t2m": "airTemperatureAt2M", "d2m": "dewPointTemperatureAt2M", "ps": "stationPressure",
         "u10": "windEastwardAt10M", "v10": "windNorthwardAt10M"}
def pairs(env):
    out = {}
    for item in filter(None, os.environ.get(env, "").replace(" ", "").split(",")):
        k, _, v = item.partition("=")
        try:
            out[k] = float(v)
        except ValueError:
            sys.exit(f"{env}: '{item}' is not NAME=number")
    return out
def section(head):
    i = lines.index(head)
    j = i + 1
    while j < len(lines) and (lines[j].startswith(" " * (len(head) - len(head.lstrip()) + 2)) or not lines[j].strip()):
        j += 1
    return i + 1, j
done = []
oe = pairs("OBS_ERRORS")
if oe:
    a, b = section("  observation_errors:")
    for k, v in oe.items():
        name = alias.get(k.lower(), k)
        hit = [n for n in range(a, b) if lines[n].strip().startswith(name + ":")]
        if not hit:
            sys.exit(f"OBS_ERRORS: unknown '{k}' (use t2m, d2m, ps, u10, v10)")
        lines[hit[0]] = f"    {name}: {v:g}"
        done.append(f"sigma_o {name}={v:g}")
for k, v in pairs("BLOCK_SIGMAS").items():
    pat = re.compile(r"^(  - \{var: " + re.escape(k.upper()) + r",\s*sigma: )[-0-9.eE+]+")
    hit = [n for n, l in enumerate(lines) if pat.match(l)]
    if not hit:
        sys.exit(f"BLOCK_SIGMAS: no block '{k}' (T2M, D2M, PRES, U10, V10, REFC)")
    lines[hit[0]] = pat.sub(lambda m: f"{m.group(1)}{v:g}", lines[hit[0]])
    done.append(f"block {k.upper()} sigma={v:g}")
refc = os.environ.get("REFC_ERR", "").strip()
if refc:
    pat = re.compile(r"^(    - \{var: REFC, error: )[-0-9.eE+]+")
    hit = [n for n, l in enumerate(lines) if pat.match(l)]
    if not hit:
        sys.exit("REFC_ERR: no REFC pseudo-obs channel in the config")
    lines[hit[0]] = pat.sub(lambda m: f"{m.group(1)}{float(refc):g}", lines[hit[0]])
    done.append(f"REFC pseudo-obs error={float(refc):g}")
open(path, "w").write("\n".join(lines))
if done:
    print("tuned      : " + ", ".join(done))
PY3
}

render() {  # render TEMPLATE OUT: fill ${UPPER_CASE} from env; ${lower} left for the tools
  python - "$1" "$2" <<'PY2'
import os, re, sys
src = open(sys.argv[1]).read()
names = set(re.findall(r"\$\{([A-Z_][A-Z0-9_]*)\}", src))
miss = sorted(n for n in names if n not in os.environ)
if miss: sys.exit(f"{sys.argv[1]}: unset {miss}")
out = re.sub(r"\$\{([A-Z_][A-Z0-9_]*)\}", lambda m: os.environ[m.group(1)], src)
open(sys.argv[2], "w").write(out)
PY2
}

shift_h() { date -u -d "${1/T/ }:00 UTC $2 hour" +%Y-%m-%dT%H; }   # shift_h 2026-11-24T12 -1

find_ref_npz() {  # first staged npz for START
  local d=${1:0:4}${1:5:2}${1:8:2} h=${1:11:2}
  find "$RUN_BASE" -name "hrrr_${d}_${h}.npz" -print -quit
}

do_stage() { $STAGE_CMD "$1" "$2"; }
do_mrms()  { $MRMS_CMD --start "$1" --end "$2" --out "$DATA/mrms/$DOMAIN" --grid-npz "$(find_ref_npz "$1")"; }

npz_bbox() {  # staged npz -> "lat_min lon_min lat_max lon_max" (+pad deg)
  python - "$1" "${ASOS_BBOX_PAD:-0.25}" <<'PY2'
import sys, numpy as np
z = np.load(sys.argv[1]); pad = float(sys.argv[2])
keys = {k.lower(): k for k in z.files}
la = next((z[keys[k]] for k in ("lat", "latitude", "xlat", "lats") if k in keys), None)
lo = next((z[keys[k]] for k in ("lon", "longitude", "xlong", "lons") if k in keys), None)
if la is None or lo is None: sys.exit(f"no lat/lon in {sys.argv[1]}: {z.files}")
lo = np.where(lo > 180, lo - 360, lo)
print(f"{la.min()-pad:.3f} {lo.min()-pad:.3f} {la.max()+pad:.3f} {lo.max()+pad:.3f}")
PY2
}

do_asos() {
  # mirror layout required by iem_to_ioda: $WXBOX_DATA_ROOT/datasets/iem-asos
  export WXBOX_DATA_ROOT=${WXBOX_DATA_ROOT:-$DATA/wxbox}
  export IEM_ASOS_ROOT=${IEM_ASOS_ROOT:-$WXBOX_DATA_ROOT/datasets/iem-asos}
  mkdir -p "$IEM_ASOS_ROOT" "$ASOS_IODA_DIR"
  if [[ -z ${ASOS_SKIP_SYNC:-} ]]; then
    # the IEM sync counts months back from today: reach back to START's month (a past case needs it)
    local span=()
    if [[ ! " $ASOS_SYNC_ARGS " =~ \ --(months|year|start-year|full)[\ =] ]]; then
      local now_m start_m
      now_m=$(( $(date -u +%Y) * 12 + 10#$(date -u +%m) ))
      start_m=$(( 10#${1:0:4} * 12 + 10#${1:5:2} ))
      span=(--months $(( now_m - start_m + 1 > 1 ? now_m - start_m + 1 : 1 )))
      echo "[asos] IEM sync: ${span[*]} (back to ${1:0:7})"
    fi
    for net in ${ASOS_NETWORKS:?set ASOS_NETWORKS in $DOMFILE}; do
      $ASOS_SYNC_CMD --network "$net" --local-root "$IEM_ASOS_ROOT" "${span[@]}" $ASOS_SYNC_ARGS
    done
  fi
  local npz; npz=$(find_ref_npz "$1")
  [[ -n $npz ]] || { echo "no staged npz for $1 (run 'stage' first)" >&2; exit 3; }
  local bb; bb=$(npz_bbox "$npz"); echo "[asos] bbox (S W N E) $bb"
  $ASOS_IODA_CMD --start "$1" --end "$2" --step 1h --half-width "${ASOS_HALF_WIDTH:-30m}" \
      --bbox $bb --outdir "$ASOS_IODA_DIR" --at-level-names
}

do_obsdb() {
  export START_CYC=$(date -u -d "${1/T/ }:00" +%Y%m%dT%HZ) END_CYC=$(date -u -d "${2/T/ }:00" +%Y%m%dT%HZ)
  export REF_NPZ=${REF_NPZ:-$(find_ref_npz "$1")}
  [[ -n $REF_NPZ ]] || { echo "no staged npz for $1 under $RUN_BASE (run 'stage' first)" >&2; exit 3; }
  export DATA="$DATA"   # obsdb root -> $DATA/obsdb (template)
  local cfg=$RUN_BASE/obsdb_cycles.yaml
  render "$RT/obsdb_cycles.template.yaml" "$cfg"
  for t in tempest grenade; do
    [[ -d $DATA/ioda/$t ]] || echo "[obsdb] $DATA/ioda/$t not mounted: $t skipped"
  done
  $OBSDB_CMD "$cfg" --output-root "$DATA/obsdb/$DOMAIN"
}

nhours() { echo $(( ( $(date -u -d "${2/T/ }:00" +%s) - $(date -u -d "${1/T/ }:00" +%s) ) / 3600 + 1 )); }
step() {   # step "1/5 reference" "what" "why / where"
  echo; echo "################ [$1] $2"; [[ -z ${3:-} ]] || echo "################   $3"
}

do_cycle() {
  # inputs: reference from START-1h (first background = F01 of START-1h) to END+max lead (verification)
  local lmax; lmax=$(echo "$LEADS" | tr -d '[] ' | tr ',' '\n' | sort -n | tail -1)
  local s0; s0=$(shift_h "$1" -1); local e1; e1=$(shift_h "$2" "${VERIFY_LEAD:-$lmax}")
  [[ $VERIFY == true ]] || e1=$2
  if [[ -z ${SKIP_PREP:-} ]]; then
    step "1/5 reference" "HRRR analyses and GFS forcing, $s0 .. $e1 ($(nhours "$s0" "$e1") hours), cropped to $DOMAIN" \
         "first background ($s0), each cycle's forcing, and the HRRR analysis forecasts are scored against -> $RUN_BASE/reference"
    do_stage "$s0" "$e1"
    step "2/5 radar" "MRMS reflectivity, $1 .. $e1, on the $DOMAIN grid" "REFC pseudo-observations and verification -> $DATA/mrms/$DOMAIN"
    do_mrms "$1" "$e1"
    step "3/5 stations" "ASOS reports from IEM (${ASOS_NETWORKS:-}), $1 .. $e1, converted to IODA" \
         "$([[ -n ${ASOS_SKIP_SYNC:-} ]] && echo 'ASOS_SKIP_SYNC=1: using the existing mirror, ' )-> $DATA/ioda/asos/$DOMAIN"
    do_asos "$1" "$e1"
    step "4/5 obs database" "one observation file per cycle, $1 .. $e1 (time window, domain, duplicates)" "-> $DATA/obsdb/$DOMAIN"
    do_obsdb "$1" "$e1"
  else
    step "1-4/5 inputs" "SKIP_PREP=1: using the inputs already staged under $DATA"
  fi
  # obs types = obsdb sub-folders that exist (asos always; tempest/grenade if their feed was mounted)
  export OBS_TYPES="[$(ls -d "$DATA/obsdb/$DOMAIN"/*/ 2>/dev/null | xargs -r -n1 basename | grep -vx mrms | paste -sd, -)]"
  export START_ISO=$1 END_ISO=$2 EXP_NAME=${EXP_NAME:-${DOMAIN}_${1//[-:]/}}
  local cd=$RUN_BASE/config; mkdir -p "$cd"
  export ANALYSIS_CONFIG=$cd/analysis_${EXP_NAME}.yaml
  render "$REPO/run/config/analysis.template.yaml" "$ANALYSIS_CONFIG"
  tune "$ANALYSIS_CONFIG"           # OBS_ERRORS, BLOCK_SIGMAS, REFC_ERR (before BLOCKS=none empties the list)
  if [[ $BLOCKS == none ]]; then   # latent only: empty the block list
    sed -i -e '/^  blocks:$/,/^  [a-z_]*:/{/^  - {var:/d}' -e 's/^  blocks:$/  blocks: []/' "$ANALYSIS_CONFIG"
  fi
  render "$REPO/run/config/experiment.template.yaml" "$cd/experiment_$EXP_NAME.yaml"
  local ctl=$CONTROL; [[ $CONTROL == pca ]] && ctl="pca ($([[ $BLOCKS == none ]] && echo "latent only" || echo hybrid)) nmodes=$NMODES L=$CORR_LENGTH sigma_b=$SIGMA_B sea_weight=$LATENT_SEA_WEIGHT eof_file=$EOF_FILE"
  step "5/5 cycling" "LS-3DVar, $1 .. $2 ($(nhours "$1" "$2") cycles): background, analysis, forecasts ($LEADS h), verification" \
       "python -m ls3dvar.cli.run_cycles -> $DATA/experiments/$DOMAIN/$EXP_NAME (log: run.log there)"
  echo "[cycle] $EXP_NAME  control=$ctl  obs=$OBS_TYPES  leads=$LEADS  holdout=$HOLDOUT  -> $DATA/experiments/$DOMAIN/$EXP_NAME"
  $CYCLE_CMD "$cd/experiment_$EXP_NAME.yaml"
}

do_case() {
  [[ -n ${START:-} && -n ${END:-} ]] || { echo "case $CASE: START and END must be set in cases/$CASE.env" >&2; exit 2; }
  export EXP_NAME=${EXP_NAME:-${CASE}_${CONTROL}}
  echo "[case] $CASE  domain=$DOMAIN  $START .. $END  control=$CONTROL  exp=$EXP_NAME"
  do_cycle "$START" "$END"
}

do_check() {
  local where="own environment"; [[ -f /.dockerenv ]] && where="container"
  echo "running in: $where  repo=$REPO  data=$DATA  models=$MODELS"
  echo "domain=$DOMAIN bbox=$SUB_BBOX halo=$SUB_HALO run_base=$RUN_BASE control=$CONTROL"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "!! no GPU"
  python - <<'PY'
import tensorflow as tf, numpy, importlib
print("tf", tf.__version__, "gpus", tf.config.list_physical_devices("GPU"))
for m in ("ls3dvar", "requests", "boto3", "yaml", "netCDF4", "pandas", "xarray", "numcodecs"):
    try: importlib.import_module(m); print("ok", m)
    except Exception as e: print("!!", m, e)
import os, ls3dvar.analysis.bmatrix as b
print("bmatrix:", "blocks + pca (hybrid)" if hasattr(b, "LatentBMatrix") else "blocks only",
      "| CONTROL =", os.environ.get("CONTROL"))
PY
  command -v wgrib2 >/dev/null && echo "ok wgrib2" || echo "!! wgrib2 missing"
  for f in model.keras normalize-stats.nc; do [[ -e $MODELS/$f ]] && echo "ok $MODELS/$f" || echo "!! missing $MODELS/$f"; done
  python -c "import ls3dvar.cli.run_cycles" 2>/dev/null && echo "ok run_cycles" || echo "!! ls3dvar.cli.run_cycles not importable"
}

cmd=${1:-check}; shift || true
s=${1:-}; e=${2:-${1:-}}
case $cmd in
  check) do_check ;;
  case)  do_case ;;
  stage|mrms|asos|obsdb|cycle) [[ -n $s ]] || { echo "usage: $cmd START [END]" >&2; exit 1; }; do_$cmd "$s" "$e" ;;
  shell) exec bash ;;
  *) exec "$cmd" "$@" ;;
esac
