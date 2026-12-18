# hrrrcast-ls3dvar container

HRRRCast-live fork + LS-3DVar (blocks or hybrid PCA control vector) + realtime obs (IEM ASOS, MRMS),
for any HRRR subdomain in `domains/<name>.env` (`socal`, `fl_panhandle`).

## Host folders (mounted, never in the image)
| mount | host | contents |
|---|---|---|
| `/models` (ro) | `$MODELS_DIR` | HRRRCast `net-diffusion/`: `model.keras`, `normalize-stats.nc` |
| `/data` | `$DATA_DIR` | `runs/<domain>/` reference, `mrms/`, `ioda/`, `obsdb/`, `experiments/`, `wxbox/datasets/iem-asos` mirror |
| `/cache/nv` | `$NV_CACHE` | CUDA PTX-JIT cache (Blackwell): first run compiles ~30 min, then cached |

Optional Mantari feeds: put/mount IODA files at `$DATA_DIR/ioda/tempest`, `$DATA_DIR/ioda/grenade`; used when present.

## Run
```bash
export MODELS_DIR=~/models/net-diffusion DATA_DIR=~/hrrrcast-data
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml run --rm ls3dvar check
docker compose -f docker/compose.yaml run --rm ls3dvar cycle 2026-11-24T12 2026-11-24T14
DOMAIN=fl_panhandle docker compose -f docker/compose.yaml run --rm ls3dvar cycle 2026-11-24T12 2026-11-24T14
```
Presets in `cases/<name>.env` (domain, period, hold-out, leads) run with one command:
```bash
docker compose -f docker/compose.yaml run --rm ls3dvar cases                       # list
docker compose -f docker/compose.yaml run --rm ls3dvar case fl_panhandle_20261124  # blocks
CONTROL=pca docker compose -f docker/compose.yaml run --rm ls3dvar case fl_panhandle_20261124
```
The experiment is `<case>_<control>` unless `EXP_NAME` is set; any variable in the case file can be
overridden from the environment (e.g. `HOLDOUT=null`).

Steps can run alone: `stage | mrms | asos | obsdb START [END]`; `SKIP_PREP=1 ... cycle` reuses staged inputs.
`cycle` stages START-1h .. END+max(LEADS) (first background = F01 of START-1h; verification at H+lead).

Analysis control vector (env, rendered into `run/config/analysis.template.yaml`):
| variable | default | meaning |
|---|---|---|
| `CONTROL` | `blocks` | `blocks`: surface state blocks only, a surface 3DVar in model state space with no latent part (the Nov 2026 results). `pca` (alias `hybrid`): structured latent B plus the same blocks, one cost function |
| `BLOCKS` | `default` | `none` with `CONTROL=pca`: the latent part alone, no surface blocks |
| `REFC_BOUND` | `off` | REFC >= 0 dBZ as a penalty in the cost function, sigma in dBZ (e.g. `1`) |
| `CLIP_FLOOR` | `true` | raise analysis REFC below 0 dBZ to 0 after the solve |
| `OBS_ERRORS`, `BLOCK_SIGMAS`, `REFC_ERR` | template | observation errors, block sigmas and the REFC pseudo-obs error without editing the template (docs/ls3dvar/04_cycling.md) |
| `SIGMA_B` | `5.0` | latent scale: B_z^1/2 = sigma_b E Lambda^1/2 G_L (pca only). On fl_panhandle 2026-11-24, 3/5/10 were tried: larger helps T2M over land, hurts T2M over sea; 5 was never worse than blocks |
| `NMODES` | `65` | channel EOFs kept, of 256 latent channels |
| `CORR_LENGTH` | `1.0` | latent Gaussian length, latent cells (1 cell = 8 model cells = 24 km) |
| `EOF_FILE` / `EOF_SAVE` | `null` | load a fixed EOF basis / save this cycle's (npz with `E`, `lam`); default: recompute from each background |
| `LATENT_SEA_WEIGHT` | `1.0` (off) | weight of the decoded latent increment over open water on T2M, D2M, U10, V10 (`latent_mask_vars`); e.g. `0.3` with `SIGMA_B=10` keeps the land gain and damps the sea change |
| `LATENT_TAPER` | `10` | coast taper of that weight, Gaussian std in model cells (~30 km) |

The hybrid's sigma_b and block sigmas are hand-set and not yet calibrated; compare against `blocks` with the
same case and hold-out before using it for results.

Settings (env): `DOMAIN`, `LEADS` (`[1, 2, 3]`), `HOLDOUT` (`null` = assimilate all; `0/5` = withhold 1/5 for scoring),
`ASOS_SKIP_SYNC=1`, `SKIP_PREP=1`. Output: `$DATA_DIR/experiments/<domain>/<domain>_<START>/` (`verification*.csv`).

## New domain
`domains/<name>.env`: `SUB_BBOX=N,W,S,E`, `SUB_HALO=40`, `DOMAIN_NAME`, `ASOS_NETWORKS="XX_ASOS ..."`.
`python src/crop_domain.py --bbox N,W,S,E --halo 40 --dry-run` gives the crop (height%8==3, width%8==7).

## AWS
`aws/ls3dvar/launch.sh --case fl_panhandle_20261124 [--control pca]` runs a case on a GPU instance
with this checkout's code and copies the results to S3; see `aws/ls3dvar/README.md`.
