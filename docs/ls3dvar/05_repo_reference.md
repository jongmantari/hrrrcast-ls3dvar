# 05. Repository reference: the directories LS-3DVar added

`hrrrcast-ls3dvar` is the HRRRCast-live forecast repository plus the pieces that turn it into a data
assimilation system. This page lists every file of those pieces, what it does, what it reads and
writes, and every setting. The `ls3dvar` Python package itself is documented in
[../../wxldas/docs/](../../wxldas/docs/README.md).

```
hrrrcast-ls3dvar/
  src/  net-diffusion/  run_cycle.sh  jobs/  etc/  ...   HRRRCast-live (forecast model, data prep): unchanged
  wxldas/ls3dvar/        the LS-3DVar Python package                     -> wxldas/docs/
  run/                   the runner and its settings templates (Docker or own env) -> section 1
  docker/                container image, run.sh, bundle builder          -> section 2
  cases/                 run presets                                      -> section 3
  domains/               cropped model domains                            -> section 4
  scripts/realtime/      input staging (HRRR/GFS, MRMS, ASOS, obsdb)      -> section 5
  aws/ls3dvar/           one case on an AWS GPU instance                  -> section 6
  aws/ (other files)     HRRRCast-live forecast deployment on AWS         -> section 7
  docs/ls3dvar/          these pages                                      -> section 8
```

What calls what, from the outside in:

```
docker/run.sh  -->  run/ls3dvar.sh  --+-->  scripts/realtime/stage_reference.sh  -->  run_cycle.sh  -->  src/*.py
 (host)         (container,          |-->  scripts/realtime/mrms_stage.py
                 or your own env)    |-->  scripts/realtime/sync_iem_asos.py, iem/iem_to_ioda.py
                                     |-->  scripts/realtime/build_obsdb_cycles.py
                                     `-->  python -m ls3dvar.cli.run_cycles  -->  ls3dvar.cli.* (one process per step)
aws/ls3dvar/launch.sh  -->  EC2 user-data (aws/ls3dvar/user_data.body.sh)  -->  docker/run.sh case ...
```

## 1. run/

The runner and its two settings templates. The same files are used in the container (the image's
entry point is `run/ls3dvar.sh`) and in your own environment (`DATA=... run/ls3dvar.sh case NAME` from a
checkout); nothing in them depends on Docker.

| File | Role |
|---|---|
| `ls3dvar.sh` | The runner: `check`, `stage`, `mrms`, `asos`, `obsdb`, `cycle`, `case`, `cases`, `shell` |
| `config/analysis.template.yaml` | Analysis settings template (rendered per experiment) |
| `config/experiment.template.yaml` | Experiment settings template (rendered per experiment) |

### 1.1 ls3dvar.sh

Start-up, in order:

0. Works out where things are: `HRRRCAST_REPO` (default: the checkout this script is in;
   `/opt/hrrrcast` in the image), `PYTHONPATH` (adds `<repo>/wxldas` and `<repo>` if missing), `DATA`
   (default `/data`; stops with a message if it can't be created, so outside the container set it),
   `MODELS` (`/models` if it holds `model.keras`, else `<repo>/net-diffusion`) and `CUDA_CACHE_PATH`
   (default `~/.nv/ComputeCache`; `/cache/nv` in the image).
1. `case NAME` / `cases` are handled first (the case names the domain): `cases` lists `cases/*.env`
   with their first comment line; `case NAME` reads `cases/NAME.env` and exports every `KEY=value` not
   already set in the environment. `DOMAIN` always comes from the case.
2. Sources `domains/$DOMAIN.env` (or `DOMAIN_FILE`) for `SUB_BBOX`, `SUB_HALO`, `ASOS_NETWORKS`.
3. Sets the folders: `RUN_BASE=$DATA/runs/$DOMAIN`, `ASOS_IODA_DIR=$DATA/ioda/asos/$DOMAIN`,
   `IEM_ASOS_ROOT=$DATA/wxbox/datasets/iem-asos`.
4. Links `$MODELS/model.keras` and `$MODELS/normalize-stats.nc` into `<repo>/net-diffusion/` (skipped when
   `MODELS` is that folder).
5. Sets defaults for every setting (table in [04_cycling.md](04_cycling.md#6-settings-reference)) and maps
   `CONTROL` to `CONTROL_VECTOR` (`hybrid` is accepted for `pca`; anything else stops).

Commands:

| Command | Function | What it runs |
|---|---|---|
| `check` | `do_check` | where it runs (container or own environment), repo, data and model folders, GPU name, TensorFlow and GPU visibility, imports (`ls3dvar`, `requests`, `boto3`, `yaml`, `netCDF4`, `pandas`, `xarray`, `numcodecs`), which B matrices the code has, `wgrib2`, the two weight files, `run_cycles` importable |
| `stage S [E]` | `do_stage` | `scripts/realtime/stage_reference.sh S E` |
| `mrms S [E]` | `do_mrms` | `mrms_stage.py --start S --end E --out $DATA/mrms/$DOMAIN --grid-npz <first staged hrrr npz>` |
| `asos S [E]` | `do_asos` | the IEM sync per network (unless `ASOS_SKIP_SYNC`), then `iem_to_ioda.py` on the domain box |
| `obsdb S [E]` | `do_obsdb` | renders `obsdb_cycles.template.yaml`, runs `build_obsdb_cycles.py` |
| `cycle S [E]` | `do_cycle` | the four commands above for the hours needed (unless `SKIP_PREP`), renders the two templates, runs `CYCLE_CMD` on the experiment yaml |
| `case NAME` | `do_case` | `do_cycle START END` with the case's settings; experiment `<case>_<control>` |
| `cases` | | list the presets |
| `shell` | | `bash` |
| anything else | | run as a command, e.g. `python -m ls3dvar.cli.run_cycles results ...` |

Helpers: `hours S E` (list of hours), `render TEMPLATE OUT` (fills `${UPPER_CASE}` placeholders from the
environment and leaves `${lower_case}` for the tools), `shift_h T N` (T plus N hours), `find_ref_npz`
(first staged hrrr npz, for the grid), `npz_bbox` (domain box of a staged npz, padded).

Each step command is a variable, so a step can be replaced without editing the script: `STAGE_CMD`,
`MRMS_CMD`, `ASOS_SYNC_CMD`, `ASOS_IODA_CMD`, `ASOS_SYNC_ARGS` (default `--workers 3`; `--months N` reaching back to the first cycle's month is added unless the variable sets `--months`, `--year`, `--start-year` or `--full`),
`OBSDB_CMD`, `CYCLE_CMD` (default `python -m ls3dvar.cli.run_cycles run`).

### 1.2 config/experiment.template.yaml

Rendered to `$DATA/runs/<domain>/config/experiment_<exp>.yaml` and read by `ls3dvar.cli.run_cycles`.
Every key, with the full list of possible keys in `wxldas/ls3dvar/configs/experiment_example.yaml`:

| Key | Value in the template | Meaning |
|---|---|---|
| `experiment.name` | `${EXP_NAME}` | folder name under `output_dir` |
| `experiment.start`, `end` | `${START}`, `${END}` | first and last analysis hour |
| `experiment.output_dir` | `${DATA}/experiments/${DOMAIN}` | |
| `experiment.code` | `ls3dvar` | which modules run the steps (`ls3dvar`, or `mantari` for the old package) |
| `experiment.deterministic` | `false` | `true`: bit-reproducible TF (about 1.5 times slower) |
| `experiment.resume` | `true` | skip steps whose output exists (see 04_cycling.md) |
| `paths.reference_dir` | `${DATA}/runs/${DOMAIN}/reference/hrrr_ana` | staged HRRR/GFS per cycle |
| `paths.obsdb_root` | `${DATA}/obsdb/${DOMAIN}` | per-cycle observation files |
| `background.first_cycle` | `reference_forecast` | first background: 1-h forecast from the HRRR analysis at H-1 |
| `background.source` | `cycled` | later backgrounds: 1-h forecast from the previous analysis |
| `background.lead` | `1` | |
| `background.blend.enabled` | `false` | large-scale blend toward GFS |
| `observations.types` | the obsdb types found | e.g. `[asos]` |
| `observations.holdout_stations` | `${HOLDOUT}` | `k/n` or `null` |
| `analysis.enabled` | `true` | |
| `analysis.base_config` | the rendered analysis yaml | |
| `analysis.truth` | `true` | pass the HRRR analysis to the analysis for "vs TRUTH" scores |
| `forecast.leads`, `forecast.from` | `${LEADS}`, `[an, bg]` | |
| `verification.enabled`, `qc` | `${VERIFY}`, `true` | |
| `runtime.step_timeout`, `analysis_timeout` | `900`, `1800` | seconds |
| `runtime.retries`, `retry_wait` | `3`, `20` | |
| `prep.*`, `post.*`, `push.enabled` | off | `run/ls3dvar.sh` stages inputs itself; no plots, no upload |

### 1.3 config/analysis.template.yaml

Rendered to `$DATA/runs/<domain>/config/analysis_<exp>.yaml`; `run_cycles` copies it per cycle and adds
the cycle's files. Read by `ls3dvar.cli.run_analysis` (section by section in
[../../wxldas/docs/run_analysis.md](../../wxldas/docs/run_analysis.md)).

| Key | Template value | Meaning |
|---|---|---|
| `forecast_engine.model_path` | `${MODELS}/model.keras` | HRRRCast network |
| `normalize_stats_nc` | `${MODELS}/normalize-stats.nc` | per-channel mean and std |
| `channel_stats` | `{}` | explicit `{NAME: {mean, std}}` overrides |
| `observations.variables` | T2M, D2M, station pressure, U10, V10 (IODA names) | documentation only (see below) |
| `observations.interpolation` | `nearest` | documentation only: H(x) always takes the nearest grid cell |
| `observations.wind_rotation` | `grid` | model winds are grid-relative, rotated to earth-relative (`earth`: not rotated; `auto`: pick the smaller O-B) |
| `observations.pressure_height_correction` | `true` | hydrostatic correction of model pressure to the station height |
| `observations.temperature_height_correction` | off (6.5 / 1.8 K/km) | lapse-rate correction of T2M / D2M |
| `observations.time_window` | on, 30 min, `nearest`, untimed dropped | which reports enter |
| `ls3dvar.control_vector` | `${CONTROL_VECTOR}` | `blocks` (surface 3DVar, no latent) or `pca` (hybrid latent + blocks) |
| `ls3dvar.nmodes`, `corr_length`, `sigma_b` | `${NMODES}`, `${CORR_LENGTH}`, `${SIGMA_B}` | hybrid latent B |
| `ls3dvar.eof_file`, `eof_save` | `${EOF_FILE}`, `${EOF_SAVE}` | fixed EOF basis |
| `ls3dvar.latent_sea_weight`, `latent_taper`, `latent_mask_vars` | `${LATENT_SEA_WEIGHT}`, `${LATENT_TAPER}`, `[T2M, D2M, U10, V10]` | damp latent increments over open water |
| `ls3dvar.outer_loops`, `max_iterations` | `1`, `40` | solver |
| `ls3dvar.blocks` | T2M 0.4 K L10 land; D2M 1.2 K L10 land; PRES 40 Pa L10; U10, V10 1.5 m/s L10 land; REFC 15 dBZ L2 | state blocks: `sigma` in physical units, `L` in model cells |
| `ls3dvar.holdout_stations` | `${HOLDOUT}` | |
| `ls3dvar.observation_errors` | 1.5 K, 1.5 K, 50 Pa, 2 m/s, 2 m/s | sigma_o per variable |
| `ls3dvar.obs_qc` | on: network check 3 sigma; buddy 75 km, k 2, at least 2 buddies, at most 20% rejected; error scale asos 1.0, tempest 1.5, grenade 1.0 | |
| `ls3dvar.observation_filter` | on, innovation thresholds 10 K, 15 K, 300 Pa, 10 m/s, 10 m/s | gross check on O-B |
| `ls3dvar.pseudo_obs` | on, box 2, REFC error 3 dBZ, floor 0 dBZ, `clip_floor: true` | MRMS superobs; the analysis REFC is kept at or above 0 dBZ |
| `ls3dvar.refc_source` | `mrms`, `${DATA}/mrms/${DOMAIN}`, `refc_t_mean` | |
| `ls3dvar.insert` | none | overwrite channels with the reference after the solve |
| `ls3dvar.stop_rel_dj` | `0.005` | stop when J improves less than 0.5% over 5 evaluations |
| `outputs.*` | save latent, analysis npz, coefficients | |

Keys in the template that the code does not read (kept for compatibility with older configs, changing
them has no effect): `lead_hour`, `observations.variables` (the five variables are fixed in
`run_analysis.VARIABLES`), `observations.interpolation` (always nearest cell),
`ls3dvar.enabled`, `ls3dvar.minimum_observation_error`, `ls3dvar.bias_correction`,
`background_weight`, `observation_weight`, `optimizer` (the solver is L-BFGS-B with
`max_iterations`), `compare_to_operational`, and `outputs.save_*` except `save_obs_diag`.

## 2. docker/

| File | Role |
|---|---|
| `Dockerfile` | Builds the image `hrrrcast-ls3dvar` |
| `compose.yaml` | `docker compose` service `ls3dvar`: same as `run.sh`, for use from a checkout |
| `run.sh` | Host wrapper around `docker run` (copied to the top of the bundle) |
| `build_bundle.sh` | Rebuilds the image from the committed code (`git archive HEAD`, so no local files or weights get in) as `hrrrcast-ls3dvar:<commit>` and `:latest`, tests it (code version, case presets, `test_bmatrix`, `test_decoder_recompute`, `run.sh check` on the GPU), and packages a new bundle `wxdas_<commit>` next to the old one: image tar, source snapshot, `run.sh`, README, `SHA256SUMS` and `models/` (hard-linked from the old bundle), about 5 GB. No example data by default: users start with an empty data folder and `run.sh case NAME` stages the inputs; `--with-data` adds the old bundle's `ls3dvar-*` folders. `--upload` copies it to `s3://mantari-cast1/wxdas_<commit>.tar` and `handoff/wxdas_<commit>/` (SSO profile; never overwrites). `--help` lists the options |
| `entrypoint.sh` | Three lines that start `run/ls3dvar.sh`, kept so that older images and code overlays that start `docker/entrypoint.sh` still work |
| `README.md` | Settings reference for the container |

### 2.1 Dockerfile

- Base `mambaorg/micromamba:1.5.10-jammy` (Ubuntu 22.04). System packages `git ca-certificates curl
  tzdata`, installed with `DEBIAN_FRONTEND=noninteractive` so the build doesn't stop at the time-zone
  prompt.
- The Python environment comes from the conda lock `aws/conda-linux-64.lock` (TensorFlow 2.15 with CUDA
  12, `wgrib2`; the same environment as the AWS forecast instances), so builds are reproducible. A `pip`
  step adds `requests boto3 pyyaml netCDF4 pandas xarray numcodecs` only if the lock lacks them.
- The repository is copied to `/opt/hrrrcast` and made writable for any user id
  (`chmod -R a+rwX`), because `run.sh` runs the container as your uid so the files it writes are yours.
- Environment: `HRRRCAST_REPO=/opt/hrrrcast`, `PYTHONPATH=/opt/hrrrcast/wxldas:/opt/hrrrcast`,
  `DATA=/data`, `MODELS=/models`, `CUDA_CACHE_PATH=/cache/nv`, `TF_FORCE_GPU_ALLOW_GROWTH=true`,
  `PYTHONUNBUFFERED=1`, `HOME=/tmp`, `HRRRCAST_NO_CONDA=1` (the repo's shell scripts don't activate conda).
- Volumes `/models`, `/data`, `/cache`. No credentials and no model weights are in the image.
- Entry point: micromamba's `_entrypoint.sh` (activates the environment), then `run/ls3dvar.sh`;
  default command `check`.

Build from a checkout: `docker compose -f docker/compose.yaml build` (about 15 minutes, needs network).

### 2.2 run.sh (host side)

```bash
DATA_DIR=<data folder> [settings...] ./run.sh <run/ls3dvar.sh command> [args]
```

It runs `docker run --rm --gpus all --shm-size 8g --user $(id -u):$(id -g)` with three mounts:

| Host | Container | Mode |
|---|---|---|
| `MODELS_DIR` (default `<bundle>/models/net-diffusion`) | `/models` | read-only |
| `DATA_DIR` (required) | `/data` | read-write |
| `NV_CACHE` (default `~/.nv/ComputeCache`) | `/cache/nv` | read-write (CUDA kernel cache) |

It passes these settings to the container when they are set on the host: `DOMAIN HOLDOUT LEADS VERIFY
SKIP_PREP ASOS_SKIP_SYNC EXP_NAME CONTROL SIGMA_B NMODES CORR_LENGTH EOF_FILE EOF_SAVE LATENT_SEA_WEIGHT
LATENT_TAPER`. `IMAGE` picks the image (default `hrrrcast-ls3dvar:latest`); `DOCKER_ARGS` adds any
`docker run` options, typically the source mounts:

```bash
S=~/merge/commit/hrrrcast-ls3dvar
export DOCKER_ARGS="-v $S/wxldas:/opt/hrrrcast/wxldas -v $S/run:/opt/hrrrcast/run -v $S/docker:/opt/hrrrcast/docker -v $S/cases:/opt/hrrrcast/cases"
```

It stops with a message if `model.keras` is missing from `MODELS_DIR`.

### 2.3 compose.yaml

Service `ls3dvar`, image `hrrrcast-ls3dvar:latest`, GPU reservation, the same three mounts
(`MODELS_DIR`, `DATA_DIR` optional: without them the service still builds) and the same environment
variables as `run.sh`. Use it from a checkout:

```bash
DATA_DIR=$PWD/data MODELS_DIR=$PWD/net-diffusion docker compose -f docker/compose.yaml run --rm ls3dvar check
CONTROL=pca docker compose -f docker/compose.yaml run --rm ls3dvar case fl_panhandle_20261124
```

## 3. cases/

One file per run preset, `cases/<name>.env`, `KEY=value` lines (shell syntax, no spaces around `=`).
The first comment line is the description `run.sh cases` shows.

| Key | Required | Meaning |
|---|---|---|
| `DOMAIN` | yes | a file in `domains/` |
| `START`, `END` | yes | first and last analysis hour, `YYYY-MM-DDTHH` |
| `HOLDOUT` | no | `k/n` or `null` |
| `LEADS` | no | e.g. `[1, 2, 3]` |
| `VERIFY` | no | `true` / `false` |
| any other setting | no | e.g. `CONTROL=pca`, `SIGMA_B=5` |

| Case | Domain | Period | Notes |
|---|---|---|---|
| `fl_panhandle_20261124` | `fl_panhandle` | 2026-11-24 12 to 15Z | hold-out 0/5, leads 1 to 3 |
| `fl_big1100km_20261124` | `fl_big1100km` | 2026-11-24 12 to 15Z | the slides' case: hold-out 0/5, leads 1 to 3, blocks; [06_case_fl_big1100km.md](06_case_fl_big1100km.md) |
| `socal_20261124` | `socal` | 2026-11-24 12 to 14Z | hold-out 0/5, leads 1 to 3 |

## 4. domains/

One file per cropped domain, `domains/<name>.env`, sourced by `run/ls3dvar.sh` (shell syntax):

| Key | Meaning |
|---|---|
| `SUB_BBOX` | region of interest `N,W,S,E` in degrees (west negative) |
| `SUB_HALO` | extra HRRR cells on every side (default 40 = 120 km) |
| `DOMAIN_NAME` | the name, used in folder names |
| `ASOS_NETWORKS` | IEM state networks to mirror, e.g. `"FL_ASOS AL_ASOS GA_ASOS MS_ASOS"` |

`run_cycle.sh` turns `SUB_BBOX` + `SUB_HALO` into a crop whose size HRRRCast accepts (height mod 8 = 3,
width mod 8 = 7); see [../subdomain.md](../subdomain.md). Domains in the repo: `socal` (check prints
`bbox=36.258,-119.994,31.942,-115.776 halo=40`), `fl_panhandle` (`SUB_BBOX=32.9,-88.6,28.4,-84.0`,
halo 40: 267 x 247 cells, 26.7 to 34.5 N, 90.4 to 81.8 W) and `fl_big1100km` (the same box with halo
100: 387 x 367 cells, 24.9 to 36.3 N, 92.3 to 79.5 W; the slides' domain). Adding a domain: write the file, stage one hour, check the printed
`model_input=(1, H, W, 140)`.

## 5. scripts/realtime/

Standalone input-staging scripts. The container calls them; each also runs by hand. Details and output
formats: [03_inputs.md](03_inputs.md).

| File | Called by | Does | Main options |
|---|---|---|---|
| `stage_reference.sh` | `stage` | per hour: `run_cycle.sh H 1 1 1` if not staged, then relative links into `reference/hrrr_ana/<cycle>/`, `manifest.txt` | `START END [--no-run]`; env `RUN_BASE`, `SUBRUN`, `REF_ROOT`, `HRRRCAST_REPO` |
| `mrms_stage.py` | `mrms` | MRMS composite reflectivity, 2-min frames in (t - window, t], mapped to the model grid | `--start --end --out --grid-npz` (or `--ref-dir`) `--step-min 60 --window-min 30 --max-dist-km 2.5 --keep-grib` |
| `sync_iem_asos.py` | `asos` | mirror IEM ASOS station CSVs, per network and month | `--network --local-root --months N` / `--year Y` `--workers` |
| `iem/iem_to_ioda.py` | `asos` | IEM CSVs to IODA v3, one file per hour | `--start --end --step 1h --half-width 30m --bbox S,W,N,E --outdir --at-level-names` |
| `iem/common.py` | `iem_to_ioda.py` | shared settings of the obs ETL scripts: data roots (`WXBOX_DATA_ROOT`), logging, zarr helpers | |
| `asos-stations.csv` | (not read by the container steps) | worldwide ASOS station list, `stid,lat,lon`; kept for reference | |
| `build_obsdb_cycles.py` | `obsdb` | per-cycle obs database from raw IODA: window, domain, duplicates, nearest per station, elevation fill | `CONFIG --start --end --types --output-root --dry-run` (times `YYYYMMDDTHHZ`) |
| `obsdb_cycles.template.yaml` | `obsdb` | settings for `build_obsdb_cycles.py`: input patterns per type, window, search hours, output pattern | rendered to `runs/<domain>/obsdb_cycles.yaml` |

`.gitignore` ignores `scripts/*` except `scripts/realtime/`, so new staging scripts must go there to be
committed.

## 6. aws/ls3dvar/

Runs one case on a GPU EC2 instance; full guide in [../../aws/ls3dvar/README.md](../../aws/ls3dvar/README.md).

| File | Role |
|---|---|
| `launch.sh` | On your workstation: checks access (SSO profile), uploads this checkout's `wxldas/ run/ docker/ cases/ scripts/realtime/` to S3, launches one instance with the user-data, prints how to follow it |
| `user_data.body.sh` | On the instance, at first boot: downloads the bundle, loads the image, mounts the uploaded code over it, runs `run.sh check` and `run.sh case`, makes slide figures if the data folder has the script, copies results to S3, terminates |
| `README.md` | Guide: permissions, commands, outputs, troubleshooting |

`launch.sh` options: `--case NAME` or `--cycle "START END"`, `--control blocks|pca`, `--env "K=V ..."`,
`--bundle-s3` (default `s3://mantari-cast1/wxdas_df24c0f.tar`), `--data-seed` (bundle data folder to
start from), `--out-s3` (default `s3://mantari-cast1/ls3dvar-runs`), `--instance-type` (`g5.xlarge`),
`--instance-profile` (`hrrrcast-runner`), `--profile` (`mantari`), `--region` (`us-east-1`),
`--volume-size` (300 GB), `--max-hours` (6, watchdog), `--key-name`, `--subnet-id`,
`--security-group-ids`, `--keep`, `--dry-run`.

## 7. aws/ (HRRRCast-live forecast deployment)

These files run HRRRCast forecasts (no data assimilation) on AWS and came with HRRRCast-live. LS-3DVar
doesn't need them, except the conda lock that the Docker image is built from.

| File | Role |
|---|---|
| `conda-linux-64.lock`, `environment.aws.yaml`, `virtual-packages.yaml`, `validate_lock.sh` | The locked Python environment (also used by the Docker image) and its check |
| `setup_gpu.sh` | Installs that environment on a GPU instance |
| `run_on_ec2.sh`, `user_data.sh` | One on-demand forecast on a GPU instance |
| `run_subdomain_forecast.sh`, `domain_test.sh`, `run_domain_test.sh` | Forecasts on cropped domains; full vs crop comparison |
| `launch_hindcast.sh`, `run_hindcast.sh`, `run_hindcast_cycle.sh`, `deploy_hindcast.sh`, `lambda/hindcast_handler.py` | Multi-cycle hindcasts |
| `deploy_scheduler.sh`, `lambda/handler.py`, `pick_cycle.sh` | Hourly scheduled forecasts |
| `run_plots.sh`, `status.sh` | Plots from S3; what is running |
| `README_aws.md`, `README_aws_mvp.md`, `wgrib2-compat-linux64/` | Guides; wgrib2 build notes |

## 8. docs/

| File | Content |
|---|---|
| `docs/ls3dvar/README.md` | Index of these pages, overview, terms |
| `docs/ls3dvar/01_connections.md` | How the repository level connects to wxldas; Docker or your own environment |
| `docs/ls3dvar/02_quickstart.md` | Run the Florida case from scratch, with Docker or in your own environment |
| `docs/ls3dvar/03_inputs.md` | Inputs, data folder, staging steps |
| `docs/ls3dvar/04_cycling.md` | What a cycle runs, outputs, resume, settings |
| `docs/ls3dvar/05_repo_reference.md` | This page |
| `docs/ls3dvar/06_case_fl_big1100km.md` | The slides' case: domain, run, checks, numbers to compare |
| `docs/subdomain.md` | HRRRCast on cropped domains (from HRRRCast-live) |
| `wxldas/docs/` | The `ls3dvar` package: modules, classes, functions, call graphs |
