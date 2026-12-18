# 04. Cycling: what `run.sh case` and `run.sh cycle` run

This page follows one command from the shell down to the Python modules, and lists every file a
cycle writes. The analysis itself (`ls3dvar.cli.run_analysis`) is the subject of 04_analysis.md.

## 1. The call chain

```
./run.sh case fl_panhandle_20261124                        host: wxdas/run.sh (or docker/run.sh)
  docker run --gpus all  -v DATA_DIR:/data  -v MODELS_DIR:/models  -e CONTROL ... hrrrcast-ls3dvar
    run/ls3dvar.sh case fl_panhandle_20261124              container, as your uid (or run directly)
      read cases/fl_panhandle_20261124.env                 DOMAIN, START, END, HOLDOUT, LEADS, VERIFY
      source domains/fl_panhandle.env                      SUB_BBOX, SUB_HALO, ASOS_NETWORKS
      link /models/* -> /opt/hrrrcast/net-diffusion/
      do_cycle START END
        stage, mrms, asos, obsdb  (skipped with SKIP_PREP=1; see 03_inputs.md)
        render run/config/analysis.template.yaml      -> /data/runs/<domain>/config/analysis_<exp>.yaml
        render run/config/experiment.template.yaml    -> /data/runs/<domain>/config/experiment_<exp>.yaml
        python -m ls3dvar.cli.run_cycles run experiment_<exp>.yaml
          for each hour H in START..END:
            background   python -m ls3dvar.cli.make_forecast_background   (or a copy of the previous F01)
            analysis     python -m ls3dvar.cli.run_analysis --config <H>/config.yaml
            forecasts    python -m ls3dvar.cli.make_forecast_background   (from an and from bg)
            verification python -m ls3dvar.cli.verify_state               (lead 0, 1, 2, 3)
          summary tables
```

Each step is a separate Python process, started by `ls3dvar.workflow.core.Steps.run`, with its own
log file, a timeout and retries (the whole process group is stopped on timeout). A step counts as done
when its output file exists and is not empty; that is what resume relies on (section 5).

`run.sh cycle START END` is the same without the case file: the domain, hold-out and leads come from
the environment (`DOMAIN=fl_panhandle HOLDOUT=0/5 ./run.sh cycle 2026-11-24T12 2026-11-24T15`), and
the experiment is named `<domain>_<START>` unless `EXP_NAME` is set.

## 2. The two settings files

`do_cycle` fills `${UPPER_CASE}` placeholders in two templates from the environment and writes the
results to `runs/<domain>/config/`. The run reads only these rendered files, so they are the exact record
of what ran. To change a setting that has no environment variable, edit the template (it is in the
mounted source) and run again under a new `EXP_NAME`.

### experiment_<exp>.yaml (read by `run_cycles`)

| Section | Keys that matter | Set from |
|---|---|---|
| `experiment` | `name`, `start`, `end`, `output_dir` (`/data/experiments/<domain>`), `resume: true` | `EXP_NAME`, `START`, `END` |
| `paths` | `reference_dir` (`runs/<domain>/reference/hrrr_ana`), `obsdb_root` (`obsdb/<domain>`) | `DOMAIN` |
| `background` | `first_cycle: reference_forecast`, `source: cycled`, `lead: 1`, `blend.enabled: false` | template |
| `observations` | `types` (the folders found under `obsdb/<domain>/`), `holdout_stations` | `HOLDOUT` |
| `analysis` | `base_config` (the analysis yaml), `truth: true` (score against the HRRR analysis) | |
| `forecast` | `leads`, `from: [an, bg]` | `LEADS` |
| `verification` | `enabled`, `qc: true` | `VERIFY` |
| `runtime` | `step_timeout: 900`, `analysis_timeout: 1800` (s), `retries: 3`, `retry_wait: 20` | template |
| `prep`, `post`, `push` | all off (`run/ls3dvar.sh` stages inputs itself) | template |

The full list of keys with comments: `wxldas/ls3dvar/configs/experiment_example.yaml`.

### analysis_<exp>.yaml (read by `run_analysis`, once per cycle)

| Section | What it sets |
|---|---|
| `forecast_engine`, `normalize_stats_nc` | weights (`/models/model.keras`, `/models/normalize-stats.nc`), diffusion on, 1 member |
| `observations` | grid wind rotation, pressure height correction, the 30-minute time window (the five assimilated variables, T2M, D2M, station pressure, U10, V10, are fixed in the code) |
| `ls3dvar.control_vector` | `blocks` or `pca` (`CONTROL`) |
| `ls3dvar.blocks` | the six surface blocks: variable, `sigma` (background error, physical units), `L` (length scale, model cells of 3 km), `mask` (`land` or `none`) |
| `ls3dvar.nmodes`, `corr_length`, `sigma_b`, `eof_file`, `eof_save`, `latent_sea_weight`, `latent_taper`, `latent_mask_vars` | hybrid only (`NMODES`, `CORR_LENGTH`, `SIGMA_B`, `EOF_FILE`, `EOF_SAVE`, `LATENT_SEA_WEIGHT`, `LATENT_TAPER`) |
| `ls3dvar.observation_errors`, `minimum_observation_error` | observation error per variable (K, K, Pa, m/s, m/s) |
| `ls3dvar.obs_qc`, `observation_filter` | buddy check, network check, error scaling per network, innovation thresholds |
| `ls3dvar.pseudo_obs`, `refc_source` | MRMS REFC as pseudo-observations: superob box 2 cells, error 3 dBZ, field `refc_t_mean` from `mrms/<domain>` |
| `ls3dvar.max_iterations`, `outer_loops`, `stop_rel_dj` | solver limits (40 iterations, 1 outer loop, stop when J improves less than 0.5% over 5 evaluations) |
| `outputs` | which npz and diagnostics files to write |

The current values, with the reason for each, are in `run/config/analysis.template.yaml`.

**Per cycle**, `run_cycles` copies the analysis yaml to `<exp>/<cycle>/config.yaml` and sets
`hrrr_npz` (the background), `gfs_npz`, the observation folders of that cycle
(`observations.providers`), `outputs.directory` (`<exp>/<cycle>/ls3dvar`) and the hold-out.

## 3. One cycle, step by step

For hour `H` (folder `<exp>/<cycle>/`):

### 3.1 Background: `background.npz`

| Case | What happens |
|---|---|
| First cycle (`background.first_cycle: reference_forecast`) | `make_forecast_background --hrrr-npz <ref>/<H-1>/hrrr_*.npz --gfs-npz <ref>/<H-1>/gfs_*.npz --lead 1 --out background.npz`: a 1-h HRRRCast forecast from the HRRR analysis at `H-1`. About 2 minutes, most of it loading the model |
| Later cycles (`source: cycled`) | copy of `<H-1>/fcst_an_f01.npz`, the 1-h forecast from the previous analysis (made in step 3.3) |
| Previous F01 missing (e.g. a single later cycle) | falls back to the cold start above and logs `(no ...: cold start instead of cycling)` |
| `source: forecast_dir` | `<forecast_dir>/<H-L>/fcst_fLL.npz` from `run_forecasts.py` (not used by the container) |

Each cycle starts with `cycle k/N  <cycle>`, and each step with its number: `[1/4 background]`,
`[2/4 analysis]`, `[3/4 forecasts]`, `[4/4 verification]`. The background line says which case ran:
`[1/4 background] cold start: 1-h forecast from the reference HRRR analysis 20261124T11Z` or
`[1/4 background] cycled: the 1-h forecast from the analysis of 20261124T12Z`.

Optional **blend** (`background.blend.enabled`, off): nudges the large scales of the background toward
GFS (`ls3dvar.cli.large_scale_blend`), keeping the raw background as `background_raw.npz`.

### 3.2 Analysis: `analysis.npz`

`python -m ls3dvar.cli.run_analysis --config config.yaml --truth-npz <ref>/<H>/hrrr_*.npz --analysis-out
analysis.npz`, log `analysis.log`. In order, it:

1. loads the background and HRRRCast, and encodes the background to the latent state $`\mathbf z_b`$,
2. reads the observations of `H`, applies QC, splits off the held-out stations,
3. turns MRMS reflectivity into pseudo-observations (superobs over boxes of 2 cells, about 6 km),
4. builds B (blocks, or hybrid PCA + blocks) and minimizes the cost function with L-BFGS,
5. writes the analysis, diagnostics and the per-observation O-B / O-A file.

Two tools read a finished experiment (no GPU, any environment with the package):

- `python -m ls3dvar.tools.desroziers <exp>`: Desroziers diagnostics from `obs_diag_all.csv`, per
  variable: the observation and background errors the departures imply ($`\sigma_o^2\approx E[d_a d_b]`$,
  $`\sigma_b^2\approx E[(d_b-d_a)d_b]`$) next to the observation error used, and the held-out stations
  as a check. For tuning the block sigmas, sigma_b and the observation errors (how it was done for
  fl_big1100km: page 06, section 8).
- `python -m ls3dvar.tools.refc_compare --data <DATA_DIR> --domain <domain> --exp <name> --models <models>`:
  REFC of MRMS, the HRRR analysis, background and analysis per cycle (page 06, section 7).

What to look for in the log, in order:

```
after QC: 176 ... station hold-out 0/5: 29 stations never assimilated        how many obs went in
GPU        : 1 visible (/physical_device:GPU:0)                             no GPU: the step stops (exit 4)
STRUCTURED B: nmodes=65 of C=256 (variance kept 99.4%) ...                    hybrid only
HYBRID: latent block=68,510  state blocks=6 x 65,949                          size of the control vector (0 latent = blocks)
ITER=001 J= ... Jb= ... Jt2m= ... Jpo_REFC= ...                               one line per iteration
EARLY STOP: stall, best J improved 0.446% over the last 5 evaluations         normal stop
Jb by control part: latent 61.2 (21%) | T2M 120.4 (41%) | ... | REFC 57.1 (19%)   who did the fitting (hybrid)
CHI2: 2J/p 0.62 (p=...) | 2Jb/p ... | t2m 2Jo/p 0.31 (bg 0.83, p=198) | ...      chi-square: about 1 when B and R fit
t2m  assimilated: 1.0433 -> 0.9736 (+6.68%)   held-out: 1.1660 -> 1.1368      O-B -> O-A rms
latent increment rms = ...   state increment rms = ...                        size of the correction
vs TRUTH  rms(bg-truth) -> rms(an-truth) [all | near obs | far-land | far-sea]   against the HRRR analysis
```

The analysis takes about 2.5 minutes on the laptop; the iterations themselves about 30 seconds.

### 3.3 Forecasts: `fcst_an_fLL.npz`, `fcst_bg_fLL.npz`

`make_forecast_background --hrrr-npz analysis.npz --gfs-npz <ref>/<H>/gfs_*.npz --lead 1 2 3 --out
fcst_an_f{lead:02d}.npz`, and the same from `background.npz`. The forecast from the background is
the "no DA" comparison: both start at `H` from the same model, one with and one without this cycle's
observations. `fcst_an_f01.npz` is also the next cycle's background. About 2.5 to 4 minutes each.

### 3.4 Verification: rows in `verification.csv`

`python -m ls3dvar.cli.verify_state` once per lead (0 and each forecast lead), comparing:

- **against observations**: the obs database of the valid time, interpolated the same way as in the
  analysis, with QC (`--qc`); `n`, `bias` = mean(model - obs), `rms`.
- **against the HRRR analysis** (`truth_all`, `truth_land`, `truth_sea`): RMS over the whole grid, in
  physical units, when the reference at the valid time exists.

States: `an` and `bg` (and `raw` with a blend). With a hold-out, every call is repeated with
`--subset heldout` into `verification_heldout.csv`. A `.verified` file marks the cycle as done.

## 4. Files of an experiment

```
experiments/<domain>/<exp>/
  run.log                       console output of the whole run, with the summary tables at the end
  progress.json                 current cycle and step (used by `run_cycles status`)
  experiment.yaml               copy of the experiment settings
  base_config.yaml              the analysis settings as run (before the per-cycle edits)
  experiment_resolved.json      all settings after defaults (compared on resume)
  code_version.txt              code name, git commit, deterministic flag (compared on resume)
  verification.csv              one row per cycle, lead, state (an/bg) and variable
  verification_heldout.csv      the same, held-out stations only
  obs_diag_all.csv              every observation of every cycle: O-B, O-A, QC code and reason, status
                                (assimilated, held_out, rejected_*); written at the end and by `results`
  obs_diag_summary.csv          n and mean / rms of O-B and O-A per cycle, variable and status
  bias_state.json               with BIAS_CORR=on: the bias added to the background, per cycle and variable
  20261124T12Z/
    background.npz              x_b (HRRRCast input format, valid at H)
    background.log
    config.yaml                 the analysis settings of this cycle
    analysis.npz                x_a (same format, plus latent_analysis and latent_background)
    analysis.log
    obs_diag_<cycle>.nc/.csv    every station report: ObsValue, ObsError, hofx0 = H(x_b), hofx1 = H(x_a),
                                ombg, oman, EffectiveQC (0 assimilated, 1 held out, 2 blacklist,
                                3 network check, 4 buddy check, 5 innovation check)
    obsdiag_<obs file>.nc4      each input obs file (e.g. obsdiag_asos_obs_20261124T12Z.nc4) in its own layout:
                                the same Location, groups and attributes, plus hofx0, hofx1, ombg, oman,
                                EffectiveError, EffectiveQC per observed variable (6 missing, 7 not used)
    refc_diag_<cycle>.nc        MRMS pseudo-observation tiles: O-B, O-A
    ls3dvar/                    analysis working folder
      sigma_b_sweep.csv         one row per B tried (normally one): increments, O-B -> O-A per variable
      <tag>/                    one folder per B; <tag> names it, e.g.
                                T2M-land0.4L10_..._REFC15L2 (blocks), pca_L1_sb5_T2M-... (hybrid)
        analysis_t2m_d2m_ps.npz     the analysis (copied to ../../analysis.npz)
        increment_t2m_d2m_ps.npz    x_a - x_b, x_b, x_a, latent_b, latent_a
        lbfgs_history_outer_00.csv  one row per solver evaluation: J, Jb, Jo per group, |grad|
        cost_convergence_outer_00.png, observation_costs_outer_00.png, innovation_gradient_outer_00.png
        station_report_stn0of5.csv  per station: O-B, O-A, held-out flag, QC rejections
        obs_diag_<cycle>.nc/.csv, obsdiag_<obs file>.nc4, refc_diag_<cycle>.nc   (originals of the copies above)
    fcst_an_f01.npz ... f03     forecasts from the analysis
    fcst_bg_f01.npz ... f03     forecasts from the background
    fcst_an.log, fcst_bg.log
    verify.log, verify_heldout.log
    .verified
```

The npz files are large (the full model state). `obs_diag_*.nc`, the two csv files and `run.log` are
the small ones to keep or share.

## 5. Resume

Running the same experiment again (same `EXP_NAME`) continues it: every step whose output file already
exists and is non-empty is skipped, and verification is skipped for cycles with `.verified`. This makes
it safe to rerun after a crash or a timeout, or to extend `END`.

Before resuming, `run_cycles` compares the new settings with `experiment_resolved.json` and the code
version with `code_version.txt`, and refuses to continue if they differ (only `start`, `end`, `resume`
and the `runtime`, `prep`, `post`, `push` sections may change). Two consequences:

- **Use a new `EXP_NAME` for every variant** (another `CONTROL`, `SIGMA_B`, hold-out, ...).
- Inside the container the code version reads `ls3dvar nogit` (the image has no `.git`), so changing
  the **code** under the same experiment name is not detected. Use a new name after a code change.

To start an experiment over, delete its folder. To force a resume despite the check, call `run_cycles`
yourself with `--force` (section 7).

## 6. Settings reference

The environment variables that change a run (pass them before `./run.sh`):

| Variable | Default | Effect |
|---|---|---|
| `DOMAIN` | `socal`, or the case's | which `domains/<name>.env` |
| `EXP_NAME` | `<case>_<control>` or `<domain>_<START>` | experiment folder name |
| `START`, `END` | the case's | override the period (`case` only) |
| `HOLDOUT` | case's, else `null` | `k/n`: withhold stations with `crc32(station id) % n == k`; `null`: assimilate all |
| `LEADS` | `[1, 2, 3]` | forecast leads in hours |
| `VERIFY` | `true` | `false`: no forecasts, no verification, inputs only to `END` |
| `SKIP_PREP` | unset | `1`: don't stage inputs, use what's in the data folder |
| `ASOS_SKIP_SYNC` | unset | `1`: don't refresh the IEM mirror |
| `CONTROL` | `blocks` | `blocks` (surface 3DVar in model state space, no latent) or `pca` (hybrid: latent-space 3DVar plus the blocks); page 01 |
| `BLOCKS` | `default` | `default`: the six surface blocks of `run/config/analysis.template.yaml`; `none` (with `CONTROL=pca`): the latent part alone |
| `REFC_BOUND` | `off` | REFC >= 0 dBZ inside the minimization, as a penalty with this $`\sigma`$ in dBZ. Tested on fl_big1100km with `1`: worse (page 06, section 7); keep `off` |
| `CLIP_FLOOR` | `true` | after the solve, raise REFC below 0 dBZ to 0 |
| `OBS_ERRORS` | template | observation errors, e.g. `"t2m=1.1,d2m=0.8,ps=42,u10=1.0,v10=1.0"` (K, K, Pa, m/s); template 1.5, 1.5, 50, 2, 2. The QC tests use their own fixed scale (`obs_qc.sigma`, same defaults), so this changes the weights, not which stations are rejected |
| `BLOCK_SIGMAS` | template | block sigmas, e.g. `"T2M=0.6,D2M=0.7,PRES=35,U10=0.8,V10=0.8"`; template 0.4, 1.2, 40, 1.5, 1.5, REFC 15 |
| `REFC_ERR` | `3` | REFC pseudo-obs error, dBZ (larger: less weight on radar) |
| `BIAS_CORR` | `off` | `on`: before each solve, add the smoothed mean O-B of the assimilated stations to the background over land (run_analysis.md, step 3) |
| `BIAS_VARS` | `t2m` | which variables `BIAS_CORR` corrects: `t2m` or `t2m,d2m` |
| `BIAS_MEMORY` | `0.5` | weight of the previous cycle's bias estimate (0: this cycle only) |
| `SIGMA_B` | `5.0` | hybrid latent scale |
| `NMODES` | `65` | hybrid: channel EOFs kept, of 256 |
| `CORR_LENGTH` | `1.0` | hybrid: latent correlation length, latent cells (24 km) |
| `LATENT_SEA_WEIGHT`, `LATENT_TAPER` | `1.0` (off), `10` | hybrid: damp the latent increment over open water; coast taper in model cells |
| `EOF_FILE`, `EOF_SAVE` | `null` | hybrid: load / save a fixed EOF basis (path under `/data`) |
| `DOCKER_ARGS` | unset | extra `docker run` options, e.g. the source mounts |
| `DATA_DIR`, `MODELS_DIR`, `IMAGE` | | data folder, weights folder, image tag |

All of them, with the less common ones: [../../docker/README.md](../../docker/README.md).

The hold-out rule (`k/n`) is deterministic per station, so the same stations are withheld in every
cycle and every experiment with the same `HOLDOUT`. That's what makes held-out scores comparable between
experiments.

## 7. Running `run_cycles` directly

`run/ls3dvar.sh` passes anything it doesn't know to the shell, so any module can run in the container:

```bash
E=/data/runs/fl_panhandle/config/experiment_fl_panhandle_20261124_pca.yaml
DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_cycles check   $E   # inputs per hour, GPU free?
DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_cycles run     $E --force
DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_cycles results $E   # summary tables
DATA_DIR=./ls3dvar-fl ./run.sh shell                                          # a bash shell inside
```

`status`, `tail` and `stop` exist too, but `run.sh` starts a new container for each call, so they only
work from a shell inside the container that is running the experiment (`docker exec -it <container>
bash`). `run --detach` is likewise only useful inside a long-lived container.

**One analysis by hand**, e.g. to try a setting on one cycle without a new experiment:

```bash
C=/data/experiments/fl_panhandle/fl_panhandle_20261124_blocks/20261124T13Z
DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_analysis --config $C/config.yaml \
    --control pca --sigma-b 5 --analysis-out /tmp/an_test.npz
```

Command-line flags override the yaml; `run_analysis --help` lists them. The solver output goes to
`$C/ls3dvar/<tag>/` with the tag of the new settings, next to the original.

## 8. When something fails

| Symptom | Cause and fix |
|---|---|
| `failed to connect to the docker API` | Docker daemon not running: `sudo service docker start` (WSL) |
| `missing reference .../<cycle>` | that hour wasn't staged: run without `SKIP_PREP`, or `run.sh stage` for it |
| `no staged npz for ... (run 'stage' first)` | `mrms`, `asos` or `obsdb` ran before `stage` |
| `refuses to continue` / setting differences listed at start | resume check: use a new `EXP_NAME`, or delete the experiment folder |
| `bmatrix: blocks only` in `check`, or `control_vector pca is not available` | the current source isn't mounted: set `DOCKER_ARGS` (02_quickstart.md step 3) |
| ASOS `FAIL ... SSLError` / `Connection reset` for a few stations | IEM rate limiting; harmless unless most stations fail |
| A step times out | `runtime.step_timeout` / `analysis_timeout` in the experiment template; the step is retried 3 times |
| `FAILED (try k/3)` | the console line after it, `error: ...`, names the error; each failed try's log is kept as `<step>.tryk.log` (e.g. `analysis.try1.log`) |
| `ResourceExhaustedError` / `out of GPU memory differentiating the decoder` | the domain is too large for the GPU with `CONTROL=pca` (or `latent`): the decoder gradient on 387 x 367 does not fit in 16 GB. The decoder already uses gradient checkpointing (on by default for `pca`). Use `CONTROL=blocks`, a smaller domain, or a larger GPU. The step exits with code 3 and is not retried |
| `FAIL: ...: no GPU visible to TensorFlow` (exit 4, not retried); or a cycle suddenly 10 to 15 times slower | the container lost the GPU; on WSL after sleep or a restart `nvidia-smi` inside the container says `GPU access blocked by the operating system` | stop the run, `wsl --shutdown` in Windows PowerShell, restart Docker Desktop, check `docker run --rm --gpus all hrrrcast-ls3dvar:latest nvidia-smi -L`, rerun (finished steps are skipped). `LS3DVAR_ALLOW_CPU=1` runs on the CPU on purpose |
| `this experiment is already running (pid N)` with no container running | a `driver.pid` left by an interrupted run (older code) | delete `<exp>/driver.pid`; driver.pid now holds the pid and the container's hostname, and only a live `run_cycles` in the same container counts |
| Analysis iterations much slower than about 1 s each | GPU busy or throttling: check `nvidia-smi` during the run |
