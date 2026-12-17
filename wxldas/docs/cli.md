# cli/: the command-line modules

Every module here runs as `python -m ls3dvar.cli.<name>`. `run_cycles` drives an experiment and starts
the others as separate processes; `run_analysis` has its own page, [run_analysis.md](run_analysis.md).

| Module | One line |
|---|---|
| [run_cycles](#run_cycles) | An experiment from one YAML file: every cycle's background, analysis, forecasts, verification; resume; status |
| [make_forecast_background](#make_forecast_background) | HRRRCast forecast of 1 to 6 h from an npz state, written as npz states |
| run_analysis | One LS-3DVar analysis ([run_analysis.md](run_analysis.md)) |
| [verify_state](#verify_state) | Score npz states against stations and against a reference state; append rows to a CSV |
| [run_forecasts](#run_forecasts) | Forecasts for every init time of a range (precomputed backgrounds) |
| [large_scale_blend](#large_scale_blend) | Nudge the background's upper-air large scales toward GFS |
| [pool_station_reports](#pool_station_reports) | Pool per-station O-B / O-A over K-fold or multi-seed analyses |

## run_cycles

```
python -m ls3dvar.cli.run_cycles {check|run|status|tail|stop|results|prep|post|pipeline|push} EXPERIMENT.yaml
python -m ls3dvar.cli.run_cycles init --from CONFIG --name NAME          # experiment yaml from an old config
python -m ls3dvar.cli.run_cycles import-old OLD_EXPERIMENT_DIR           # repeat an experiment of the bash scripts
```

| Command | Function | What it does |
|---|---|---|
| `check` | `cmd_check` | Prints the resolved settings, inputs per hour (`ref:2 obs:1/1`), the code version, whether another LS-3DVar step is running (`GPU: free`), the resume compatibility, and for `pipeline` the prep/post parts. Returns non-zero on problems (`!!` lines) |
| `run` | `cmd_run` -> `Cycler.run` | `check`, then the cycles in the foreground, with the console copied to `<exp>/run.log` (`--detach`: in the background, log `<exp>/run.log`, pid `<exp>/driver.pid`). Refuses when `check` fails unless `--force` |
| `status` | `cmd_status` | Running or not, current cycle and step (`progress.json`), newest files |
| `tail` | | Follows `run.log` |
| `stop` | `cmd_stop` | Stops this experiment's driver and its step processes |
| `results` | `collect_obs_diag`, `summary` | `obs_diag_all.csv` and `obs_diag_summary.csv`, then the summary tables (also for any experiment folder) |
| `prep`, `post`, `pipeline`, `push` | `cmd_run` with a mode | Optional stages, see [workflow.md](workflow.md#stagespy). The container doesn't use them |
| `init`, `import-old` | `cmd_init`, `cmd_import_old` | Migration from the bash cyclers' configs and experiments |

### Settings: Experiment

| Name | What it does |
|---|---|
| `DEFAULTS` | Every experiment key with its default (documented in `configs/experiment_example.yaml`) |
| `BG_SOURCES` | `reference_forecast`, `cycled`, `forecast_dir` |
| `RESUMABLE` | Settings that may change when resuming: `experiment.start/end/resume`, `runtime`, `prep`, `post`, `push` |
| `FREE_FORM` | Sections whose keys aren't checked (env and `set:` blocks of prep/post) |
| `unknown_keys(user, ref, path=())` | Keys of the user's yaml that `DEFAULTS` doesn't have (a typo stops the run) |
| `Experiment(path)` | Loads the yaml, rejects unknown keys, merges with `DEFAULTS`, expands `${name}` from `paths:` and the environment, checks required keys and choices. Attributes: `name, start, end, exp` (folder), `code`, `mod` (step modules), `ref`, `obs`, `bg`, `obs_types`, `holdout`, `an`, `fc`, `vf`, `rt`, `leads`, `fc_from`, `need_an_f01` |
| `.analysis_base()` | The analysis yaml every cycle starts from: `analysis.base_config` plus `analysis.overrides` |
| `.comparable()` | All settings except `RESUMABLE`, plus the full analysis config: what resume compares |

### The cycles: Cycler

| Name | What it does |
|---|---|
| `Cycler(x, force=False)` | Builds the `workflow.core.Steps` runner from `runtime` (timeouts, retries, deterministic launch), and the log filters for the analysis and forecast output |
| `.have(p)` | `resume` on and `p` non-empty: the step is done |
| `.background(t, d, first)` | `background.npz`: 1-h forecast from the reference at `t-1` (first cycle, or when the previous F01 is missing), a copy of the previous `fcst_an_f01.npz` (cycled), or a file from `forecast_dir` |
| `.blend(t, d, bg)` | With `background.blend.enabled`: keeps `background_raw.npz` and runs `large_scale_blend` |
| `.cycle_config(t, d, bg, base)` | Writes `<cycle>/config.yaml`: the base analysis config with the hold-out, `hrrr_npz` = the background, `gfs_npz`, the obsdb folders of this cycle as providers, `outputs.directory` |
| `.analysis(t, d, cfg_path)` | Runs `run_analysis --config ... [--truth-npz] --analysis-out analysis.npz` with `runtime.analysis_timeout`, echoing the main log lines |
| `.forecasts(t, d, states)` | Runs `make_forecast_background` from `an` and from `bg` for the leads (F01 from `an` always, because the next cycle needs it) |
| `.verify(t, d, states0, cfg_path)` | Runs `verify_state` at lead 0 and every forecast lead, against the obsdb of the valid time and the reference there, with the analysis's wind rotation and `--qc`; again with `--subset heldout` when there is a hold-out. Appends to the two CSVs (no retry, so rows are never written twice) |
| `.run()` | Records the settings (`experiment.yaml`, `base_config.yaml`, `experiment_resolved.json`, `code_version.txt`), then for each hour (`cycle k/N`): reference present?, background, blend, config, analysis, forecasts, verification, `.verified`; then `collect_obs_diag` and `summary` |

### Helpers

| Name | What it does |
|---|---|
| `WATCH`, `WATCH_FORECAST` | Patterns of the log lines echoed from the analysis and forecast steps (`--watch` levels) |
| `STEPS_PATTERN` | Command lines that count as "an LS-3DVar step is running" |
| `SUMMARY_VARS` | T2M, D2M, PS, U10, V10, TMP850 |
| `log_print(msg)` | Print with flush |
| `steps_running()` | Other LS-3DVar processes on this machine (`pgrep -af STEPS_PATTERN`), for `check` |
| `flat_diff(a, b, path)` | Differences between two nested dicts as `key.sub: old -> new` |
| `compatibility(x)` | Reasons the existing experiment folder can't be resumed: code version or settings changed |
| `nonempty(p)` | Exists and size > 0 |
| `section(text, start_pat)` | Text from the first line matching a pattern (for echoing a verification table) |
| `collect_obs_diag(exp)` | Combines every `<cycle>/obs_diag_<cycle>.csv` into `obs_diag_all.csv` (with `cycle` and a `status` column from `QC_STATUS`) and writes `obs_diag_summary.csv` (n, mean and rms of O-B and O-A per cycle, variable and status); prints the summary over all cycles |
| `QC_STATUS` | `EffectiveQC` code to status name (0 assimilated, 1 held_out, 2 to 5 rejected_blacklist, _network, _buddy, _innovation) |
| `summary(x)` | Mean over cycles of the per-cycle rms, per variable and lead, for `bg` and `an`, against stations and against the reference; the same for held-out stations |
| `dict_enabled(x)` | The experiment with `push.enabled` on (for an explicit `push`) |
| `old_settings(script)`, `old_log_header(log)` | Read the settings of an old `run_experiment.sh` and its log header (for `import-old`) |
| `main(argv=None)` | Argument parsing and dispatch |

## make_forecast_background

```
python -m ls3dvar.cli.make_forecast_background --hrrr-npz STATE.npz --gfs-npz GFS.npz \
    --lead 1 2 3 --out fcst_f{lead:02d}.npz [--member 0 --noise-rho 0.9 --sampler dpmpp-2m --ref-nc OPERATIONAL.nc]
```

Reproduces HRRRCast's operational forecast (`src/fcst.py`, one member) for leads 1 to 6 h, each
predicted directly from the initial state, and writes each lead as an npz in the same format as the input
(so a forecast can be a background or a verification state). `--hrrr-npz` can be any state: the HRRR
analysis, a background or an LS-3DVar analysis.

| Name | What it does |
|---|---|
| `banner(t)` | Titled separator |
| `predicted_channels(hrrr)` | 138 |
| `initial_input(hrrr, gfs, n_pred)` | The 329-channel input with the placeholders `fcst.py` uses (ones) for the noise, date, step and lead slots |
| `member_input(X, gfs_input, n_pred, n_gfs, init_dt, hour)` | The input for one lead: GFS forcing of that hour, the valid time's date encoding, lead encoding `hour / 6` (as `fcst.py`'s rollout for hour <= 6) |
| `diffusion_predict(model, X, Xn, n_pred, n_gfs, sampler)` | The diffusion sampler: `NUM_INFERENCE_STEPS` model calls from noise `Xn` to the forecast, with DPM-Solver++(2M) (default) or DDIM |
| `nc_field(path, var)` | A field from an operational NetCDF output (for `--ref-nc`, a check against the operational forecast) |
| `main()` | Loads the model, makes the member noise as `fcst.py` (anchor `N(0,1)` with seed `[member, 0]`, advanced hourly with `make_noise(rho)`), predicts each lead, writes `model_input[..., :138]` = forecast, `init_datetime` = valid time, and `bg_source_init`, `bg_lead_hours`, `bg_member`, `bg_sampler` |

Output clipping to physical bounds (done by `fcst.py`) is not reproduced; it matters only for bounded
fields such as APCP.

## verify_state

```
python -m ls3dvar.cli.verify_state --state an=fcst_an_f01.npz bg=fcst_bg_f01.npz --obs-root OBSDB \
    [--obs-types asos ...] [--truth-npz REF.npz] [--config C.yaml] [--qc] [--wind-rotation grid|earth] \
    [--holdout-stations k/K --subset heldout|assimilated] [--csv out.csv --meta cycle=... lead=...]
```

`main()` in order: read the obsdb files of the states' valid time (all types), apply the 30-minute window;
build the same operators as the analysis (height-corrected pressure, rotated winds, lapse correction if the
config enables it; U10/V10/TMP_850 statistics from the config); with `--qc`, decide QC **once** from the
reference state (`bg` if present) with the analysis's thresholds and `obs_qc`, so every state is scored on
the same observations; with `--subset`, keep the held-out (or assimilated) stations, after QC so QC used
every station as a buddy; then for each state and variable print and write `n`, `bias = mean(H(x) - y)`,
`rms`, and with a reference `truth_all`, `truth_land`, `truth_sea` (rms difference over the grid, physical
units). Rows are appended to `--csv` with the `--meta` columns.

| Name | What it does |
|---|---|
| `VARS`, `SHORTS` | IODA names to short names; the variables scored |
| `rms(a)` | Root mean square (NaN for empty) |
| `valid_time(npz)` | `init_datetime` of a state |
| `main()` | As above; the local `regroup(short, lst2, y2)` rebuilds indices and the height operator for a subset |

## run_forecasts

```
python -m ls3dvar.cli.run_forecasts --start 2026-11-24T11 --end 2026-11-24T14 --length 3 \
    --reference-dir REF --out FORECASTS [--init-from reference|EXPERIMENT_DIR]
```

`main()` runs `make_forecast_background` for every init time of the range (`--every` hours apart), from
the reference HRRR analyses (default) or from an experiment's analyses, writing `<out>/<cycle>/fcst_fNN.npz`,
`forecast.log` and `forecast_manifest.yaml`, with the same step runner as `run_cycles` (`--timeout`,
`--retries`, `--deterministic`; skips existing outputs unless `--redo`; `--dry-run` lists what would run).
This is the layout `run_cycles` reads with `background.source: forecast_dir`, for comparing backgrounds
made in advance. `--length` is at most 6.

## large_scale_blend

```
python -m ls3dvar.cli.large_scale_blend --hrrr background.npz --gfs gfs.npz --out blended.npz \
    [--vars ... --pmax 850 --cutoff-km 1000 --weight 1.0 --gfs-index auto --truth hrrr_ana.npz --check-only --force]
```

Nudges the upper-air large scales of a cycled background toward GFS, to limit drift when only surface
observations are assimilated: at the GFS levels (250, 500, 850, 1000 hPa) it low-pass filters
(Gaussian, `--cutoff-km`) the difference GFS minus background in physical units, interpolates it in
log-pressure to every HRRR level at or above `--pmax`, and adds it, scaled, to the normalized state.
Surface and boundary layer are untouched. It aborts if a level's mean difference exceeds 0.5 climatological
std or its rms exceeds 1 std (a normalization or time mix-up), unless `--force`. Off in the container.

| Name | What it does |
|---|---|
| `_strip(n)` | Removes `GFS-`/`gfs_` prefixes from a channel name |
| `names_of(npz)` | Channel names of an hrrr or gfs npz |
| `levels_of(names, var)` | Pressure levels a variable has |
| `rms(a)` | Root mean square ignoring NaN |
| `logp_weights(p, plist)` | Indices and weights for linear interpolation in log p, clamped at the ends |
| `main()` | As above; local `h_phys`, `g_phys` (fields in physical units) and `score` (pick the GFS time closest to the background) |

## pool_station_reports

```
python -m ls3dvar.cli.pool_station_reports <dir>/station_report_fold*of5.csv [--top 15]
```

For K-fold (or multi-seed) analyses of the same cycle: pools the `station_report_*.csv` files and scores
every station on the run where it was held out. Prints pooled held-out O-B to O-A rms per variable and per
network, the stations the analysis hurts most, and the QC rejections; writes `pooled_heldout.csv`.

| Name | What it does |
|---|---|
| `rms(a)` | Root mean square ignoring NaN |
| `main()` | As above; local `table` formats one group |
