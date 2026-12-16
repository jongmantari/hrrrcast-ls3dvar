# workflow/: the machinery under run_cycles

`core.py` holds the pieces every driver needs (times, config expansion, the step runner).
`stages.py` holds the optional prep, post and push stages of `run_cycles`. The container stages inputs in
`docker/entrypoint.sh` instead, so it runs with prep, post and push off.

## core.py

### Constants

| Name | What it is |
|---|---|
| `REPO_ROOT` | From `ls3dvar.paths` (`HRRRCAST_REPO`, or the folder above that has `src/resnet.py`) |
| `MODULES` | Which module runs each step, per `experiment.code`: `ls3dvar` (`ls3dvar.cli.make_forecast_background`, `large_scale_blend`, `run_analysis`, `verify_state`) or `mantari` (the original modules, for parity runs) |

### Times

| Name | What it does |
|---|---|
| `parse_time(s)` | `2026-08-11T00`, `...T00Z`, `2026-08-11 00:00`, `20260811T00Z` to a UTC datetime |
| `cycstr(t)` | `20260811T00Z` (cycle folder names) |
| `ymd_hh(t)` | `20260811_00` (npz file tags) |
| `hours(start, end, every=1)` | Generator of hourly datetimes from start to end inclusive |

### Configuration

| Name | What it does |
|---|---|
| `_sub(value, names, strict)` | Replaces `${name}` in one string from `names` or the environment; with `strict`, an unknown name is an error |
| `expand(value, names, strict=True)` | `_sub` recursively through dicts and lists |
| `resolve_paths(paths)` | Expands the `paths:` section against itself (entries may refer to each other in any order) |
| `deep_merge(base, over)` | Dicts merged recursively; any other value in `over` replaces |
| `load_yaml(path)`, `save_yaml(obj, path)` | YAML read (empty file = `{}`) and write (key order kept) |

### Code version

| Name | What it does |
|---|---|
| `git_commit(repo)` | Short commit, or `nogit` (always `nogit` in the container: the image has no `.git`) |
| `git_dirty(repo)` | Uncommitted changes to tracked files? (shown by `check`) |
| `code_version(code, repo, deterministic)` | `"<code> <commit> deterministic=<0|1>"`, written to `code_version.txt` and compared on resume |

### Steps: the step runner

`Steps(repo, python=None, deterministic=True, timeout=900, retries=3, retry_wait=20, kill_after=30, env=None, progress_file=None, echo=print)`

Runs one Python module per process, `python -m MODULE args`, or through `tools/det_runner.py` when
deterministic (with `TF_DETERMINISTIC_OPS=1`, `TF_CUDNN_DETERMINISTIC=1`). `PYTHONUNBUFFERED=1` so step
logs fill line by line. SIGTERM / SIGINT to the driver stop the running step.

| Method | What it does |
|---|---|
| `.command(module, args)` | The command line |
| `.run(name, module, args, log, append=False, retry=True, watch=None, prefix="    ", poll=1.0, timeout=None, timeout_name=..., cmd=None, cwd=None, env=None)` | Starts the process in its own session with stdout and stderr to `log`; while it runs, echoes the log lines matching `watch`; on timeout, stops the whole process group; retries `retries` times `retry_wait` seconds apart; raises `StepFailed` after the last try; returns the seconds taken. `cmd` runs an arbitrary command instead of a module (used by the stages) |
| `.progress(**kw)` | Updates `progress.json` (cycle, step, state, pid, time) for `status` and `stop` |
| `._echo_new(log, pos, partial, watch, prefix, final=False)` | Prints the new lines of `log` since byte `pos` that match `watch` |
| `._kill(p)` | SIGTERM to the process group, SIGKILL after `kill_after` seconds |
| `._stop(signum, frame)` | Signal handler: kill the current step, record "stopped", exit |
| `StepFailed` | Exception raised by `run` |

| Name | What it does |
|---|---|
| `fmt_seconds(s)` | `2m07s` |
| `pid_alive(pid)` | Whether a process exists |

**Known issue:** `Steps` looks for the deterministic runner at `<REPO_ROOT>/ls3dvar/tools/det_runner.py`.
In this repository the package is under `wxldas/`, so `experiment.deterministic: true` stops with
"deterministic runs need ...". The container template sets `deterministic: false`.

## stages.py

The optional stages run the data-folder scripts for the hours the experiment needs, skipping what exists
(the module docstring lists every script). They are configured in the experiment's `prep:`, `post:` and
`push:` sections, all off in the container.

| Part | Runs | Hours |
|---|---|---|
| prep `reference` | `stage_reference.sh START END` | start-1 to end+max lead |
| prep `obs` | `build_obsdb_cycles.py CONFIG --start --end --types --output-root` | start to end+max lead |
| prep `mrms` | `mrms_stage.py --start --end --ref-dir --out` | start to end+max lead |
| prep `background` | `python -m ls3dvar.cli.run_forecasts` (for `background.source: forecast_dir`) | the background init times |
| post `plots`, `fields`, `diagnostics`, `threat` | `plot_ls3dvar_cycling.py`, `ls3dvar_diagnostics.py`, `plot_mrms_threat.py` (from the data folder) | after the cycles |
| push | `aws s3 sync` of the data folder or the experiment to `push.dest` | after post |

| Name | What it does |
|---|---|
| `PREP_PARTS`, `POST_PARTS` | The part names above |
| `PREP_DEFAULTS`, `POST_DEFAULTS`, `PUSH_DEFAULTS` | Default settings of each part (scripts under `${data}`) |
| `NEEDS` | Python imports each part needs, checked by `check` |
| `ranges(times)` | Consecutive hours grouped into runs: `[t0, t1, t2, t5]` to `[(t0, t2), (t5, t5)]` |
| `iso_h(t)` | `2026-11-24T12` |
| `script_cmd(script, python)` | `bash script` or `python script` |
| `check_imports(python, groups, timeout=90)` | Which import groups a Python can't satisfy |
| `Stages(x, steps, echo=print)` | The stages of one experiment |
| `.hours_for(part)` | Hours a prep part covers (table above) |
| `.done(part, t)` | The hour's outputs exist (obs: every type) |
| `.missing(part)` | Hours not done |
| `.needed(part)` | Hours the cycles can't run without (others only skip verification) |
| `.any_reference()` | A staged reference npz (the grid for `mrms_stage.py`) |
| `.wants_background()` | `forecast_dir` is a background source |
| `.enabled_prep()`, `.enabled_post()` | Parts switched on |
| `.check_lines()` | Lines and problems for `check` |
| `._run(name, cmd, log, cwd=None, env=None, timeout_key="prep_timeout", retry=True)` | One script through `Steps.run` |
| `.run_prep(only=None, dry_run=False)` | Each enabled prep part over its missing hours, in `ranges` |
| `.dereference()` | Replaces the links `stage_reference.sh` makes by copies (a self-contained data folder) |
| `.prep_command(part, a, b)` | The command line of a prep part for hours a..b |
| `.cycles_done()` | Cycles with an `analysis.npz` |
| `.post_config(part)` | Writes a post part's config to `<exp>/post/` from its template, with the experiment's paths, cycles and leads, then the part's `set:` on top |
| `.run_post(only=None)` | Each enabled post part; returns the failed ones |
| `push_plan(x)` | `[(source folder, destination URL)]` for `push.what` (`all` = data folder, `experiment` = this experiment) |
| `push_check(x)` | Problems that would stop the push (no destination, no `aws`, ...) |
| `run_push(x, steps, echo=print, dry_run=False)` | `aws s3 sync` for each pair, with `push.exclude` |
