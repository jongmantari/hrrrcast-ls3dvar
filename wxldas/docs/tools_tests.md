# tools/, tests/, scripts/, configs/, paths.py

## paths.py

| Name | What it is |
|---|---|
| `REPO_ROOT` | `$HRRRCAST_REPO`, else the first parent folder containing `src/resnet.py` (the HRRRCast-live repository) |
| `SRC_DIR` | `REPO_ROOT/src`: HRRRCast's own code (`resnet.py`, `fcst.py`, `diffusion_params.py`) |
| `MODEL_PATH` | `REPO_ROOT/net-diffusion/model.keras` (the container links the mounted weights there) |
| `DEFAULT_CONFIG` | `REPO_ROOT/mantari/config/test.yaml`: default `--config` of `run_analysis` and of the two model tests. Not in this repository; the tests take the input hour on the command line instead (see below) |
| `add_hrrrcast_src()` | Puts `REPO_ROOT` and `src/` on `sys.path` so `import resnet` and `import fcst` work |

## tests/

| Test | Needs | Run | Checks |
|---|---|---|---|
| `test_bmatrix.py` | TensorFlow (CPU is fine), nothing else | `cd wxldas && PYTHONPATH=. python -m ls3dvar.tests.test_bmatrix` (or `pytest`) | EOFs, variance-preserving smoother, EOF file save/load, `ControlSpaceRuntime` anchor, hybrid split (blocks vs latent, land mask), gradient through both parts, blocks-only, latent sea weight |
| `test_decoder_recompute.py` | TensorFlow (CPU is fine) | `cd wxldas && PYTHONPATH=. python -m ls3dvar.tests.test_decoder_recompute` | gradient through the decoder with per-stage recompute equals the plain gradient |
| `test_bound.py` | TensorFlow (CPU is fine) | `cd wxldas && PYTHONPATH=. python -m ls3dvar.tests.test_bound` | the bound penalty (`ls3dvar.constraints`) keeps a field at or above its minimum |
| `test_bias_correction.py` | TensorFlow (CPU is fine) | `cd wxldas && PYTHONPATH=. python -m ls3dvar.tests.test_bias_correction` | background bias correction: full mean O-B in the first cycle, land only, blended with the previous cycle through `bias_state.json`, limited by `max_abs` |
| `test_decode_parity.py` | weights, GPU or CPU, one staged hour | `python -m ls3dvar.tests.test_decode_parity --hrrr-npz H.npz --gfs-npz G.npz [--save out.npz] [--ref-npz ref.npz --ref-map refine=key]` | `EncoderRuntime -> ProcessorRuntimeTF -> DecoderRuntime` against one forward pass of the Keras model at every stage (latent, processor output, d0, d1, d2, refine), to `--atol/--rtol` 1e-4 |
| `test_encode_decode_roundtrip.py` | weights, one staged hour | `python -m ls3dvar.tests.test_encode_decode_roundtrip --hrrr-npz H.npz --gfs-npz G.npz [--anchor] [--tl-check] [--t T]` | HRRRCast as a denoiser reproduces its input: rmse per channel below `--tol-rmse` (0.05 sigma); `--anchor` checks the anchored decode is exact; `--tl-check` checks the latent tangent linear |

The two model tests need one HRRR hour and its GFS forcing. They take them, in this order, from
`--hrrr-npz` / `--gfs-npz`; from the `hrrr_npz` / `gfs_npz` keys of `--config YAML` or `$MANTARI_CONFIG`;
from `paths.DEFAULT_CONFIG`. Without any of these they stop with a message saying so. Any cycle's
analysis config of a run has both keys, so in the container this is enough:

```bash
python -m ls3dvar.tests.test_decode_parity --config /data/experiments/<domain>/<exp>/<cycle>/config.yaml
```

### Functions

| Module | Name | What it does |
|---|---|---|
| `test_bmatrix` | `_latent(seed)` | Synthetic latent `(1, 12, 10, 16)` with 4 dominant cross-channel modes |
| | `FakeRuntime` | Linear stand-in for the decoder: $`\mathbf x(\mathbf z) = \mathbf x_b + \mathrm{upsample}\big((\mathbf z - \mathbf z_b) P\big)`$ |
| | `_blocks()` | Two test blocks, one land-masked |
| | `test_channel_eofs`, `test_smoother_preserves_variance`, `test_latent_bmatrix_and_eof_file`, `test_control_space_runtime`, `test_hybrid_split_and_gradient`, `test_blocks_only_unchanged`, `test_latent_sea_weight` | The checks in the table above |
| `test_decode_parity` | `load_config(path=None)` | Reads `path`, else `$MANTARI_CONFIG`, else `DEFAULT_CONFIG`; `{}` if the file is missing |
| | `input_files(args)` | `(hrrr_npz, gfs_npz)` from the flags, else from the config; stops with a message when neither has them |
| | `build_operational_input(hrrr_npz, gfs_npz)` | The 329-channel input as the operational forecast builds it |
| | `to_np(t)`, `compare(name, got, ref, atol, rtol)`, `banner(title)` | Helpers; `compare` prints PASS/FAIL with the max difference |
| | `main()` | Probe model on the Keras graph, the three runtimes, compare each stage |
| `test_encode_decode_roundtrip` | `alpha_bar_schedule(T=200, s=0.008)` | Cosine noise schedule of the diffusion model |
| | `time_features(init_dt, lead_hours)` | Date features as `fcst.py` |
| | `build_roundtrip_input(hrrr_npz, gfs_npz, t, seed, clean, lead_hours)` | Input with the state in both state slots (clean, or noised to step `t`) and step `t` (denoiser mode) |
| | `as_list(x)`, `find_shortcut_tensor(model, name)` | Helpers (the shortcut layer of the graph) |
| | `channel_names(npz)` | Channel order as `fcst.py` |
| | `write_roundtrip_npz(src_path, out_path, recon, n_state)` | Writes the reproduced state as an npz |
| | `stats(ref, got)`, `rms(a)` | Error statistics |
| | `per_channel_report(ref, got, names, tol_rmse, show)` | Pass/fail on per-channel rmse (in sigma units) |
| | `latent_tl_check(decode, z_b, refine_b, unpad, eps_list, seed)` | Tangent-linear test of `x(z)`: finite differences against the TF gradient for several step sizes |
| | `main()` | Both paths (bypass: encoder to decoder; full: encoder, processor, decoder) against the input |

## tools/

Development tools from the extraction of the package out of the older `mantari/` code. None is needed to
run experiments.

| Tool | What it does |
|---|---|
| `det_runner.py` | `python det_runner.py MODULE args` = `python -m MODULE args`, with TensorFlow's nearest-neighbour resize swapped for an exact `tf.repeat` (bit-identical forward result, deterministic gradient), checked once per shape. Used by `Steps` when `deterministic: true`. `_resize(...)`: the replacement |
| `bench_analysis.py` | Where the analysis time goes: runs a few solver evaluations of one cycle's analysis in four variants (deterministic or not, with or without pseudo-obs) on a copy of the config, and reports setup time and seconds per evaluation. `run_variant(...)`, `main()` |
| `gate.py` | Safety gate for refactoring: `snapshot` records a baseline (analysis driver with fixed arguments, the two parity tests: npz fingerprints, CSVs, PASS/FAIL lines); `compare` reruns and compares exactly or within tolerances; `diffdirs` compares two experiment folders file by file. Functions: `sh` (run a command to a log), `git_info`, `sha` (array hash), `fingerprint_npz`, `parse_log`, `read_csv`, `run_all`, `problems` (is a run usable as baseline), `check_driver_args`, `Report` (`bad`, `note`), `_maxdiff`, `close`, `compare_dirs`, `compare_trees`, `compare_logs`, `main` |
| `inventory.py` | Read-only inventory of the old `mantari` package: modules reachable from entry points (static imports), unreachable ones, duplicate names, smells (hard-coded `/home` paths, `sys.path.insert`, debug dumps). `module_name`, `collect`, `imports_of`, `main` |

## scripts/

The bash cyclers the package started with; `cli/run_cycles.py` replaced them (same steps, same file
layout, same `code_version.txt` format, so `run_cycles import-old` can repeat their experiments).

| Script | What it does |
|---|---|
| `cycle_ls3dvar.sh START END [config.yaml]` | Hourly cycling: background, optional blend, analysis, forecasts, verification; settings from the config's `cycling:` section and environment variables (`PKG`, `DETERMINISTIC`, `RESUME`, `HOLDOUT_STATIONS`, `VERIFY_QC`, ...). Contains paths and a conda activation of the original machine |
| `run_experiment.sh {check|run|status|tail|stop|resume|results|plot|diff}` | Per-experiment wrapper around `cycle_ls3dvar.sh` with a SETTINGS block |

## configs/

`experiment_example.yaml`: every key `run_cycles` accepts, with its default and a comment. Unknown keys
are an error, so this file is the reference for the experiment yaml. The paths in it are those of the
original machine; `run/ls3dvar.sh` renders its own experiment yaml from `run/config/experiment.template.yaml`.
