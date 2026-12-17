# ls3dvar package documentation

`wxldas/ls3dvar` is the LS-3DVar data assimilation package: about 10,000 lines of Python in 48
modules. These pages describe every module, class and function, and how the calls chain together.
How to run the system (container, inputs, cycling) is in [../../docs/ls3dvar/](../../docs/ls3dvar/README.md). How the repository level (`aws/`, `cases/`, `docker/`, `domains/`, `scripts/`) hands over to this
package is in [01_connections.md](../../docs/ls3dvar/01_connections.md).

| Page | Content |
|---|---|
| [run_analysis.md](run_analysis.md) | One analysis, step by step: the flow of `ls3dvar.cli.run_analysis.main`, with the equations and the function called at each step |
| [hrrrcast.md](hrrrcast.md) | `hrrrcast/`: model input, encoder, decoder, the latent state, channels and normalization |
| [obs.md](obs.md) | `obs/`: reading IODA, time window, station-to-grid, observation operators, QC, hold-out, diagnostics files |
| [analysis.md](analysis.md) | `analysis/`: the latent-to-state map, B matrices and control vectors, the L-BFGS solver, convergence plots |
| [cli.md](cli.md) | `cli/`: the command-line modules: `run_cycles`, `make_forecast_background`, `verify_state`, `run_forecasts`, `large_scale_blend`, `pool_station_reports` |
| [workflow.md](workflow.md) | `workflow/`: step runner (timeouts, retries, resume) and the optional prep / post / push stages |
| [tools_tests.md](tools_tests.md) | `tools/`, `tests/`, `scripts/`, `configs/`, `paths.py` |
| [call_graph.md](call_graph.md) | Generated: imports (package overview, one diagram per package, full table) and the call tree of every entry point |
| [api_reference.md](api_reference.md) | Generated: every module, class and function with its signature, line, docstring, calls and callers |

`api_reference.md` and `call_graph.md` are made by [gen_api.py](gen_api.py) from the source (static
analysis, no TensorFlow needed). Regenerate them after a code change:

```bash
python wxldas/docs/gen_api.py
```

## Package layout

```
ls3dvar/
  paths.py            repository locations (REPO_ROOT, src/, model path)
  hrrrcast/           the HRRRCast network, taken apart: input builder, encoder, decoder, tail, channels
  obs/                observations: IODA reader, time window, operators H(x), QC, hold-out, diagnostics
  analysis/           x(z) map, B matrices / control vectors, L-BFGS solver, plots
  cli/                command-line entry points (python -m ls3dvar.cli.<name>)
  workflow/           helpers of run_cycles: step runner, config expansion, prep/post stages
  tools/              development tools: benchmark, determinism runner, parity gate, inventory
  tests/              unit and parity tests
  scripts/            bash cyclers of the first version (superseded by cli/run_cycles.py)
  configs/            experiment_example.yaml: every run_cycles key with comments
```

Dependencies between the layers (an arrow means "imports"):

```
cli/run_cycles  ->  workflow/            (runs every other cli module as a subprocess)
cli/run_analysis -> analysis/  ->  hrrrcast/
                 -> obs/        ->  (numpy, xarray, TensorFlow)
                 -> hrrrcast/
cli/verify_state -> obs/, hrrrcast/channels
cli/make_forecast_background -> hrrrcast/time_features, obs/operators, and HRRRCast's src/ (resnet, fcst, diffusion_params)
```

The imports, from the package overview down to every module, are in [call_graph.md](call_graph.md#module-imports).

## Entry points

| Command | Module | Called by | Page |
|---|---|---|---|
| `python -m ls3dvar.cli.run_cycles run EXP.yaml` | `cli/run_cycles.py` | `run/ls3dvar.sh cycle` (in the container or your own environment) | [cli.md](cli.md#run_cycles) |
| `python -m ls3dvar.cli.make_forecast_background` | `cli/make_forecast_background.py` | `run_cycles` (background, forecasts) | [cli.md](cli.md#make_forecast_background) |
| `python -m ls3dvar.cli.run_analysis --config C.yaml` | `cli/run_analysis.py` | `run_cycles` (analysis) | [run_analysis.md](run_analysis.md) |
| `python -m ls3dvar.cli.verify_state` | `cli/verify_state.py` | `run_cycles` (verification) | [cli.md](cli.md#verify_state) |
| `python -m ls3dvar.cli.large_scale_blend` | `cli/large_scale_blend.py` | `run_cycles` when `background.blend.enabled` | [cli.md](cli.md#large_scale_blend) |
| `python -m ls3dvar.cli.run_forecasts` | `cli/run_forecasts.py` | `run_cycles` prep `background`, or by hand | [cli.md](cli.md#run_forecasts) |
| `python -m ls3dvar.cli.pool_station_reports` | `cli/pool_station_reports.py` | by hand | [cli.md](cli.md#pool_station_reports) |
| `python -m ls3dvar.tools.*`, `python -m ls3dvar.tests.*` | `tools/`, `tests/` | by hand | [tools_tests.md](tools_tests.md) |

## One cycle in one picture

```
run_cycles.Cycler.run                                   (cli/run_cycles.py, one process for the experiment)
  for each hour H:
    background   subprocess: make_forecast_background   hrrr npz (H-1) --HRRRCast 1 h--> background.npz
    analysis     subprocess: run_analysis               background.npz + obs(H) --LS-3DVar--> analysis.npz
                   build_analysis_input -> extract_latent -> AnalysisStateRuntimeTF   x(z) = x_b + D(z) - D(z_b)
                   load_observations -> operators H(x) -> ObservationFilter, ObsQC -> hold-out split
                   LatentBMatrix / HybridControlRuntime (B)  ->  LS3DVARMultiSolver.solve (L-BFGS)
                   write analysis npz, obs_diag, refc_diag, station report
    forecasts    subprocess: make_forecast_background   analysis.npz / background.npz -> fcst_{an,bg}_f01..f03.npz
    verification subprocess: verify_state (per lead)    -> verification.csv, verification_heldout.csv
```

## Conventions used in the code

| | |
|---|---|
| State arrays | `(1, H, W, C)` float32, **normalized** per channel: `x_norm = (x_phys - mean) / std`, with the mean and std from `normalize-stats.nc`. C = 138 forecast channels |
| Latent arrays | `(1, h, w, 256)`, h and w about 1/8 of the padded model grid (34 x 31 for `fl_panhandle`) |
| Observation groups | dicts `{y, s, iy, ix, op, n}`: values, errors, grid row and column, operator `op(x, iy, ix) -> H(x)` in physical units, count |
| Times | cycle folder `YYYYMMDDTHHZ` (`workflow.core.cycstr`), file tag `YYYYMMDD_HH` (`ymd_hh`) |
| Origin | most modules say on line 1 which `mantari/` module they were extracted from; the behaviour was kept bit-identical (checked with `tools/gate.py`) |
