# run_analysis: one LS-3DVar analysis, step by step

`python -m ls3dvar.cli.run_analysis --config CONFIG.yaml [flags]` computes one analysis: it reads a
background npz and the observations of one hour, minimizes the cost function, and writes the analysis
and its diagnostics. `run_cycles` calls it once per cycle as

```bash
python -m ls3dvar.cli.run_analysis --config <exp>/<cycle>/config.yaml \
    --truth-npz <reference>/<cycle>/hrrr_<tag>.npz --analysis-out <exp>/<cycle>/analysis.npz
```

Almost everything happens in `main()` (`cli/run_analysis.py`, about 780 lines). This page follows it
in order. Line numbers are approximate and refer to the current source.

## 0. Settings (lines 382 to 470)

First `require_gpu` (`hrrrcast/gpu.py`) checks that TensorFlow sees a GPU and stops with exit 4 if not
(`LS3DVAR_ALLOW_CPU=1` allows the CPU); `make_forecast_background` does the same. Without it a container
that lost the GPU runs on the CPU 10 to 15 times slower with nothing in the log to say so.

1. `argparse` defines every flag (`--help` lists them). The important ones and their yaml keys under
   `ls3dvar:`:

   | Flag | yaml key | Default | Meaning |
   |---|---|---|---|
   | `--control` | `control_vector` | `latent` | `latent`, `pca` (hybrid with blocks), `blocks` (`ps` = old alias) |
   | `--block CH:SIGMA:L[:land]` (repeatable) | `blocks` (list of `{var, sigma, L, mask}`) | none | state blocks |
   | `--sigma-b` (list) | `sigma_b` | | latent scale; several values = a sweep, one analysis each |
   | `--nmodes`, `--corr-length` (list) | `nmodes`, `corr_length` | 65, 2.0 | latent B |
   | `--eof-file`, `--eof-save` | `eof_file`, `eof_save` | | fixed EOF basis |
   | `--latent-sea-weight`, `--latent-taper`, `--latent-mask-vars` | same names | 1.0, 10, T2M D2M U10 V10 | latent weight over open water |
   | `--outer`, `--maxiter` | `outer_loops`, `max_iterations` | 2, 40 | solver |
   | `--stop-rel`, `--stop-window`, `--stop-reduction` | `stop_rel_dj`, `stop_window`, `stop_reduction` | off, 5, off | early stops |
   | `--holdout-stations k/K` | `holdout_stations` | | station hold-out (overrides the two below) |
   | `--fold k/K`, `--holdout FRACTION`, `--seed` | `fold`, `holdout`, `seed` | , 0.2, 0 | location hold-out (older modes) |
   | `--pseudo-obs CH:ERROR[:FLOOR]` | `pseudo_obs.channels` | | superobs from the reference or MRMS |
   | `--pseudo-box` | `pseudo_obs.box` | 8 | superob tile size, model cells |
   | `--refc-source`, `--mrms-dir`, `--mrms-field` | `refc_source.{source, dir, field}` | truth | where REFC comes from |
   | `--insert CH`, `--insert-weight` | `insert.{channels, weight}` | | overwrite channels after the solve |
   | `--ps-sigma`, `--ps-corr-length` | `ps_sigma`, `ps_corr_length` | 0, 10 | old PRES block option |
   | `--truth-npz` | | | reference at the analysis time (scores against it, and REFC source "truth") |
   | `--near-radius` | `near_radius` | 10 | cells: "near obs" region of the truth scores |
   | `--analysis-out` | | | also copy the analysis (and diagnostics) here |
   | `--config` | | `$MANTARI_CONFIG` or `paths.DEFAULT_CONFIG` | the yaml |

2. `apply_config_defaults(ap, args, cfg)` fills every flag **not given on the command line** from
   `cfg["ls3dvar"]` (map in `CONFIG_ARGS`; `block_spec` turns a yaml block into the `CH:SIGMA:L[:land]`
   string). So the yaml sets the defaults and the command line wins. It prints `run settings: ...`.
3. `outputs.directory` (set per cycle by `run_cycles` to `<cycle>/ls3dvar`) is created.

## 1. Background and latent state (lines 471 to 512)

```python
hrrr, gfs = np.load(cfg["hrrr_npz"]), np.load(cfg["gfs_npz"])
X, x_b = build_analysis_input(hrrr, gfs, lead_hour=1, diffusion_step=0)      # hrrrcast/analysis_input.py
model = tf.keras.models.load_model(model_path, custom_objects=CUSTOM_OBJECTS)  # HRRRCast's custom layers from src/resnet.py
latent_b, state = extract_latent(model, X)                                   # hrrrcast/latent.py
runtime = AnalysisStateRuntimeTF(model, x_b, latent_b, state)                # analysis/state_map.py
```

`hrrr_npz` is the **background** (not an HRRR analysis): `run_cycles` points it at `background.npz`. Two
checks follow (`ANALYSIS-STATE RUNTIME CHECKS` in the log): `anchor_error` must be 0 and
`gradient_norm` above 0, otherwise the run stops with exit code 2. The gradient check is skipped for
`control_vector: blocks`, whose solve never differentiates the decoder; for `pca` and `latent` it runs,
and when the GPU runs out of memory doing it (large domains) the run stops with exit code 3 and says
so. To fit large grids the decoder uses gradient checkpointing (`--decoder-recompute`, yaml `ls3dvar.decoder_recompute`: `auto`, the default, is on for `pca` and `latent` and off for `blocks`): each of its four stages keeps only its input and runs again in the backward pass, as in training (`RecomputeSubModel`). Values and gradients are the same; the solve costs about one more decoder pass per iteration. The log prints `decoder gradient: recompute on, GPU memory peak N GB`. `run_cycles` does not retry exit 3 (`workflow.core.NO_RETRY_EXIT`): another try would fail the
same way.

## 2. Observations, operators, QC (lines 513 to 674)

1. `load_observations(cfg)` ([obs.md](obs.md#pipelinepy)): read, time window, per variable, grid indices.
2. Height corrections: `OROG_raw` from the npz; `observations.pressure_height_correction` turns on the
   hydrostatic pressure correction, `temperature_height_correction` the T2M/D2M lapse correction. The local
   `height_operator(...)` builds the corrected operator for an exact list of observations (the
   corrections depend on each station's `dz`, so the operator is rebuilt whenever the list changes).
3. Winds: `channels.channel_names`, `ChannelStats`, `resolve_name("U10")`; `grid_rotation(lats, lons)`.
   With `wind_rotation: auto` it computes the wind O-B rms both ways (winds as grid-relative and rotated,
   or as earth-relative) and picks the smaller; the log line is `-> wind_rotation = grid`. The
   container's config fixes it to `grid`.
4. For each of the five variables (`VARIABLES`), in order T2M, D2M, station pressure, U10, V10:
   - `obs_vectors` gives $`\mathbf y`$ and $`\sigma_o`$ (`ls3dvar.observation_errors`), $`H(\mathbf x_b)`$ and the
     innovations $`\mathbf d = H(\mathbf x_b) - \mathbf y`$, printed with `innovation_stats`;
   - `ObsDiag.add` records the full list;
   - `ObservationFilter.apply` (gross check), then `ObsQC.apply` (blacklist, network, buddy), each
     followed by `reindex` (new grid indices for the kept list) and a rebuilt height operator;
     `ObsDiag.reject_*` records the reasons;
   - the result goes into `data[key] = {y, s, iy, ix, op, n, dz, obs, rebuild}`, with $`\sigma_o`$ scaled per network.

## 3. Hold-out split and background bias correction (lines 675 to 733)

With `holdout_stations: k/K` (what `run_cycles` passes), the stations with `crc32(id) % K == k` are held
out (`obs/holdout.py`). Older modes: `--fold k/K` (fixed permutation of grid locations) or a random
fraction `--holdout` with `--seed`. `split(d, keep_held)` makes two group dicts, `train` (assimilated)
and `test` (held out), rebuilding the height-corrected operators for each subset. The log prints
`station hold-out 0/5: 29 stations never assimilated` and the counts per variable. `evaluate(x, subset)`
computes the rms of $`H(\mathbf x) - \mathbf y`$ per group; it is called for $`\mathbf x_b`$ now and $`\mathbf x_a`$ after the solve.

**Background bias correction** (`correct_background_bias`, only with `ls3dvar.bias_correction.enabled`,
`BIAS_CORR=on` in `run/ls3dvar.sh`). 3DVar assumes the background has no mean error. A cycled HRRRCast
background drifts: on fl_big1100km (24 Nov 2026) its mean T2M departure $`H(\mathbf x_b)-\mathbf y`$ was
−0.13, −0.50, −1.15 and −1.03 K in the four cycles; each analysis removed most of it and the next 1-hour
forecast brought it back. Before the minimization, for each configured group (`variables`; default `t2m` to `T2M`; `BIAS_VARS=t2m,d2m` adds `d2m` to `D2M`):

1. $`b_{now}`$ = mean of $`\mathbf y - H(\mathbf x_b)`$ over the **assimilated** observations of this
   cycle (after QC; the held-out stations stay independent);
2. $`b = m\,b_{prev} + (1-m)\,b_{now}`$, where $`b_{prev}`$ is the latest earlier cycle's value in
   `<exp>/bias_state.json` and $`m`$ is `memory` (`BIAS_MEMORY`, default 0.5); first cycle: $`b=b_{now}`$;
3. $`b`$ is limited to ±`max_abs` (3 K) and added to that channel of $`\mathbf x_b`$ over land
   (`LAND_raw > 0.5`; `mask: none` for everywhere);
4. the value is written back to `bias_state.json` under the cycle's name.

Everything after this works on the corrected $`\mathbf x_b`$: the anchored map (`runtime.x_b`), the
blocks, the scores and `obs_diag` (`hofx0`). The log shows one line per group, e.g.
`BIAS t2m: mean O-B +1.032 K (n=181), previous +0.497 -> added +0.765 to T2M (land); mean O-B now +0.267`.
The correction also reaches land far from any station, where the increments of the blocks
($`L`$ = 10 cells, about 30 km) do not. It does not change the model's drift in the forecasts that start
from the analysis.

The `BIAS` lines go to the cycle's `analysis.log` only; `run.log` shows the scores, where
`mean(H x - y): background` is then the corrected background. On fl_big1100km, T2M alone improved
held-out T2M by 2 to 6% at 0 to 3 h and made D2M 3 to 4% worse at 1 to 3 h; T2M with D2M
(`BIAS_VARS=t2m,d2m`) improved T2M by up to 4% with no variable worse (page 06, section 9).

## 4. B, truth, pseudo-observations (lines 734 to 950)

1. **Blocks**: `_BlockStd` maps a block name (any channel with statistics, aliases accepted) to
   `(channel index, std)`. Each `--block CH:SIGMA:L[:land]` becomes `(name, sigma_physical, L, masked)`;
   `:land` multiplies the block by `LAND_raw`. Consistency checks: `blocks` needs at least one block,
   `latent` accepts none.
2. Grid spacing `dx_km` from the lat/lon arrays (printed: `model grid spacing ~ 3.0 km (latent cell ~ 24 km)`).
3. **Truth** (`--truth-npz`): the reference state at the analysis time, used only for scores. The
   "near obs" mask is every cell within `near_radius` cells of an assimilated station; "far-land" and
   "far-sea" use `LAND_raw > 0.5`.
4. **Pseudo-observations** (`pseudo_settings`, `refc_source_settings`): with `refc_source: mrms`,
   `load_mrms_refc` reads `<mrms dir>/<cycle>/mrms_<tag>.npz`, field `refc_t_mean`, and puts it into a
   copy of the reference state (normalized; NaN where MRMS has no coverage). For each pseudo-obs channel,
   `make_superob_operator(channel, mean, std, box, floor)` averages over `box x box` tiles; applied to the
   source it gives y (tiles without coverage are dropped), applied to x it is the operator. The groups are
   added to `train` as `po_REFC` (`Jpo_REFC` in the log). Below the floor the operator keeps only 20% of
   the slope (`leak`), so the increment that removes an echo can leave negative dBZ around it, which
   neither HRRR nor MRMS has and which cycling makes worse (fl_big1100km: down to -95 dBZ by the fourth
   cycle). After the solve, channels with a floor are raised to it (`ls3dvar.pseudo_obs.clip_floor`,
   default true); the log prints the share of cells raised.
   The bound can also be part of the minimization: `ls3dvar.constraints: [{var: REFC, min: 0.0, sigma: 1.0}]`
   (`REFC_BOUND=1` in the runner) adds a penalty
   $`J_c = \tfrac12\sum_{cells}\big(\max(0,\ \mathrm{min} - x)/\sigma\big)^2`$ to $`J`$
   (`obs.operators.make_bound_operator`, `Jbound_REFC` in the log). It is zero where the bound holds, so
   the solver trades the fit to the observations against the violation instead of creating negative values
   and losing them to the clip afterwards. The log prints the share of cells still below the bound after
   the solve; with `clip_floor` on, those are then clipped.
   Tested on fl_big1100km (blocks, 4 cycles, `sigma: 1`): the clip alone is better and stays the default.
   With the penalty the solver reached the iteration limit in every cycle (J 3,500 to 11,000 against about
   1,000), every station fit was worse, and spurious echoes built up over the cycles: removing an echo
   needs a smooth negative increment, and the clear air around it, already at 0, is pushed below the bound,
   so the penalty blocks the removal. With additive Gaussian increments the clip (projecting the solution
   onto the bound) is the right tool; a bound inside the minimization would need a change of variable.
5. **Inserts** (`--insert`): channels to overwrite with the source after the solve (none in the
   container config).
6. **Latent sea weight**: with `pca` and `latent_sea_weight < 1`, `latent_weight_field(LAND_raw, ...)`.
7. The variables scored against truth: T2M, D2M, PRES, plus U10, V10, TMP_850, REFC, APCP when they exist.

## 5. Minimization (lines 951 to 982)

For every combination of correlation length (pca), $`\sigma_b`$ and PRES length (normally one):

```python
bmat = LatentBMatrix(latent_b, nmodes, L, eof_file=..., eof_save=...)          # pca only
cs = HybridControlRuntime(runtime, bmat or None, latent_b, sigma_b, blocks, grid, C, latent_weight=...)
#    or ControlSpaceRuntime (pca, no blocks) or runtime itself (latent)
solver = LS3DVARMultiSolver(cs)
for outer in range(outer_loops):
    ctrl_a, result, history = solver.solve(latent_background=ctrl_b, latent_first_guess=first_guess,
                                           state=state, groups=train, sigma_b=ctrl_sigma, max_iters=maxiter, ...)
    first_guess = ctrl_a
```

- `ctrl_b` is zeros for `pca` and `blocks` (`v = 0` is the background), the latent itself for `latent`.
- `ctrl_sigma` is 1 for `pca` and `blocks` (B is inside the map), `sigma_b` for `latent`.
- The output folder `<outputs.directory>/<tag>/` is named after B: `T2M-land0.4L10_..._REFC15L2`
  (blocks), `pca_L1_sb5_..._T2M-land...` (hybrid), `sb10` (latent).
- Each outer loop writes `lbfgs_history_outer_NN.csv` and the convergence PNGs. With several outer loops,
  each starts from the previous result with the same background term (the operators are not
  relinearized: TensorFlow differentiates the full nonlinear map at every evaluation).

## 6. Results and files (lines 983 to 1161)

After the solve the log splits $`J_b=\tfrac12|\mathbf v|^2`$ by control part (`jb_breakdown`): the
latent part and each surface block, with their shares, e.g.
`Jb by control part: latent 61.2 (21%) | T2M 120.4 (41%) | D2M 22.1 (8%) | ... | REFC 57.1 (19%)`. In the
hybrid every observation term acts on both parts, and the solver puts the fit where it costs least in
$`J_b`$; this line shows where that was. A small latent share means the blocks did the fitting and the
hybrid behaves like blocks.

The line after it is the chi-square diagnostic of the minimum (`chi_square`; Talagrand 1999, Desroziers
and Ivanov 2001), e.g. `CHI2: 2J/p 0.62 (p=14,302) | 2Jb/p 0.03 | t2m 2Jo/p 0.31 (bg 0.83, p=198) | ...`.
With B and R both right, $`E[2J(\mathbf x_a)] = p`$, the number of observations, so $`2J/p\approx 1`$;
above 1 the assumed errors are too small, below 1 too large. Per group, $`2J_o/p`$ at the analysis is below
1 (expected $`1-\mathrm{tr}(H_kK)/p_k`$), and at the background (`bg`) it is the normalized innovation
variance $`(\sigma_b^2+\sigma_o^2)/\sigma_o^2`$, above 1. A `bg` value below 1 means $`\sigma_o`$ is too
large for that group. The REFC pseudo-obs are most of $`p`$, so read the station groups one by one.
`tools.desroziers` gives the same per variable from `obs_diag_all.csv` (`chi2_b`, `chi2_a`).

1. `latent_a = cs.to_latent(ctrl_a)`; `x_a = cs.forecast_only(ctrl_a, state)` (latent part plus
   blocks); inserts applied.
2. Scores printed (the block after `<tag>: O-B -> O-A rms` in the log): per group, O-B and O-A rms for the
   assimilated and held-out stations; pseudo-obs O-B and O-A; latent and state increment rms; PRES
   increment in Pa; `mean(H x - y)` for background and analysis; and with truth, rms against it on all,
   near-obs, far-land and far-sea cells.
3. Files in `<outputs.directory>/<tag>/`:

   | File | Content |
   |---|---|
   | `analysis_t2m_d2m_ps.npz` | the background npz with `model_input[..., :138]` replaced by x_a, plus `latent_analysis`, `latent_background`. Copied to `--analysis-out` |
   | `increment_t2m_d2m_ps.npz` | increment $`\mathbf x_a - \mathbf x_b`$, `x_b`, `x_a`, `latent_b`, `latent_a` |
   | `obs_diag_<cycle>.nc`, `.csv` | every report, see [obs.md](obs.md#diagpy); copied next to `--analysis-out` |
   | `refc_diag_<cycle>.nc` | pseudo-obs tiles; copied next to `--analysis-out` |
   | `station_report_<stn0of5 / foldkofK / seedN>.csv` | per station O-B, O-A, held-out flag, QC rejections (input of `pool_station_reports`) |
   | `lbfgs_history_outer_NN.csv`, `*_outer_NN.png` | solver history and plots |

4. `<outputs.directory>/sigma_b_sweep.csv`: one row per B tried, with the improvements per variable,
   printed at the end as `SIGMA_B SWEEP (choose by HELD-OUT improvement)`. Exit code 0.

## Helper functions of the module

| Name | What it does |
|---|---|
| `OUTER_LOOPS`, `INNER_MAXITER` | Command-line defaults 2 and 40 (the container's yaml sets 1 and 40) |
| `CUSTOM_OBJECTS` | HRRRCast's custom Keras layers (from `src/resnet.py`), needed to load `model.keras` |
| `VARIABLES` | IODA name to (operator, key); U10 and V10 operators are built at run time |
| `DEFAULT_OBS_ERROR` | 2 m/s for the winds when `observation_errors` lacks them |
| `banner(title)` | Prints a titled separator |
| `rms(x)` | Root mean square |
| `obs_vectors(obs_list, sigma)` | `y` and `s` tensors (sigma scalar or per observation) |
| `CONFIG_ARGS`, `LIST_ARGS` | yaml key to flag map; which flags are lists |
| `block_spec(b)` | yaml block dict to `CH:SIGMA:L[:land]` |
| `apply_config_defaults(ap, args, cfg)` | Fill flags not given on the command line from the yaml |
| `pseudo_settings(args, cfg)` | `(pseudo-obs specs, box, insert channels, insert weight)` from flags or yaml |
| `refc_source_settings(args, cfg)` | `(source, mrms dir, field)` |
| `correct_background_bias(x_b, train, bc, names, stats, hrrr, outdir)` | Background bias correction of step 3; returns the corrected x_b and the value added per group |
| `load_mrms_refc(mrms_dir, when, field, shape)` | MRMS REFC on the model grid at the analysis time; stops if the file is missing or the grid differs |
| `main()` | Everything above |

The full call tree under `main` is in [call_graph.md](call_graph.md#ls3dvarclirun_analysis).
