# analysis/: the variational problem

Three pieces: a map from the control variables to the model state (`state_map.py`, `bmatrix.py`), the
cost function and its minimization (`solver.py`), and plots of the minimization (`diagnostics.py`).

## The cost function

```
J(v) = 1/2 |v|^2  +  sum over groups k of  1/2 sum_i ((H_k(x(v))_i - y_k,i) / sigma_k,i)^2
          Jb                            Jo (Jt2m, Jd2m, Jps, Ju10, Jv10, Jpo_REFC in the log)
```

`v` is the control vector. B enters only through the map `x(v)`, which is built so that
`v = 0` gives the background and `Jb = 1/2 |v|^2` (preconditioned form, B^1/2 inside the map). The
solver needs only `x(v)` and its gradient, which TensorFlow provides by automatic differentiation through
the decoder, the B operators and the observation operators.

| Control (`control_vector`) | Runtime object | `x(v)` |
|---|---|---|
| `blocks` | `HybridControlRuntime` with `bmat=None` | `x_b + sum_m e_m sigma_m G_Lm v_m` (state blocks only; the latent stays at z_b) |
| `pca` with blocks (the hybrid) | `HybridControlRuntime` | `x_b + W [D(z_b + sigma_b E Lambda^1/2 G_L v_z) - D(z_b)] + sum_m e_m sigma_m G_Lm v_m` |
| `pca` without blocks | `ControlSpaceRuntime` | `x_b + W [D(z_b + sigma_b B_z^1/2 v_z) - D(z_b)]` |
| `latent` | `AnalysisStateRuntimeTF` directly | `x_b + D(z) - D(z_b)`, with `Jb = 1/2 |(z - z_b) / sigma_b|^2` (diagonal B on every latent value) |

`D` is the decoder (`AnalysisStateRuntimeTF.analysis_state`), `e_m` selects the block's channel, `W` is
the optional latent land/sea weight (1 everywhere by default), `G_L` a Gaussian smoother of length `L`.

## state_map.py

| Name | What it does |
|---|---|
| `AnalysisStateRuntimeTF(model, x_b, latent_b, state)` | The anchored latent-to-state map. Builds the decoder and tail and stores `refine_b`, the decoder output for z_b |
| `._refine(latent, state)` | Decoder output for a latent, with the skips, processed inputs and time embedding of `state` (fixed at their background values) |
| `.analysis_state(latent, state)` | `x_b + unpad(refine(z) - refine(z_b))`. Anchored: `x(z_b) = x_b` exactly, so the first innovations are the true O-B. No processor and no forecast: the result is valid at the analysis time |
| `.forecast_only` | Alias of `analysis_state` (the name the solver calls on every runtime) |
| `.anchor_error(latent_b, state)` | `max abs(x(z_b) - x_b)`; `run_analysis` stops if it is above 1e-5 |
| `.gradient_norm(latent_b, state, seed=0)` | Norm of the gradient of `<w, x(z)>` at z_b for random w; must be above 0 (checks the graph is differentiable) |

## bmatrix.py

The latent B (hybrid) and the state blocks. Equations in the module docstring.

| Name | What it does |
|---|---|
| `channel_eofs(latent_b, nmodes)` | PCA across the 256 latent channels of one latent state, with the grid points as samples (centred per channel, not standardized). Returns `E (k, C)`, `Lambda (k,)` and the fraction of variance kept |
| `save_eofs(path, E, lam, frac, **meta)` | Writes them to an npz (`E`, `lam`, `var_frac`) |
| `load_eofs(path, nmodes, n_channels)` | Reads them back, checks the channel count, keeps the first `nmodes` |
| `gaussian_kernel_1d(L)` | 1-D Gaussian of standard deviation `L` cells, normalized so the sum of squares is 1 (smoothing white noise keeps unit variance) |
| `gaussian_smooth(v, k1)` | Separable 2-D smoothing of a `(1, ny, nx, k)` field along y and x, with symmetric padding at the edges |
| `latent_weight_field(land, sea_weight, taper_cells, channels, n_channels)` | `(1, H, W, C)` weight on the decoded latent increment: `s + (1 - s) smooth(land)` on the chosen channels, 1 elsewhere; None when `s >= 1` (off) |
| `LatentBMatrix(latent_b, nmodes=65, corr_length=2.0, eof_file=None, eof_save=None)` | Structured latent B. Takes the EOFs from `eof_file` (or `LS3DVAR_EOF_FILE`), else computes them from `latent_b` and optionally saves them; builds `W_E = Lambda^1/2 E` and the smoother |
| `.control_shape` | `(1, ny, nx, nmodes)` |
| `.smooth(v)` | `G_L` applied to each mode field |
| `.sqrt_apply(v)` | `B_z^1/2 v = G_L(v) @ (Lambda^1/2 E)`: latent increment `(1, ny, nx, 256)` |
| `.summary()` | The `STRUCTURED B:` log line |
| `ControlSpaceRuntime(base_runtime, bmat, latent_b, sigma_b, latent_weight=None, x_b=None)` | Latent-only structured control |
| `.to_latent(v)` | `z_b + sigma_b B_z^1/2 v` |
| `.forecast_only(v, state)` (= `analysis_state`) | `x(to_latent(v))`, with the optional sea weight |
| `_weight_setup(base, latent_weight, x_b)` | Prepares the weight tensor and the x_b it needs (from the base runtime when not given) |
| `_weighted(x, x_b, w)` | `x_b + w (x - x_b)`, or `x` when `w` is None |
| `HybridControlRuntime(base_runtime, bmat, latent_b, sigma_b, blocks, grid_shape, n_channels, latent_weight=None, x_b=None)` | One flat control vector `[v_z, v_1, ..., v_m]`; `blocks` is a list of `(channel, sigma_normalized, L, name[, mask])`; `bmat=None` gives blocks only |
| `.control_shape` | `(n_z + m H W,)` |
| `._parts(v)` | Splits `v` into `v_z` and the block fields |
| `.to_latent(v)` | `z_b + sigma_b B_z^1/2 v_z` (z_b when there is no latent part) |
| `.block_increment(v)` | `sum_m sigma_m mask_m G_Lm(v_m) e_m`, normalized units |
| `.forecast_only(v, state)` (= `analysis_state`) | Decoded latent part (weighted), plus the block increment |

## solver.py

| Name | What it does |
|---|---|
| `LS3DVARMultiSolver(runtime)` | Works with any of the runtime objects above |
| `.cost(c, c_b, state, groups, sigma_b)` | `x = runtime.forecast_only(c, state)`; `Jb = 1/2 |(c - c_b) / sigma_b|^2`; for every group `Jk = 1/2 |(op(x) - y) / s|^2`. Returns `Jb`, the dict of `Jk` and the normalized residuals |
| `.solve(latent_background, state, groups, sigma_b, max_iters, latent_first_guess=None, grad_tol=1e-3, cost_tol=1e-4, stop_rel=None, stop_window=5, stop_reduction=None, j_ref=None)` | Minimizes J with SciPy's L-BFGS-B. Each evaluation computes J and its gradient with a TensorFlow gradient tape, prints an `ITER=` line and appends a history row. Keeps the best J seen. Stops on: `max_iters`; gradient norm below `grad_tol` or change in J below `cost_tol` (after 5 evaluations); `stop_rel` (best J improved less than this fraction over the last `stop_window` evaluations: the `EARLY STOP: stall` line); `stop_reduction` (J below `(1 - r) j_ref`). Raises if the observation term has no gradient (the graph is broken). Returns the best control, a result with `message`, and the history |

The `ITER=` counter counts evaluations of J (line searches included), not L-BFGS iterations.

## diagnostics.py

| Name | What it does |
|---|---|
| `plot_convergence(history, output_dir, outer_loop)` | Three PNGs per outer loop: `cost_convergence_outer_XX.png` (J, Jb, Jo), `observation_costs_outer_XX.png` (one line per group, log scale), `innovation_gradient_outer_XX.png` (normalized innovation rms, gradient norms) |
| `_group_columns(keys)` | The per-group cost columns of a history (`J_<name>`, or the legacy `JT2M/JD2M/JPS`) |
| `_plot(iters, series, title, ylabel, path, log=False)` | One line plot to a PNG |
| `_positive(values)` | Values at or below 0 to NaN (log axes) |
| `rms(x)` | Root mean square of a tensor |
| `summarize_innovations(innovation_b, innovation_a)` | O-B vs O-A statistics of two innovation vectors (not called by the current driver) |
