# analysis/: the variational problem

Three pieces: a map from the control variables to the model state (`state_map.py`, `bmatrix.py`), the
cost function and its minimization (`solver.py`), and plots of the minimization (`diagnostics.py`).

## The cost function

```math
J(\mathbf v) \;=\; \underbrace{\tfrac12\,\lVert \mathbf v \rVert^2}_{J_b}
\;+\; \underbrace{\sum_{k} \tfrac12 \sum_{i}
\left( \frac{H_k\big(\mathbf x(\mathbf v)\big)_i - y_{k,i}}{\sigma_{k,i}} \right)^{2}}_{J_o}
```

$`\mathbf v`$ is the control vector, $`k`$ runs over the observation groups and $`i`$ over the
observations of a group. In the log, $`J_b`$ is `Jb` and the $`J_o`$ terms are `Jt2m`, `Jd2m`, `Jps`, `Ju10`,
`Jv10` and `Jpo_REFC`.

B enters only through the map $`\mathbf x(\mathbf v)`$, which is built so that $`\mathbf v = 0`$ gives the
background and $`J_b = \tfrac12 \lVert \mathbf v \rVert^2`$ (preconditioned form: $`B^{1/2}`$ is inside the map). The
solver needs only $`\mathbf x(\mathbf v)`$ and its gradient, which TensorFlow provides by automatic differentiation
through the decoder, the B operators and the observation operators.

For the hybrid (`control_vector: pca` with blocks), with $`\mathbf v = [\mathbf v_z, \mathbf v_1, \dots, \mathbf v_m]`$:

```math
\mathbf x(\mathbf v) \;=\; \mathbf x_b
\;+\; W \odot \Big[ D\big(\mathbf z_b + \sigma_b\, E \Lambda^{1/2} G_L \mathbf v_z\big) - D(\mathbf z_b) \Big]
\;+\; \sum_{m} \sigma_m\, M_m \odot \big(G_{L_m} \mathbf v_m\big)\, \mathbf e_m
```

The first bracket is the latent part: an increment of the latent state $`\mathbf z`$, decoded, minus the
decoded background, so $`\mathbf v_z = 0`$ adds nothing. The sum is the state blocks: one smoothed field per block,
added to one channel. Its latent B is $`\sigma_b^2\, B_z`$, with $`B_z = E \Lambda E^{\top}`$ across channels, times $`G_L G_L^{\top}`$ in space.

| Control (`control_vector`) | Runtime object | `x(v)` |
|---|---|---|
| `blocks` | `HybridControlRuntime` with `bmat=None` | $`\mathbf x_b + \sum_m \sigma_m M_m \odot (G_{L_m} \mathbf v_m)\, \mathbf e_m`$ (state blocks only; the latent stays at $`\mathbf z_b`$) |
| `pca` with blocks (the hybrid) | `HybridControlRuntime` | the equation above |
| `pca` without blocks | `ControlSpaceRuntime` | $`\mathbf x_b + W \odot [D(\mathbf z_b + \sigma_b B_z^{1/2} \mathbf v_z) - D(\mathbf z_b)]`$ |
| `latent` | `AnalysisStateRuntimeTF` directly | $`\mathbf x_b + D(\mathbf z) - D(\mathbf z_b)`$, with $`J_b = \tfrac12 \lVert (\mathbf z - \mathbf z_b) / \sigma_b \rVert^2`$ (diagonal B on every latent value) |

$`D`$ is the decoder (`AnalysisStateRuntimeTF.analysis_state`); $`\mathbf e_m`$ selects the block's channel and $`M_m`$ is its
land mask (1 everywhere for unmasked blocks); $`W`$ is the optional latent land/sea weight (1 everywhere by
default); $`G_L`$ is a Gaussian smoother of length $`L`$; $`E`$ holds the EOFs of the latent channels as columns ($`C \times k`$; the code stores $`E^{\top}`$, shape
`(k, C)`) and $`\Lambda`$ their eigenvalues; $`\sigma_b`$ and $`\sigma_m`$ are the latent and block background error scales.

## state_map.py

| Name | What it does |
|---|---|
| `AnalysisStateRuntimeTF(model, x_b, latent_b, state, recompute=False)` | The anchored latent-to-state map. Builds the decoder and tail and stores `refine_b`, the decoder output for $`\mathbf z_b`$. `recompute`: gradient checkpointing in the decoder (less GPU memory, same values) |
| `._refine(latent, state)` | Decoder output for a latent, with the skips, processed inputs and time embedding of `state` (fixed at their background values) |
| `.analysis_state(latent, state)` | $`\mathbf x_b + \mathrm{unpad}\big(\mathrm{refine}(\mathbf z) - \mathrm{refine}(\mathbf z_b)\big)`$. Anchored: $`\mathbf x(\mathbf z_b) = \mathbf x_b`$ exactly, so the first innovations are the true O-B. No processor and no forecast: the result is valid at the analysis time |
| `.forecast_only` | Alias of `analysis_state` (the name the solver calls on every runtime) |
| `.anchor_error(latent_b, state)` | $`\max \lvert \mathbf x(\mathbf z_b) - \mathbf x_b \rvert`$; `run_analysis` stops if it is above 1e-5 |
| `.gradient_norm(latent_b, state, seed=0)` | Norm of the gradient of $`\langle \mathbf w, \mathbf x(\mathbf z) \rangle`$ at $`\mathbf z_b`$ for a random $`\mathbf w`$; must be above 0 (checks the graph is differentiable) |

## bmatrix.py

The latent B (hybrid) and the state blocks. Equations in the module docstring.

| Name | What it does |
|---|---|
| `channel_eofs(latent_b, nmodes)` | PCA across the 256 latent channels of one latent state, with the grid points as samples (centred per channel, not standardized). Returns $`E^{\top}`$ (`(k, C)`), $`\Lambda`$ (`(k,)`) and the fraction of variance kept |
| `save_eofs(path, E, lam, frac, **meta)` | Writes them to an npz (`E`, `lam`, `var_frac`) |
| `load_eofs(path, nmodes, n_channels)` | Reads them back, checks the channel count, keeps the first `nmodes` |
| `gaussian_kernel_1d(L)` | 1-D Gaussian of standard deviation `L` cells, normalized so the sum of squares is 1 (smoothing white noise keeps unit variance) |
| `gaussian_smooth(v, k1)` | Separable 2-D smoothing of a `(1, ny, nx, k)` field along y and x, with symmetric padding at the edges |
| `latent_weight_field(land, sea_weight, taper_cells, channels, n_channels)` | `(1, H, W, C)` weight on the decoded latent increment: $`s + (1 - s)\, \mathrm{smooth}(\mathrm{land})`$ on the chosen channels, 1 elsewhere; None when `s >= 1` (off) |
| `LatentBMatrix(latent_b, nmodes=65, corr_length=2.0, eof_file=None, eof_save=None)` | Structured latent B. Takes the EOFs from `eof_file` (or `LS3DVAR_EOF_FILE`), else computes them from `latent_b` and optionally saves them; stores $`\Lambda^{1/2} E^{\top}`$ as `self.W` (`(k, C)`) and builds the smoother |
| `.control_shape` | `(1, ny, nx, nmodes)` |
| `.smooth(v)` | $`G_L`$ applied to each mode field |
| `.sqrt_apply(v)` | $`B_z^{1/2} \mathbf v = E \Lambda^{1/2} G_L \mathbf v`$ (in the code: `smooth(v) @ self.W`): latent increment `(1, ny, nx, 256)` |
| `.summary()` | The `STRUCTURED B:` log line |
| `ControlSpaceRuntime(base_runtime, bmat, latent_b, sigma_b, latent_weight=None, x_b=None)` | Latent-only structured control |
| `.to_latent(v)` | $`\mathbf z_b + \sigma_b B_z^{1/2} \mathbf v`$ |
| `.forecast_only(v, state)` (= `analysis_state`) | `x(to_latent(v))`, with the optional sea weight |
| `_weight_setup(base, latent_weight, x_b)` | Prepares the weight tensor and the x_b it needs (from the base runtime when not given) |
| `_weighted(x, x_b, w)` | $`\mathbf x_b + \mathbf w \odot (\mathbf x - \mathbf x_b)`$, or `x` when `w` is None |
| `HybridControlRuntime(base_runtime, bmat, latent_b, sigma_b, blocks, grid_shape, n_channels, latent_weight=None, x_b=None)` | One flat control vector `[v_z, v_1, ..., v_m]`; `blocks` is a list of `(channel, sigma_normalized, L, name[, mask])`; `bmat=None` gives blocks only |
| `.control_shape` | `(n_z + m H W,)` |
| `._parts(v)` | Splits `v` into `v_z` and the block fields |
| `.to_latent(v)` | $`\mathbf z_b + \sigma_b B_z^{1/2} \mathbf v_z`$ ($`\mathbf z_b`$ when there is no latent part) |
| `.block_increment(v)` | $`\sum_m \sigma_m M_m \odot (G_{L_m} \mathbf v_m)\, \mathbf e_m`$, normalized units |
| `.forecast_only(v, state)` (= `analysis_state`) | Decoded latent part (weighted), plus the block increment. Without a latent part (blocks only) it is $`\mathbf x_b`$ plus the block increment: the latent stays at $`\mathbf z_b`$, whose anchored decode is $`\mathbf x_b`$, so the decoder is not run |

## solver.py

| Name | What it does |
|---|---|
| `LS3DVARMultiSolver(runtime)` | Works with any of the runtime objects above |
| `.cost(c, c_b, state, groups, sigma_b)` | `x = runtime.forecast_only(c, state)`; $`J_b = \tfrac12 \lVert (\mathbf c - \mathbf c_b)/\sigma_b \rVert^2`$; for every group $`J_k = \tfrac12 \lVert (H_k(\mathbf x) - \mathbf y_k)/\boldsymbol\sigma_k \rVert^2`$. Returns `Jb`, the dict of `Jk` and the normalized residuals |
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
