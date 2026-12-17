# hrrrcast/: the forecast model, taken apart

LS-3DVar doesn't run HRRRCast as a black box. It needs the network's encoder (state to latent) and
decoder (latent to state) separately, and needs the decoder to be differentiable so the solver can
compute gradients with respect to the latent state. This package rebuilds those pieces from the layers
of the trained Keras model (`model.keras`).

## The HRRRCast network, as LS-3DVar uses it

HRRRCast is a diffusion model: a U-Net that predicts the clean state from a noisy one. Its input
has 329 channels on the (padded) model grid:

```
predicted state 138 | GFS forcing 42 | noised state 138 | static 2 | date 7 | step 1 | lead 1
```

and its output is

```math
\mathrm{out} \;=\; \mathrm{refine} \;+\; s_{\mathrm{skip}}\,\big(\mathrm{hrrr} - \mathrm{noised}\big) \;+\; \mathrm{noised}
```

then cropped back to the model grid. `refine` is the decoder output and $`s_{\mathrm{skip}}`$ the model's skip scale
(`skip_scale`). Inside, an **encoder** brings the 329 input channels down to 256
channels on a grid 8 times coarser (three 2x poolings), 14 **processor** blocks work on that latent grid,
and the **decoder** brings it back up with skip connections from the encoder.

**Analysis mode** (`analysis_input.build_analysis_input`): put the background $`\mathbf x_b`$ in both the
predicted-state and the noised slots, and set the diffusion step to 0 (an almost clean input). The
network then returns about $`\mathbf x_b`$, and the decoder acts as a map from the latent state to the state at the
analysis time. LS-3DVar uses the latent after the encoder (`encoder_2_maxpooling`) as its control
variable $`\mathbf z`$ and skips the processor (see [analysis.md](analysis.md#state_mappy)).

Sizes for `fl_panhandle`: model grid 267 x 247, padded to 272 x 248 (the tail crops 3 rows at the top, 2 at
the bottom and 1 column at the left), latent grid 34 x 31 x 256. The hybrid's latent control (65 EOF modes)
has 34 x 31 x 65 = 68,510 values, against 267 x 247 x 138 = 9.1 million state values (about 130 times
fewer).

## Modules

| Module | Used by | Role |
|---|---|---|
| `analysis_input.py` | `run_analysis` | Build the 329-channel input for analysis mode |
| `latent.py` | `run_analysis` | Run the encoder once, keep the latent and the skip connections |
| `decoder.py` | `analysis/state_map.py` | Decoder in TensorFlow, differentiable (returns tensors) |
| `tail.py` | `analysis/state_map.py` | The output shortcut and the unpadding |
| `channels.py` | `run_analysis`, `verify_state`, `large_scale_blend` | Channel names, aliases, units, normalization statistics, wind grid rotation |
| `time_features.py` | `analysis_input`, `make_forecast_background` | Date, diffusion-step and lead-time input channels, as in HRRRCast's `fcst.py` |
| `encoder.py` | tests | Encoder alone (returns numpy) |
| `processor.py` | tests | The 14 processor blocks, rebuilt layer by layer |
| `decoder_numpy.py` | tests | Decoder returning numpy arrays (for parity tests) |

### analysis_input.py

| Name | What it does |
|---|---|
| `NUM_DIFFUSION_STEPS` | 200, the number of diffusion steps HRRRCast was trained with |
| `predicted_channel_count(hrrr)` | `len(pl_vars) * len(levels) + len(sfc_vars)` = 138 |
| `build_analysis_input(hrrr, gfs, lead_hour=1, diffusion_step=0)` | Returns `X (1, H, W, 329)` and `x_b (1, H, W, 138)`. Concatenates $`\mathbf x_b`$, the first GFS forcing time, $`\mathbf x_b`$ again (noised slot), the static channels of the hrrr npz, the date encoding of `init + lead_hour`, the step encoding `diffusion_step / 200` and the lead encoding. `run_analysis` calls it with `lead_hour=1, diffusion_step=0` |

### latent.py

| Name | What it does |
|---|---|
| `extract_latent(model, X)` | Builds a probe model with outputs at seven named layers and runs it once on X. Returns `(latent, state)`: `latent` is `encoder_2_maxpooling` (the control variable $`\mathbf z_b`$), `state` holds what the decoder needs and LS-3DVar keeps fixed at the background: `processed` (the processed inputs), `skip0`, `skip1` (encoder skips), `time_vec` (time embedding), `diff_inputs_scaled`, `noised_input_slice` |

### decoder.py

| Name | What it does |
|---|---|
| `DecoderRuntimeTF(model)` | Takes the four decoder sub-models from the Keras model: `decoder_0_recomp`, `decoder_1_recomp`, `decoder_2_recomp`, `output_refine_recomp` |
| `DecoderRuntimeTF.decode_features(processor_output, skip1, skip0, processed, time_vec)` | Three times: nearest-neighbour upsample by 2, concatenate the skip, run the decoder stage with the time embedding; then the refine stage. Returns `{d0, d1, d2, refine}` as tensors, so gradients flow back to `processor_output` (the latent) |

### tail.py

| Name | What it does |
|---|---|
| `TailModelRuntimeTF(crop_top=3, crop_bottom=2, crop_left=1, crop_right=0)` | The network's last layers: shortcut and unpadding |
| `.validate(output_refine, diff_inputs_scaled, noised_input_slice)` | Raises if the three shapes differ |
| `.shortcut(...)` | `output_refine + diff_inputs_scaled + noised_input_slice` |
| `.unpad(shortcut)` | Crops the padding back to the model grid |
| `.forecast(...)` | `unpad(shortcut(...))` |
| `.forecast_with_intermediates(...)` | The same, returning `{shortcut, forecast}` |

LS-3DVar uses only `unpad`: the anchored map subtracts the background's refine, so the shortcut terms cancel.

### channels.py

| Name | What it does |
|---|---|
| `PRES_MEAN`, `T2M_STD`, ... `BUILTIN_STATS` | Normalization of PRES, MSLMA, T2M, D2M (fallback if `normalize-stats.nc` can't be read) |
| `ALIASES` | Other names of U10, V10, PS in different npz versions (`UGRD10M`, `U10`, ...) |
| `UNITS` | Physical unit per variable, for printing |
| `channel_names(npz)` | The 138 channel names: `VAR_LEVEL` for every pressure-level variable and level, then the surface variables |
| `resolve_name(names, key)` | `key` if it is a channel name, else the first alias that is; `KeyError` listing the surface channels otherwise |
| `resolve_channel(names, key)` | Index of `resolve_name` |
| `unit_of(name)` | Unit of a channel |
| `_split(name)` | `'TMP_850'` to `('TMP', 850.0)`; surface names to `(name, None)` |
| `stats_from_dataset(ds, name, prefix="")` | `(mean, std)` of a channel from `normalize-stats.nc`, trying the layouts the file has had; `prefix="GFS-"` for the forcing statistics |
| `open_stats(path)` | Open and load `normalize-stats.nc` with xarray |
| `ChannelStats(cfg, names)` | Statistics lookup in this order: `cfg["channel_stats"]`, `cfg["normalize_stats_nc"]`, built-ins |
| `ChannelStats._dataset()` | Opens the nc file once and checks it reads the known T2M values before using it (protects against a layout it doesn't understand) |
| `ChannelStats.get(name, gfs=False)` | `(mean, std)` of a state channel, or of the GFS forcing channel with `gfs=True`; cached |
| `grid_rotation(lats, lons)` | `cos` and `sin` of the angle between the grid x-axis and local east, from the lat/lon arrays (no projection formulas). Used to turn grid-relative model winds into earth-relative ones |

### time_features.py

Copies of the time-feature code of HRRRCast's `fcst.py`, so the inputs match the operational model exactly.

| Name | What it does |
|---|---|
| `compute_time_features(valid_time)` | The 7 date features: sin and cos of hour of day, sin and cos of day of year, and three flags for the HRRR v4 (from 2021-03-23), HRRR v3 (2018-07-12 to 2021-03-23) and GFS v15 (2019-06-01 to 2021-03-23) periods |
| `make_date_encoding(valid_time, nlat, nlon)` | Those 7 features broadcast to `(1, nlat, nlon, 7)` |
| `make_step_encoding(value, nlat, nlon)` | The diffusion-step channel, filled with `value` (`run_analysis` passes 0) |
| `make_lead_encoding(lead_hour, nlat, nlon)` | The lead-time channel, `lead_hour / 6` as in `fcst.py` |
| `build_temporal_encodings(valid_time, lead_hour, nlat, nlon)` | The three, with the step channel at 1.0 (the first step of a forecast, not analysis mode) |

### encoder.py, processor.py, decoder_numpy.py (tests only)

| Name | What it does |
|---|---|
| `EncoderRuntime(model)` | Sub-model from the input to `encoder_2_maxpooling` |
| `EncoderRuntime.encode(x)` | Latent as numpy |
| `EncoderRuntime.latent_shape()` | Output shape of the encoder |
| `ProcessorRuntimeTF(model)` | Collects the layers of the 14 processor blocks (`processor_{i}_res_{i+1}_*`) |
| `ProcessorRuntimeTF.run_block(x, time_vec, block)` | One block: conv, layer norm, ReLU, conv, layer norm, FiLM time modulation (gamma, beta), CBAM channel attention, CBAM spatial attention, residual add, ReLU |
| `ProcessorRuntimeTF.run(latent, time_vec)` | The 14 blocks in order |
| `DecoderRuntime(model)` | As `DecoderRuntimeTF` |
| `DecoderRuntime.decode_features(...)` | As `DecoderRuntimeTF.decode_features`, returning numpy arrays |

`tests/test_decode_parity.py` checks that encoder, processor and decoder rebuilt this way match one
forward pass of the Keras model at every stage.
