# obs/: observations from file to cost function

This package turns IODA files into what the solver needs: for each variable, the observed values y,
their errors $`\sigma_o`$, the grid cell of each station, and an operator H that maps a model state to the
observed quantity. It also does the time window, QC, the hold-out split and the per-observation
diagnostics files.

## The path of an observation in one analysis

```
obsdb/<type>/<cycle>/*.nc4                                    (IODA: MetaData, ObsValue, DerivedObsValue, ObsError)
  ioda.ObservationProvider.from_config        read every provider folder -> SurfaceObservation list
  time_window.apply_time_window               |t_obs - t_ana| <= 30 min, then nearest report per station and variable
  pipeline.load_observations                  split by variable, station -> nearest grid cell (grid.build_station_indices)
run_analysis (per variable):
  operators.*                                 H(x) in physical units (+ station-height corrections)
  innovations d = H(x_b) - y
  gross_filter.ObservationFilter.apply        |d| <= threshold (10 K, 15 K, 300 Pa, 10 m/s)
  qc.ObsQC.apply                              blacklist, network check, buddy check; error scale per network
  holdout.is_heldout                          withheld stations leave the cost function, kept for scoring
  diag.ObsDiag                                records every report and why it was rejected -> obs_diag_<cycle>.nc
```

**Sign conventions.** Inside the code, the innovation is $`d = H(\mathbf x) - y`$ (model minus observation): QC
thresholds, `mean(H x - y)` in the log and the `bias` in `verification.csv` use it. The diagnostics files
follow JEDI: $`\mathrm{ombg} = y - H(\mathbf x_b)`$ and $`\mathrm{oman} = y - H(\mathbf x_a)`$ (observation minus model).

## Modules

| Module | Role |
|---|---|
| `types.py` | `SurfaceObservation` (one report of one variable) and `SurfaceObservationSet` |
| `ioda.py` | Read IODA files (and JSON or manual lists) into observations |
| `time_window.py` | Analysis time, time window, nearest-report thinning |
| `grid.py` | Station to nearest grid cell |
| `pipeline.py` | `load_observations`: the three above, organized per variable |
| `operators.py` | Observation operators H(x): T2M, D2M, pressure (with height correction), winds (with grid rotation), generic channels, REFC superobs |
| `gross_filter.py` | Innovation threshold (or percentile) check |
| `qc.py` | Blacklist, network check, buddy check, error scaling |
| `holdout.py` | Which stations are never assimilated |
| `diag.py` | Per-observation diagnostics files (JEDI-style groups) |

### types.py

| Name | What it does |
|---|---|
| `SurfaceObservation` | Dataclass: `station, lat, lon, variable` (IODA name), `value` (physical units), `error`, `source` (network: asos, tempest, grenade), `time` (datetime64[s] or None), `elevation` (m or None), `file` and `loc` (the observation file and its `Location` index; None for manual or JSON input) |
| `SurfaceObservationSet(observations)` | A list of observations with accessors |
| `.values()`, `.errors()`, `.latitudes()`, `.longitudes()` | float32 arrays |
| `.stations()`, `.times()` | station ids; times as datetime64[s] (NaT when missing) |
| `.filter_variable(variable)` | New set with one variable |
| `.count()`, `.variable_counts()`, `.summary()` | Count, count per variable, printed summary |

### ioda.py

| Name | What it does |
|---|---|
| `ELEVATION_KEYS`, `WIND_VARIABLES` | MetaData names tried for station height; the two wind variables |
| `_read_times(meta, n)` | `MetaData/dateTime` to datetime64[s], whether xarray decoded it or it is raw seconds since the epoch in the `units` attribute; NaT where missing |
| `_read_elevation(meta, n)` | First elevation variable found; NaN outside -9000..9000 m |
| `ObservationProvider` | Reader |
| `.from_manual(observations)` | List of dicts (`station, lat, lon, value`, optional `variable, error, source, time, elevation`) to a set |
| `.from_json(filename)` | The same from a JSON file |
| `.from_ioda_directory(path, source_name)` | Every `*.nc4` in a folder. Reads `airTemperatureAt2M`, `dewPointTemperatureAt2M` (kept between 180 and 340 K), `windEastwardAt10M`, `windNorthwardAt10M` (abs < 75 m/s) from `ObsValue`, and `stationPressure` (30,000 to 110,000 Pa) from `DerivedObsValue`; errors from `ObsError` when present, else 1 |
| `.from_config(cfg)` | Reads every `cfg.observations.providers` entry `{type, path}` (set per cycle by `run_cycles`) |

### time_window.py

Config: `observations.time_window: {enabled: true, half_width_minutes: 30, thinning: nearest, keep_untimed: false}`.

| Name | What it does |
|---|---|
| `analysis_time_from_npz(hrrr)` | The background's `init_datetime` (the valid time) as datetime64[s] |
| `describe_times(observations, t_ana, label)` | Prints count, station-variables, and min / median / max of `t_obs - t_ana` in minutes |
| `apply_time_window(observations, t_ana, cfg)` | Keeps reports within the half width (untimed ones only with `keep_untimed`), then with `thinning: nearest` one report per (network, station, variable), the nearest in time. If no file has times, it warns and returns everything |

### grid.py

| Name | What it does |
|---|---|
| `station_to_grid(lat, lon, grid_lat, grid_lon)` | `(iy, ix)` of the grid cell with the smallest squared lat/lon distance |
| `build_station_indices(obs_set, hrrr_npz)` | `iy, ix` int32 arrays for every observation, using `lats`/`lons` of the npz |

### pipeline.py

| Name | What it does |
|---|---|
| `VARIABLES` | Short key to IODA name: `t2m, d2m, ps, u10, v10` |
| `load_observations(cfg)` | Reads the providers, applies the time window against the background's time, and returns `{filter, analysis_time, <key>_obs, <key>_y, <key>_x}` for each of the five keys (`_y`, `_x` as int32 tensors). Innovation checks come later in `run_analysis`, once H(x_b) exists |

### operators.py

Every operator has the form `op(x, obs_y, obs_x) -> H(x)`: `x` is a normalized state `(1, H, W, C)`
tensor, the result is a tensor of model values at the stations in physical units. All are written in
TensorFlow, so the solver gets their gradients.

| Name | What it does |
|---|---|
| `PRES_CHANNEL=120`, `MSLMA_CHANNEL=121`, `T2M_CHANNEL=123`, `D2M_CHANNEL=128` | Fixed channel indices in the 138-channel state |
| `PRES_MEAN`, `PRES_STD`, ... | Their normalization |
| `G`, `RD`, `LAPSE` | 9.80665 m/s2, 287.05 J/kg/K, 0.0065 K/m |
| `gather_points(field, obs_y, obs_x)` | Values of a `(1, H, W)` field at the stations |
| `t2m_observation_operator`, `d2m_observation_operator` | T2M, D2M in K at the nearest cell |
| `pres_observation_operator` | Surface pressure at the model terrain height, no correction |
| `mslp_observation_operator` | Mean sea-level pressure (not used by the current config) |
| `station_height_offsets(observations, obs_y, obs_x, orog)` | `dz = station elevation - model terrain` per observation (0 when the elevation is unknown) and the number unknown |
| `make_station_pressure_operator(dz)` | Pressure at the station height: $`p_{\mathrm{stn}} = p_{\mathrm{sfc}} \exp\!\big(-g\,\Delta z / (R_d T_v)\big)`$, with $`\Delta z`$ the station minus model terrain height and $`T_v`$ from model T2M (lapse-adjusted to mid-layer) and humidity from model D2M. Used when `observations.pressure_height_correction: true` |
| `make_channel_operator(channel, mean, std)` | Any channel in physical units |
| `make_wind_operator(component, iu, iv, stats_u, stats_v, cos_t=None, sin_t=None)` | U10 or V10 earth-relative: with `cos_t, sin_t` (from `channels.grid_rotation`) it rotates the model's grid-relative winds; without, it takes them as earth-relative. `observations.wind_rotation` (`grid`, `earth`, `auto`) picks which |
| `make_lapse_operator(base_operator, dz, lapse_k_per_m)` | T2M / D2M at the station height: `T - lapse * dz` |
| `lapse_settings(cfg)` | `{t2m, d2m}` lapse rates in K/m from `observations.temperature_height_correction`, or `{}` when off (the default) |
| `superob_boxes(H, W, box)` | Row and column indices of all complete `box x box` tiles |
| `make_superob_operator(channel, mean, std, box, floor=None, leak=0.2)` | Mean over each tile of a channel (REFC). Below `floor` values are compressed (`floor + leak * (f - floor)`), so "no echo" at -10 or -30 dBZ counts about the same while the gradient stays non-zero. The same operator is applied to MRMS to get y, so model and observation are averaged identically |

### gross_filter.py

Config: `ls3dvar.observation_filter: {enabled, type: innovation | percentile, thresholds: {var: value}, percentile: 99}`.

| Name | What it does |
|---|---|
| `ObservationFilter(cfg)` | Reads the config block |
| `.enabled` | Property: the block's `enabled` |
| `.apply(variable, observations, innovations)` | Dispatches to the filter type; returns the kept observations |
| `._innovation_filter(variable, observations, innovations)` | Keeps $`\lvert H(\mathbf x_b) - y \rvert \le`$ `thresholds[variable]` |
| `._percentile_filter(observations, innovations)` | Keeps `abs(d)` up to the given percentile |
| `.innovation_stats(innovations)` | count, mean, rms, and the 50/75/90/95/99th percentiles of `abs(d)` (printed in the log) |

### qc.py

Applied after the gross filter, on the innovations against $`\mathbf x_b`$. Config: `ls3dvar.obs_qc` (see the module
docstring for every key).

| Name | What it does |
|---|---|
| `_hav_km(lat1, lon1, lat2, lon2)` | Great-circle distance in km |
| `ObsQC(cfg)` | Reads blacklist, network check `k`, buddy settings, error scales |
| `.scale(var, source)` | Error multiplier of a network (optionally per variable) |
| `.sigmas(var, obs_list, sigma)` | $`\sigma_o`$ per observation after scaling |
| `.network_summary(var, obs_list, innov)` | Prints count, mean and rms of O-B per network |
| `.apply(var, obs_list, innov, sigma)` | 1. blacklist (stations, or networks per variable); 2. network check: reject $`\lvert d - \operatorname{median}_{\mathrm{network}}(d) \rvert > k\,\sigma`$ (so a network-wide bias doesn't reject the network); 3. buddy check: compare each $`d`$ with the median of same-variable neighbours within `radius_km`, reject the worst offender above $`k \max(\sigma,\ 1.4826\,\mathrm{MAD})`$, recompute, repeat, at most `max_reject_fraction`; stations with too few buddies are kept. Records every rejection in `.rejected`, prints them, returns the kept list |

### holdout.py

| Name | What it does |
|---|---|
| `parse_spec("k/K")` | `(k, K)`, or None for an empty value |
| `station_fold(station, K)` | `crc32(station id) % K`: the same for a station in every cycle and every run |
| `is_heldout(station, spec)` | True when the station's fold is `k` |

### diag.py

| Name | What it does |
|---|---|
| `QC_ASSIMILATED..QC_GROSS`, `QC_MEANING` | Codes 0 assimilated, 1 held out, 2 blacklist, 3 network check, 4 buddy check, 5 innovation check |
| `QC_MISSING`, `QC_NOT_USED`, `QC_MEANING_FILE` | Two more codes for the files in the input layout: 6 missing in the file, 7 not used (the reader's range check, the time window, thinning or outside the domain) |
| `_qc_code(reason)` | Rejection text to code |
| `_epoch(t)` | datetime64 to IODA int64 seconds (the IODA missing value when None) |
| `ObsDiag()` | Collects per-variable lists during the analysis |
| `.add(key, var, obs_list, iy, ix, op, err, sigma)` | Registers the full list of a variable (after the time window, before QC) and its operator |
| `._mark(key, before, kept, reasons)` | Marks the reports in `before` but not in `kept` as rejected, with a reason |
| `.reject_gross(key, before, kept, threshold=None)` | `_mark` with "innovation abs(O-B) > threshold" |
| `.reject_qc(key, before, kept, rejected_rows)` | `_mark` with the `ObsQC` reasons |
| `.table(x_b, x_a, held_flag)` | One row per report: metadata, `ObsValue`, `ObsError`, `EffectiveError`, `hofx0` = $`H(\mathbf x_b)`$, `hofx1` = $`H(\mathbf x_a)`$, `ombg`, `oman`, `EffectiveQC`, `qcReason`, `sourceFile`, `locationIndex` |
| `.write(path_nc, x_b, x_a, held_flag, attrs=None, csv=True)` | Writes the table as NetCDF4 with JEDI-style groups (`MetaData/`, `ObsValue/`, `hofx0/`, ...) and as CSV |
| `write_like_input(df, out_dir, prefix="obsdiag_", attrs=None)` | For every observation file in the table: a copy named `obsdiag_<input name>` with the same `Location` dimension, groups, variables and attributes, plus groups `hofx0`, `hofx1`, `ombg`, `oman`, `EffectiveError`, `EffectiveQC`, each with one variable per observed quantity (input name and units). Unused locations: fill value, `EffectiveQC` 6 or 7. Returns the paths |
| `write_refc_diag(path_nc, pseudo, x_b, x_a, box, lats, lons, grid_shape, attrs=None)` | REFC pseudo-observation tiles: per tile `ObsValue, ObsError, hofx0, hofx1, ombg, oman` with its centre lat/lon, and the same on a `(tile_y, tile_x)` grid (NaN where MRMS has no coverage); returns rms of O-B and O-A per channel |

Reading the file in the input layout (same `Location` as the obs-database file, so the two line up):

```python
import netCDF4 as nc
with nc.Dataset("obsdiag_asos_obs_20261124T12Z.nc4") as ds:
    t_omb = ds["ombg/airTemperatureAt2M"][:]          # masked where not used
    t_qc  = ds["EffectiveQC/airTemperatureAt2M"][:]   # 0 assimilated, 1 held out, 2-5 rejected, 6 missing, 7 not used
    stn   = ds["MetaData/stationIdentification"][:]
```

Reading the one-row-per-report file:

```python
import xarray as xr
ds = {g: xr.open_dataset("obs_diag_20261124T12Z.nc", group=g) for g in ("MetaData", "ombg", "oman", "EffectiveQC")}
# or simply
import pandas as pd; df = pd.read_csv("obs_diag_20261124T12Z.csv")
df[df.EffectiveQC == 1].groupby("variableKey")[["ombg", "oman"]].apply(lambda d: (d**2).mean()**0.5)   # held-out O-B / O-A rms
```
