# 03. Inputs: what a run reads, and how each input is made

A run needs five kinds of input. The container makes all of them with one command (`cycle` or
`case` without `SKIP_PREP`), but each step can also run alone, which is the way to debug or to prepare
data on one machine and cycle on another.

| Input | Made by (container command) | Where it ends up (under the data folder) |
|---|---|---|
| Domain and case definitions | you (text files in the repo) | `domains/<name>.env`, `cases/<name>.env` |
| HRRRCast weights | provided (bundle or S3) | mounted at `/models` |
| Reference HRRR + GFS model input | `stage` | `runs/<domain>/reference/hrrr_ana/<cycle>/` |
| MRMS radar reflectivity | `mrms` | `mrms/<domain>/<cycle>/` |
| Surface stations (IODA) | `asos`, then `obsdb` | `ioda/asos/<domain>/`, then `obsdb/<domain>/<type>/<cycle>/` |

`<cycle>` is always `YYYYMMDDTHHZ`, e.g. `20261124T12Z`. Times on the command line are
`YYYY-MM-DDTHH` (UTC).

## 1. The data folder

One folder holds everything a run reads and writes. `run.sh` mounts it at `/data` (`DATA_DIR=...`).
After running the Florida case it looks like this:

```
<data folder>/
  runs/fl_panhandle/
    subrun/20261124/11/               HRRRCast run per hour (from stage): hrrr_*.npz, gfs_*.npz, F01 output
    reference/
      hrrr_ana/20261124T11Z/          links into subrun/: hrrr_20261124_11.npz, gfs_20261124_11.npz, hrrrcast_m00_f01.nc
      manifest.txt                    one line per staged hour
      run_cycle_<cycle>.log           log of each run_cycle.sh call
    obsdb_cycles.yaml                 rendered obsdb settings (from obsdb)
    config/
      analysis_<exp>.yaml             rendered analysis settings (from cycle)
      experiment_<exp>.yaml           rendered experiment settings (from cycle)
  mrms/fl_panhandle/20261124T12Z/mrms_20261124_12.npz
  wxbox/datasets/iem-asos/2026/11/iem-asos-<STATION>-202611.csv    IEM station mirror (shared by all domains)
  ioda/asos/fl_panhandle/iem_asos_obs_20261124T120000Z.nc4         IODA, one file per hour
  ioda/tempest/, ioda/grenade/        optional, other station networks (you provide them)
  obsdb/fl_panhandle/asos/20261124T12Z/asos_obs_20261124T12Z.nc4   per-cycle obs database
  experiments/fl_panhandle/<exp>/     results (see 04_cycling.md)
```

Several domains can share one data folder: everything except the IEM mirror (`wxbox/`) and the optional
`ioda/tempest`, `ioda/grenade` feeds is under a domain name.

## 2. Which hours are needed

To cycle `START` to `END` with forecasts to `LMAX` hours (default 3) and verification on:

| Input | Hours |
|---|---|
| Reference HRRR + GFS | `START - 1h` to `END + LMAX` (the first background is the 1-h forecast from `START - 1h`; verification needs the HRRR analysis at every forecast valid time) |
| MRMS, ASOS, obsdb | `START` to `END + LMAX` |

With `VERIFY=false`, everything stops at `END`. `cycle` computes these ranges itself. For
`START=2026-11-24T12 END=2026-11-24T15` it stages 11Z to 18Z.

## 3. Domain and case files

**Domain** (`domains/<name>.env`, sourced by `run/ls3dvar.sh` at start-up):

```bash
SUB_BBOX=N,W,S,E            # region of interest, degrees (west negative), e.g. 35.0,-118.77,33.25,-117.0
SUB_HALO=40                 # extra HRRR cells on every side (120 km); 100 makes fl_big1100km from the fl_panhandle box
DOMAIN_NAME=<name>
ASOS_NETWORKS="FL_ASOS AL_ASOS GA_ASOS MS_ASOS"   # IEM state networks covering region + halo
```

HRRRCast only runs on crops whose size satisfies `height % 8 == 3` and `width % 8 == 7`.
`run_cycle.sh` sizes and places a legal box around `SUB_BBOX` + `SUB_HALO` automatically. To see the
box before a run, use `src/crop_domain.py --bbox ... --halo 40 --dry-run` as shown in
[../subdomain.md](../subdomain.md) ("Sizing or checking a box without running anything"), which also
explains why the size rule exists. After staging one hour of a new domain, check the printed
`model_input=(1, H, W, 140)`. The domains in the repo: `socal`, `fl_panhandle` (267 x 247 cells, 26.7
to 34.5 N, 90.4 to 81.8 W) and `fl_big1100km` (the same box with a 100-cell halo: 387 x 367 cells,
24.9 to 36.3 N, 92.3 to 79.5 W; [06_case_fl_big1100km.md](06_case_fl_big1100km.md)).

**Case** (`cases/<name>.env`, read by `run.sh case <name>`):

```bash
# One-line description (shown by `run.sh cases`)
DOMAIN=fl_panhandle
START=2026-11-24T12
END=2026-11-24T15
HOLDOUT=0/5            # withhold 1 station in 5 from the analysis, for scoring; null = assimilate all
LEADS=[1, 2, 3]
VERIFY=true
```

Any value except `DOMAIN` can be overridden from the environment, e.g. three cycles instead of four:
`START=2026-11-24T12 END=2026-11-24T14 ./run.sh case fl_panhandle_20261124`. A new
case is a new file in `cases/`; with the source mounted (`DOCKER_ARGS`, see
[02_quickstart.md](02_quickstart.md#3-use-the-current-code)) it is picked up without a rebuild. A new
domain file needs the `domains/` folder mounted the same way (add
`-v $S/domains:/opt/hrrrcast/domains`) or an image rebuild.

## 4. Reference HRRR + GFS (`stage`)

```bash
DATA_DIR=./ls3dvar-fl DOMAIN=fl_panhandle ./run.sh stage 2026-11-24T11 2026-11-24T18
```

Runs `scripts/realtime/stage_reference.sh START END`. For each hour `H` it:

1. Runs `run_cycle.sh H 1 1 1 <repo> runs/<domain>` (a plain 1-h HRRRCast forecast, one member, no DA)
   unless `subrun/YYYYMMDD/HH/hrrr_*.npz` already exists. That downloads the HRRR analysis and GFS
   forecast from NOAA open data, crops the raw GRIB2 to the domain (`src/crop_grib2.py`), builds the
   model input (`src/make_ics.py`, `src/make_bcs.py`) and runs the forecast (`src/fcst.py`).
2. Links the results into `reference/hrrr_ana/<cycle>/` with relative links (so the tree still works
   when the folder is mounted somewhere else), and appends a line to `manifest.txt`.
3. Prints `init_datetime=... model_input=(1, H, W, 140)` as a check. For `fl_panhandle` the shape is
   `(1, 267, 247, 140)`.

Hours that fail are logged (`reference/run_cycle_<cycle>.log`) and skipped, and the next hour is tried.
Time: about 8 to 11 minutes per hour on the laptop, mostly downloading and preprocessing full-CONUS
GRIB2.

**The npz files** (NumPy archives; open with `np.load`):

| Key | Shape | Content |
|---|---|---|
| `model_input` | `(1, H, W, 140)` float | HRRRCast input, normalized: 138 forecast channels (pressure-level variables on levels, then surface variables) plus static channels |
| `init_datetime` | str | valid time, `YYYY-MM-DD HH:MM:SS` |
| `pl_vars`, `levels`, `sfc_vars` | lists | pressure-level variables, levels and surface variables that name the 138 forecast channels (`len(pl_vars) * len(levels) + len(sfc_vars)`) |
| `lats`, `lons` | `(H, W)` | grid |
| `LAND_raw`, `OROG_raw` | `(H, W)` | land fraction (0 to 1) and terrain height |

`gfs_*.npz` holds the GFS forcing for the next hours in its own `model_input`. A background or forecast
npz written by LS-3DVar is a copy of the `hrrr_*.npz` it started from, with `model_input` replaced and
`init_datetime` set to the valid time, plus `bg_source_init`, `bg_lead_hours` and similar bookkeeping keys.

## 5. MRMS reflectivity (`mrms`)

```bash
DATA_DIR=./ls3dvar-fl DOMAIN=fl_panhandle ./run.sh mrms 2026-11-24T12 2026-11-24T18
```

Runs `scripts/realtime/mrms_stage.py --start S --end E --out /data/mrms/<domain> --grid-npz <a staged
hrrr npz>`. For each hour `t` it downloads the 2-minute MRMS `MergedReflectivityQCComposite` files in
`(t - 30 min, t]` from the NOAA open-data bucket (anonymous HTTPS), maps each 1-km pixel to the nearest
3-km model cell, and writes `mrms/<domain>/<cycle>/mrms_YYYYMMDD_HH.npz`:

| Key | Shape | Content |
|---|---|---|
| `refc_seq` | `(T, H, W)` | dBZ per frame, maximum of the pixels in each cell; no echo = 0, no radar coverage = NaN |
| `refc_mean` | `(T, H, W)` | the same with the mean (in linear Z, back to dBZ) |
| `coverage` | `(T, H, W)` | fraction of each cell's pixels with radar coverage |
| `refc_t`, `refc_t_mean` | `(H, W)` | the frame nearest to `t` (max / mean). The analysis uses `refc_t_mean` |
| `times`, `lats`, `lons` | | frame times, grid |

It needs a staged hrrr npz for the grid, so run `stage` first.

## 6. Surface stations (`asos`, then `obsdb`)

```bash
DATA_DIR=./ls3dvar-fl DOMAIN=fl_panhandle ./run.sh asos  2026-11-24T12 2026-11-24T18
DATA_DIR=./ls3dvar-fl DOMAIN=fl_panhandle ./run.sh obsdb 2026-11-24T12 2026-11-24T18
```

**`asos`** has two parts:

1. **Mirror** (skipped with `ASOS_SKIP_SYNC=1`): `scripts/realtime/sync_iem_asos.py --network <net>
   --local-root /data/wxbox/datasets/iem-asos --months N --workers 3` for each network in
   `ASOS_NETWORKS`. It downloads one CSV per station and month from the Iowa Environmental Mesonet into
   `wxbox/datasets/iem-asos/YYYY/MM/`. The first sync of a month takes 20 to 40 minutes (IEM rate
   limits); a few `SSLError` / `Connection reset` failures out of hundreds of stations are normal and
   don't stop the run. `N` counts back from the current month to the month of the first cycle, so a past
   case gets its own month (a case from last month syncs 2 months). Setting `--months`, `--year`,
   `--start-year` or `--full` in `ASOS_SYNC_ARGS` overrides that.
2. **Convert**: `scripts/realtime/iem/iem_to_ioda.py --start S --end E --step 1h --half-width 30m
   --bbox <domain box + 0.25 deg> --outdir /data/ioda/asos/<domain> --at-level-names` writes one IODA
   file per hour, `iem_asos_obs_YYYYMMDDTHH0000Z.nc4`, with every report within 30 minutes of the hour.
   `--at-level-names` gives the variable names the analysis expects (`airTemperatureAt2M`,
   `dewPointTemperatureAt2M`, `windEastwardAt10M`, `windNorthwardAt10M`, `stationPressure`).

**`obsdb`** renders `scripts/realtime/obsdb_cycles.template.yaml` into `runs/<domain>/obsdb_cycles.yaml`
and runs `scripts/realtime/build_obsdb_cycles.py` on it. For each cycle and observation type it:

1. opens every raw IODA file whose name time is within 2 hours of the cycle,
2. keeps locations where any assimilated variable is valid and whose report time is within 30 minutes,
3. keeps locations inside the model grid (from the hrrr npz, plus 0.05 degrees),
4. removes duplicates from overlapping files and keeps the report nearest the cycle time per station,
5. writes `obsdb/<domain>/<type>/<cycle>/<type>_obs_<cycle>.nc4`.

It prints one line per cycle and type, e.g.
`asos 20261124T12Z: files=3 raw=615 any-valid=614 window=204 domain=184 dedup=184 out=184 stations=184`.
For `fl_panhandle` expect about 185 ASOS stations per hour.

**Other station networks.** `obsdb` also builds `tempest` and `grenade` when `/data/ioda/tempest` or
`/data/ioda/grenade` exist, from files matching `*YYYYMMDDTHH*.nc4` in IODA format with the same
variable names. Their observation errors and elevation rules are in the obsdb template. The cycle
assimilates every type that has a folder under `obsdb/<domain>/`.

## 7. HRRRCast weights

`model.keras` (the trained network) and `normalize-stats.nc` (per-channel means and standard deviations)
in one folder, mounted read-only at `/models` (`MODELS_DIR=...`, default `wxdas/models/net-diffusion`).
At start-up `run/ls3dvar.sh` links them into `/opt/hrrrcast/net-diffusion/`, where the HRRRCast scripts
look. They are never baked into the image or committed to the repo.

## 8. Preparing data on one machine, cycling on another

Every step skips what already exists, so you can stage on a CPU machine with good network and cycle on
the GPU machine:

```bash
# machine A (network)
for c in stage mrms asos obsdb; do DATA_DIR=./fl DOMAIN=fl_panhandle ./run.sh $c 2026-11-24T11 2026-11-24T18; done
# copy ./fl to machine B, then
SKIP_PREP=1 DATA_DIR=./fl ./run.sh case fl_panhandle_20261124
```

`stage` runs HRRRCast for each hour, so it also needs a GPU. Without one, stage on the GPU machine and
run only `mrms`, `asos` and `obsdb` elsewhere. Run `stage` before `mrms`, `asos` and `obsdb` on the
same folder: they read the grid from a staged hrrr npz.

## 9. Checking inputs before a long run

```bash
DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_cycles check \
    /data/runs/fl_panhandle/config/experiment_<exp>.yaml
```

(the experiment yaml exists after the first `cycle` or `case` call; see [04_cycling.md](04_cycling.md)).
It lists, per hour, `ref:2` when both reference npz are present and `obs:n/m` for the observation types
found, and checks that the GPU is free.
