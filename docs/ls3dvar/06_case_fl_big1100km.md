# 06. Case: Florida and the Southeast, 24 November 2026 (`fl_big1100km`)

This is the case of the slides *LS-3DVar with HRRRCast: Florida case, 24 Nov 2026*: four hourly
cycles, 12 to 15 UTC, on a 387 × 367 HRRR subdomain (about 1,160 × 1,100 km), surface blocks only,
one station in five held out for scoring. This page reruns it from an empty data folder and says what
to check at each step.

The slides called the domain `fl_big`. Its domain file was lost with the old data folder; the one
here was rebuilt from the slides (section 1) and reproduces the same grid.

## 1. The domain

`domains/fl_big1100km.env`:

```bash
SUB_BBOX=32.9,-88.6,28.4,-84.0
SUB_HALO=100
DOMAIN_NAME=fl_big1100km
ASOS_NETWORKS="FL_ASOS AL_ASOS GA_ASOS MS_ASOS"
```

It is the `fl_panhandle` region (same `SUB_BBOX`) with a 100-cell halo instead of 40. The cropper
(`src/crop_domain.py`, called by `run_cycle.sh`) takes every HRRR cell inside the box, adds the halo on
each side and rounds up to a size the model accepts (rows mod 8 = 3, columns mod 8 = 7):

| Domain | Halo | Grid (rows × columns) | Placement in the HRRR grid | Latitude | Longitude | Size |
|---|---|---|---|---|---|---|
| `fl_panhandle` | 40 cells (120 km) | 267 × 247 | rows 126 to 392, columns 1138 to 1384 | 26.68 to 34.53 | −90.36 to −81.76 | 801 × 741 km |
| `fl_big1100km` | 100 cells (300 km) | 387 × 367 | rows 66 to 452, columns 1078 to 1444 | 24.86 to 36.26 | −92.25 to −79.48 | 1,161 × 1,101 km |

So the panhandle domain sits in the middle of this one, with 60 extra cells (180 km) on every side. The
domain runs from the Mississippi delta to the Georgia and South Carolina coast and from Miami to north
Georgia and Alabama; the east edge crosses the Florida peninsula, so the Atlantic coast south of about
29° N is outside it.

How it was rebuilt: the domain outline on slide 4 was matched against every 387 × 367 box of the HRRR
grid; the best match is the box above, and the slide's 387 × 367 equals the panhandle's 267 × 247 plus
2 × 60 cells. Slide 4 shows stations in Mississippi (Greenville, Vicksburg, Jackson) and none in
Louisiana or South Carolina, hence the four networks.

## 2. The case

`cases/fl_big1100km_20261124.env`:

```bash
DOMAIN=fl_big1100km
START=2026-11-24T12
END=2026-11-24T15
HOLDOUT=0/5
LEADS=[1, 2, 3]
VERIFY=true
CONTROL=blocks
```

**GPU memory.** Both controls run on the 16 GB laptop GPU. The hybrid (`CONTROL=pca`) differentiates
the HRRRCast decoder on the full 392 x 368 padded grid in every solver step. Without gradient
checkpointing that does not fit in 16 GB (the analysis stops with `out of GPU memory differentiating the
decoder`); with it (`decoder_recompute`, on by default for `pca`) it fits, with a GPU memory peak of
11.4 to 11.6 GB, at about 2.3 s per iteration instead of about 0.1 s. Section 6 compares the two controls.

The same settings as the slides: blocks control (slide 3: "Results in this talk use the surface blocks
only"), one station in five held out (slide 4: 209 assimilated, 50 held out at 13 UTC), forecasts of 1
to 3 hours. Everything else comes from `run/config/analysis.template.yaml`, the same as for the
panhandle case. Any setting can be overridden on the command line, e.g. `CONTROL=pca` for the hybrid.

## 3. Run it

With Docker, from the bundle folder (an empty data folder; the case stages its own inputs):

```bash
cd ~/wxdas_build/wxdas                     # or wherever the bundle is
mkdir -p ~/ls3dvar-fl-big
DATA_DIR=~/ls3dvar-fl-big ./run.sh check
DATA_DIR=~/ls3dvar-fl-big ./run.sh case fl_big1100km_20261124
```

In your own environment, from a checkout ([02_quickstart.md](02_quickstart.md#7-running-without-docker)):

```bash
DATA=~/ls3dvar-fl-big run/ls3dvar.sh check
DATA=~/ls3dvar-fl-big run/ls3dvar.sh case fl_big1100km_20261124
```

The experiment is called `fl_big1100km_20261124_blocks`. To keep it running after you close the
terminal, start it with `nohup ... > ~/ls3dvar-fl-big/case.log 2>&1 &` and follow it with
`tail -f ~/ls3dvar-fl-big/case.log`.

**Time and disk.** Slide 16 measured 8.8 minutes to stage one hour of HRRR and GFS on the laptop. The
case needs eight reference hours (11 UTC, the first background, to 18 UTC, the last 3-hour forecast),
so staging takes about 70 minutes. The ASOS download covers four networks and reaches back to
November: about 50 minutes on 17 Dec 2026 (FL 14, AL 9, GA 19, MS 10 minutes). A few `FAIL ... 429`
lines are normal: the IEM server limits request rates, and the station-month is fetched on the next
sync. The mirror is shared by all domains, so if another case already synced these months into the same
data folder, add `ASOS_SKIP_SYNC=1` to skip the download. Then each cycle takes about 9 minutes
(measured 17 Dec 2026: background 0.6 minutes, analysis 2.2, two 3-hour forecasts 2.9 each,
verification 0.6). In all, about 2 to 3 hours the first time; a rerun with
`SKIP_PREP=1` skips the staging. Disk: about 25 GB is a safe estimate (the panhandle case
used about 12 GB, and this grid is 2.2 times larger).

## 4. Follow the run

The run announces each of its five stages with a `################ [k/5 name]` line saying what it
does, for which hours and where the files go; the steps are the same as for any case
([04_cycling.md](04_cycling.md)). What is particular to this domain:

| Stage | Look for | Where |
|---|---|---|
| Settings | `[case] fl_big1100km_20261124  domain=fl_big1100km  2026-11-24T12 .. 2026-11-24T15  control=blocks` | console |
| `[1/5 reference]` | `--- reference hour 1/8  20261124T11Z` to `8/8  20261124T18Z`, each ending in `model_input=(1, 387, 367, 140)`. These eight hours are inputs, not cycles: 11 UTC is the first background, 12 to 15 UTC the cycles' forcing and scoring, 16 to 18 UTC the scoring of the forecasts. Another size means the domain file differs | console; `runs/fl_big1100km/reference/hrrr_ana/` |
| `[2/5 radar]` | `target grid (387, 367) ... lat 24.86..36.26  lon -92.25..-79.48` | console; `mrms/fl_big1100km/` |
| `[3/5 stations]` | `[asos] IEM sync: --months N (back to 2026-11)`, then `Month range: 2026/11 - ...` for FL, AL, GA and MS (skipped with `ASOS_SKIP_SYNC=1`); then one IODA file per hour | console; `wxbox/datasets/iem-asos/`, `ioda/asos/fl_big1100km/` |
| `[4/5 obs database]` | one block per hour, `asos ... stations=N` | console; `obsdb/fl_big1100km/asos/<cycle>/` |
| `[5/5 cycling]` | `cycle 1/4  20261124T12Z` to `cycle 4/4  20261124T15Z`, each with `[1/4 background]` (cold start at 12 UTC, cycled after), `[2/4 analysis]`, `[3/4 forecasts]`, `[4/4 verification]` | console; `experiments/fl_big1100km/fl_big1100km_20261124_blocks/run.log` |
| Analysis | about 200 stations assimilated and 45 to 50 held out per variable; about 34,000 REFC superobs; 30 to 35 iterations | `<cycle>/analysis.log` |
| Results | the observation table (O-B and O-A by QC status), then the two verification tables (all stations, held-out stations) | end of `run.log` |

All paths are inside the data folder. To print the summary tables again:

```bash
DATA_DIR=~/ls3dvar-fl-big ./run.sh python -m ls3dvar.cli.run_cycles results \
    /data/runs/fl_big1100km/config/experiment_fl_big1100km_20261124_blocks.yaml
```

(In your own environment: `python -m ls3dvar.cli.run_cycles results
~/ls3dvar-fl-big/runs/fl_big1100km/config/experiment_fl_big1100km_20261124_blocks.yaml`.)

## 5. Observation diagnostics: O-B and O-A with QC and hold-out

Every analysis writes two kinds of diagnostics into its cycle folder:

- `obsdiag_asos_obs_<cycle>.nc4`: the cycle's input observation file
  (`obsdb/fl_big1100km/asos/<cycle>/asos_obs_<cycle>.nc4`) in its own layout, the same `Location`
  dimension, groups, variables and attributes, plus the groups `hofx0` = $`H(\mathbf x_b)`$, `hofx1` =
  $`H(\mathbf x_a)`$, `ombg` (O-B), `oman` (O-A), `EffectiveError` and `EffectiveQC`, with one variable
  per observed quantity (`airTemperatureAt2M`, `dewPointTemperatureAt2M`, `windEastwardAt10M`,
  `windNorthwardAt10M`, `stationPressure`). Location `i` of the diagnostics is location `i` of the input,
  as in JEDI's output files. Locations the analysis did not use keep the fill value, with `EffectiveQC`
  6 (missing in the file) or 7 (not used: range check, time window, thinning or outside the domain).
- `obs_diag_<cycle>.csv` (and `.nc`): the same information as one row per report that reached the
  analysis, with the input file and location index in `sourceFile` and `locationIndex`.

At the end of the run (and again with `run_cycles results`) the csv files are combined in the
experiment folder:

| File | Contents |
|---|---|
| `obs_diag_all.csv` | every report of every cycle: `cycle`, `status`, station, variable, position, `ObsValue`, `ObsError`, `EffectiveError`, `hofx0` = $`H(\mathbf x_b)`$, `hofx1` = $`H(\mathbf x_a)`$, `ombg` (O-B), `oman` (O-A), `EffectiveQC`, `qcReason` |
| `obs_diag_summary.csv` | per cycle, variable and status: `n`, mean and rms of O-B and of O-A |

`status` spells out `EffectiveQC`: `assimilated` (0), `held_out` (1: never assimilated, kept for
scoring), `rejected_blacklist` (2), `rejected_network` (3), `rejected_buddy` (4) and
`rejected_innovation` (5: the background check); `qcReason` gives the detail of a rejection. Codes 6
and 7 occur only in the files in the input layout. Held-out
and rejected reports have O-B and O-A too, computed with the same operators as the assimilated ones, so
the held-out rows are the independent check of the analysis: their O-A should be smaller than their
O-B, but by less than for the assimilated rows. The same table over all cycles is printed at the end of
`run.log`. For an experiment run before this was added: `run_cycles results <experiment folder>`
writes both files.

## 6. Hybrid control: the same case with `CONTROL=pca`

```bash
DATA_DIR=~/fresh_fl SKIP_PREP=1 CONTROL=pca EXP_NAME=fl_big1100km_20261124_pca ./run.sh case fl_big1100km_20261124
```

Same inputs, observations and hold-out as the blocks run; the analysis adds the latent part (65 channel
EOFs, L = 1 latent cell, about 24 km, σ_b = 5) to the same six blocks. Measured on the laptop, 17 Dec
2026:

| | Blocks | Hybrid |
|---|---|---|
| Analysis per cycle | 2.2 min (solve about 4 s) | 3.7 min (solve about 80 s, 33 to 35 iterations) |
| Cycle | about 9 min | about 10.5 min |
| GPU memory peak (analysis) | | 11.4 to 11.6 GB of 16 GB |
| Latent increment rms, cycles 1 to 4 | 0 | 0.11, 0.18, 0.33, 0.42 |
| Held-out T2M O-A, cycles 1 to 4 (K) | 0.83, 1.11, 1.53, 1.64 | 0.82, 1.08, 1.45, 1.58 |
| T2M O-F rms at 15 UTC, forecast leads 1, 2, 3 h (K) | 2.36, 2.66, 2.47 | 2.21, 2.52, 2.37 |
| Held-out D2M, PS, U10, V10 O-A, each cycle | (reference) | within 2% of blocks (PS at 14 UTC 1.9% lower, the rest within 0.5%) |

The latent part improves T2M in every cycle, and the gain carries into the forecasts; the other
variables are the same as with blocks only. TMP850, which only the latent part can change, moves by less
than 0.1%. With these settings the blocks fit most of the surface observations, and the latent increment
stays small (it grows as the cycles go on). Larger σ_b or L, or the latent part without blocks, would
show what the decoder's coupling between variables and levels adds.

