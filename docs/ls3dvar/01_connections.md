# 01. How the repository level connects to wxldas

The top-level folders (`aws/`, `cases/`, `docker/`, `domains/`, `run/`, `scripts/`, plus HRRRCast-live's
`run_cycle.sh` and `src/`) prepare and launch a run; `wxldas/ls3dvar` does the data assimilation. They
meet in three places only:

1. **One command.** The runner, `run/ls3dvar.sh`, starts `python -m ls3dvar.cli.run_cycles run <experiment yaml>`.
   Everything before it is staging; everything after it is wxldas.
2. **Files under `/data`.** The staging scripts write the reference states, radar and station
   observations; wxldas reads them. Neither side imports the other's code.
3. **Two settings files.** The runner fills `run/config/*.template.yaml` from environment variables
   (case, domain, your overrides); wxldas reads the result.

wxldas also uses two things from HRRRCast-live itself: `src/resnet.py` (the model's custom Keras layers)
and the weights (`/models`, linked to `net-diffusion/`).

## What the analysis options are

The package is named for latent-space 3DVar, but only two of its three control choices work in the latent
space. All three cycle with the HRRRCast forecast model; they differ in what the minimization changes.

| `CONTROL` (`BLOCKS`) | What the solver changes | In plain terms |
|---|---|---|
| `blocks` (default) | six surface fields of the model state (T2M, D2M, PRES, U10, V10, REFC), each a smooth Gaussian-correlated increment; the latent state stays at the background | a univariate surface 3DVar in model state space; nothing links the variables or reaches other levels (TMP850 does not change) |
| `pca` | the same six blocks plus a latent increment (65 channel EOFs on the 1/8-resolution grid) that the decoder turns into an increment of every channel | a hybrid: latent-space 3DVar plus the surface blocks |
| `pca` with `BLOCKS=none` | the latent increment only | latent-space 3DVar alone |

The November 2026 results (the 24 Nov slides, page 06) used `blocks`.

## Who calls whom

Solid arrows run a program; dotted arrows pass settings.

```mermaid
flowchart TB
  subgraph host["Your machine or the EC2 instance"]
    launch["aws/ls3dvar/launch.sh<br/>(your laptop: starts an EC2 instance)"]
    ud["aws/ls3dvar/user_data.body.sh<br/>(on the instance at boot)"]
    runsh["run.sh<br/>(docker/run.sh, copied to the bundle)"]
    you(["you, with Docker:<br/>./run.sh case NAME"])
    you2(["you, own environment:<br/>run/ls3dvar.sh case NAME"])
  end
  subgraph repo["Repository level (/opt/hrrrcast in the container, or your checkout)"]
    ep["run/ls3dvar.sh"]
    cases["cases/NAME.env"]
    domains["domains/DOMAIN.env"]
    tmpl["run/config/*.template.yaml"]
    stage["scripts/realtime/stage_reference.sh<br/>run_cycle.sh, src/*.py"]
    mrms["scripts/realtime/mrms_stage.py"]
    asos["scripts/realtime/sync_iem_asos.py<br/>scripts/realtime/iem/iem_to_ioda.py"]
    obsdb["scripts/realtime/build_obsdb_cycles.py"]
  end
  subgraph wx["wxldas (wxldas/ in the same tree)"]
    rc["ls3dvar.cli.run_cycles"]
    steps["one process per step:<br/>make_forecast_background, large_scale_blend,<br/>run_analysis, verify_state"]
  end
  launch --> ud --> runsh
  you --> runsh
  runsh -->|docker run| ep
  you2 --> ep
  cases -.->|DOMAIN, START, END, HOLDOUT, LEADS, VERIFY| ep
  domains -.->|SUB_BBOX, SUB_HALO, ASOS_NETWORKS| ep
  ep -->|stage| stage
  ep -->|mrms| mrms
  ep -->|asos| asos
  ep -->|obsdb| obsdb
  tmpl -.->|rendered with the settings| ep
  ep -->|"cycle: python -m"| rc
  rc --> steps
```

| Step | Program | What it does | Docs |
|---|---|---|---|
| Launch on AWS | `aws/ls3dvar/launch.sh` | Starts a GPU instance whose boot script downloads the bundle, loads the image and runs `run.sh case ...`; results go to S3 | [aws/ls3dvar/README.md](../../aws/ls3dvar/README.md) |
| Start the container | `docker/run.sh` | `docker run` with the GPU, `/data`, `/models` and the settings you set in the environment; skipped when you run in your own environment | [05_repo_reference.md](05_repo_reference.md#2-docker) |
| Settings | `run/ls3dvar.sh` | Reads the case, then the domain file, then fills the two templates; the same script in the container and outside it | [05_repo_reference.md](05_repo_reference.md#11-ls3dvarsh) |
| Staging | `scripts/realtime/*`, `run_cycle.sh`, `src/*.py` | HRRR and GFS reference, MRMS radar, ASOS stations to IODA, per-cycle observation folders | [03_inputs.md](03_inputs.md) |
| Cycling | `ls3dvar.cli.run_cycles` | Background, analysis, forecasts and verification for every hour, each step a separate process | [wxldas/docs/cli.md](../../wxldas/docs/cli.md#run_cycles) |
| One analysis | `ls3dvar.cli.run_analysis` | Encode the background, read and check the observations, minimize, write the analysis | [wxldas/docs/run_analysis.md](../../wxldas/docs/run_analysis.md) |

The steps `run_cycles` launches are listed in `ls3dvar.workflow.core.MODULES` (`code: ls3dvar` in the
experiment file).

## The files in between

Every arrow into wxldas is a file under the data folder (`/data` in the container, `DATA` in your own
environment). Left: the program that
writes it; right: the wxldas modules that read it.

```mermaid
flowchart LR
  subgraph writers["Repository level writes"]
    w1["stage_reference.sh"]
    w2["mrms_stage.py"]
    w3["iem_to_ioda.py"]
    w4["build_obsdb_cycles.py"]
    w5["run/ls3dvar.sh (templates)"]
  end
  subgraph files["/data"]
    f1[("runs/DOMAIN/reference/hrrr_ana/<br/>CYCLE/hrrr_*.npz, gfs_*.npz")]
    f2[("mrms/DOMAIN/CYCLE/mrms_*.npz")]
    f3[("ioda/asos/DOMAIN/*.nc4")]
    f4[("obsdb/DOMAIN/TYPE/CYCLE/*.nc4")]
    f5[("runs/DOMAIN/config/<br/>experiment_EXP.yaml, analysis_EXP.yaml")]
  end
  subgraph readers["wxldas reads"]
    r1["run_cycles"]
    r2["make_forecast_background"]
    r3["run_analysis"]
    r4["verify_state"]
  end
  w1 --> f1
  w2 --> f2
  w3 --> f3 --> w4 --> f4
  w5 --> f5
  f1 --> r2
  f1 --> r3
  f1 --> r4
  f2 --> r3
  f4 --> r3
  f4 --> r4
  f5 --> r1
```

| File | Written by | Read by | What for |
|---|---|---|---|
| `runs/DOMAIN/reference/hrrr_ana/CYCLE/hrrr_*.npz` | `stage_reference.sh` (HRRR analysis cropped to the domain, via `run_cycle.sh` and `src/*.py`) | `make_forecast_background` (the first background), `run_analysis --truth-npz`, `verify_state` (reference) | Start of the cycling and gridded verification |
| `runs/DOMAIN/reference/hrrr_ana/CYCLE/gfs_*.npz` | `stage_reference.sh` | `run_analysis` (`gfs_npz`: the model's GFS forcing channels), `make_forecast_background` | Boundary forcing |
| `mrms/DOMAIN/CYCLE/mrms_*.npz` | `mrms_stage.py` | `run_analysis` (`ls3dvar.refc_source`) | REFC pseudo-observations |
| `ioda/asos/DOMAIN/*.nc4` | `iem_to_ioda.py` | `build_obsdb_cycles.py` (not wxldas) | Station reports per hour |
| `obsdb/DOMAIN/TYPE/CYCLE/*.nc4` | `build_obsdb_cycles.py` | `run_analysis` (`observations.providers`, set per cycle by `run_cycles`), `verify_state` | The observations of each cycle |
| `runs/DOMAIN/config/experiment_EXP.yaml` | `run/ls3dvar.sh` from `run/config/experiment.template.yaml` | `run_cycles` | Period, paths, leads, verification |
| `runs/DOMAIN/config/analysis_EXP.yaml` | `run/ls3dvar.sh` from `run/config/analysis.template.yaml` | `run_cycles`, which writes `<exp>/<cycle>/config.yaml` from it for `run_analysis` | The analysis settings |
| `/models/model.keras`, `normalize-stats.nc` | mounted from the bundle's `models/` | every wxldas module that loads the model or normalizes channels | Weights and channel statistics |

What wxldas writes (experiments, analyses, forecasts, verification tables) is listed in
[04_cycling.md](04_cycling.md).

## How a setting gets from the command line into wxldas

Settings travel as environment variables until `run/ls3dvar.sh` writes them into the two YAML files; from
there on, wxldas reads only the YAML. A variable you set on the command line overrides the case file;
the case's `DOMAIN` always wins over the environment.

| Variable | Where it is set | YAML key it fills | Read by |
|---|---|---|---|
| `DOMAIN` | case file | the `/data` paths (`reference_dir`, `obsdb_root`, `refc_source.dir`, `output_dir`) | `run_cycles`, `run_analysis` |
| `START`, `END` | case file, or the `cycle START END` arguments | `experiment.start`, `experiment.end` | `run_cycles` |
| `EXP_NAME` | command line (default `CASE_CONTROL`) | `experiment.name` | `run_cycles` |
| `CONTROL` | command line (default `blocks`) | `ls3dvar.control_vector` (`blocks` or `pca`) | `run_analysis` |
| `BLOCKS` | command line (default `default`) | `ls3dvar.blocks` emptied when `none` (latent only, `CONTROL=pca`) | `run_analysis` |
| `REFC_BOUND`, `CLIP_FLOOR` | command line (defaults `off`, `true`) | `ls3dvar.constraints`, `ls3dvar.pseudo_obs.clip_floor` | `run_analysis` |
| `OBS_ERRORS`, `BLOCK_SIGMAS`, `REFC_ERR` | command line (default: the template) | `observation_errors`, `ls3dvar.blocks[].sigma`, `ls3dvar.pseudo_obs.channels[REFC].error`, edited in the rendered config (`tune` in `run/ls3dvar.sh`) | `run_analysis` |
| `BIAS_CORR`, `BIAS_VARS`, `BIAS_MEMORY` | command line (defaults `off`, `t2m`, `0.5`) | `ls3dvar.bias_correction.enabled`, `.variables`, `.memory` | `run_analysis` (`correct_background_bias`) |
| `SIGMA_B`, `NMODES`, `CORR_LENGTH`, `EOF_FILE`, `EOF_SAVE`, `LATENT_SEA_WEIGHT`, `LATENT_TAPER` | command line (defaults in `run/ls3dvar.sh`) | `ls3dvar.sigma_b`, `nmodes`, `corr_length`, `eof_file`, `eof_save`, `latent_sea_weight`, `latent_taper` | `run_analysis` (`analysis.bmatrix`) |
| `HOLDOUT` | case file | `observations.holdout_stations` (experiment) and `ls3dvar.holdout_stations` (analysis) | `run_cycles`, `run_analysis`, `verify_state` |
| `LEADS` | case file | `forecast.leads` | `run_cycles` (forecasts, verification) |
| `VERIFY` | case file | `verification.enabled` | `run_cycles` |
| `OBS_TYPES` | worked out by `run/ls3dvar.sh` (sub-folders of `obsdb/DOMAIN`) | `observations.types` | `run_cycles` (one provider per type and cycle) |
| `MODELS` | `run.sh` mount (`/models`) | `model_path`, `normalize_stats_nc` | `run_analysis` (`make_forecast_background` uses `ls3dvar.paths.MODEL_PATH`, the same file through the `net-diffusion/` link) |
| `SUB_BBOX`, `SUB_HALO`, `ASOS_NETWORKS` | domain file ([05_repo_reference.md](05_repo_reference.md#4-domains)) | none: used by the staging scripts only | |

Everything else in the two templates is fixed there (blocks, observation errors, QC, minimizer
settings): change it in `run/config/` and it applies to every run. Their keys are listed in
[05_repo_reference.md](05_repo_reference.md).

## What wxldas takes from HRRRCast-live

| What | Where | Used by |
|---|---|---|
| `src/resnet.py` | `ls3dvar.paths.add_hrrrcast_src()` puts `<repo>` and `<repo>/src` on `sys.path` (`HRRRCAST_REPO=/opt/hrrrcast` in the image) | `run_analysis`, `make_forecast_background` and the tests, to load the Keras model's custom layers |
| `net-diffusion/model.keras`, `normalize-stats.nc` | `ls3dvar.paths.MODEL_PATH`; `run/ls3dvar.sh` links `$MODELS/*` (the container's `/models`) into `net-diffusion/` (`run_cycle.sh` reads them there too) | every module that loads the model; `hrrrcast.channels.ChannelStats` |
| The input layout and time features | copied into `ls3dvar.hrrrcast.time_features` and `analysis_input` from `src/fcst.py` | building the 329-channel model input |

The package itself is found through `PYTHONPATH=<repo>/wxldas:<repo>`: the Dockerfile sets it in the image,
and `run/ls3dvar.sh` adds it when you run in your own environment. To run a single wxldas module by hand
outside the runner, set the same two paths and `HRRRCAST_REPO` to your checkout (see
[wxldas/docs/tools_tests.md](../../wxldas/docs/tools_tests.md#tests)).

## Docker or your own environment

`run/ls3dvar.sh`, the templates, the case and domain files and wxldas are the same either way; only the
outer layer differs. With Docker, `run.sh` provides the environment (the image) and mounts the data
folder at `/data` and the weights at `/models`. In your own environment, a conda environment provides the
packages and `DATA` and `MODELS` point at your folders. How to set that up:
[02_quickstart.md](02_quickstart.md#7-running-without-docker).
