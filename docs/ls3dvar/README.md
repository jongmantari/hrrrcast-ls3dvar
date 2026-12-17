# LS-3DVar with HRRRCast: documentation

LS-3DVar is a variational data assimilation system that runs inside HRRRCast, Mantari's AI
forecast model of the 3-km HRRR. It assimilates surface stations (ASOS, and optionally Tempest and
Grenade) and MRMS radar reflectivity into a HRRRCast background, then runs HRRRCast forecasts from
the analysis and verifies them. Everything here runs on one NVIDIA GPU, in a Docker container or on an
AWS GPU instance.

These pages go from "run it" down to "how each module works". Read them in order the first time.

| Page | Level | What it covers |
|---|---|---|
| [01_connections.md](01_connections.md) | overview | How `aws/`, `cases/`, `docker/`, `domains/` and `scripts/` connect to `wxldas`: who calls whom, the files in between, how each setting reaches the code |
| [02_quickstart.md](02_quickstart.md) | 0: run it | Requirements, getting the image and weights, running the Florida panhandle case, reading the results |
| [03_inputs.md](03_inputs.md) | 1: inputs | Every input file, how each one is made, the data folder layout, adding a new domain or case |
| [04_cycling.md](04_cycling.md) | 2: cycling | What `run.sh case` / `cycle` actually runs: `run/ls3dvar.sh`, `run_cycles`, the per-cycle steps, every output file, resume, settings |
| [05_repo_reference.md](05_repo_reference.md) | reference | Every file of `docker/`, `cases/`, `domains/`, `scripts/realtime/`, `aws/ls3dvar/`, `docs/`; every setting of the two templates |
| [06_case_fl_big1100km.md](06_case_fl_big1100km.md) | case | The 24 Nov 2026 slides' case (Florida and the Southeast, 387 × 367): the domain, running it from scratch, what to check, the slides' numbers to compare |
| [../../wxldas/docs/run_analysis.md](../../wxldas/docs/run_analysis.md) | 3: analysis | `ls3dvar.cli.run_analysis` step by step: encode, observations and QC, B (blocks, hybrid PCA), solver, outputs |
| [../../wxldas/docs/README.md](../../wxldas/docs/README.md) | 4: modules | The `ls3dvar` package: every module, class and function, and the call graphs |

Other documents:

| File | Topic |
|---|---|
| [../../docker/README.md](../../docker/README.md) | Container settings reference (environment variables) |
| [../../aws/ls3dvar/README.md](../../aws/ls3dvar/README.md) | Running a case on AWS with `aws/ls3dvar/launch.sh` |
| [../subdomain.md](../subdomain.md) | Running HRRRCast on a cropped domain: size rule, halo, measured cost |
| [../../wxldas/ls3dvar/README.md](../../wxldas/ls3dvar/README.md) | The `ls3dvar` package: origin, control vectors, parity tools |

## The system in one picture

```
            stage (HRRR + GFS)   mrms (radar)   asos (stations)
                    |                 |               |
                    v                 v               v
        reference/hrrr_ana/     mrms/<domain>/    ioda/asos/<domain>/
                    |                 |               |
                    |                 |        obsdb (per-cycle obs files)
                    |                 |               |
                    v                 v               v
   for each hour H:  background (HRRRCast F01) --> analysis (LS-3DVar) --> forecasts F01..F03
                         ^                                |                       |
                         +-------- next hour's background +                       v
                                                                      verification vs stations
                                                                      and vs the HRRR analysis
```

## Words used throughout

| Term | Meaning |
|---|---|
| Domain | A cropped HRRR region, e.g. `fl_panhandle` (267 x 247 cells of 3 km). Defined in `domains/<name>.env` |
| Case | A named run preset: domain, period, hold-out, leads. Defined in `cases/<name>.env` |
| Cycle | One analysis hour `H`, written `YYYYMMDDTHHZ` (e.g. `20261124T12Z`) |
| Reference | HRRR analysis at each hour, converted to HRRRCast input (`hrrr_*.npz`) plus GFS forcing (`gfs_*.npz`). Used to start the first background and as "truth" in verification |
| Background (bg, $`\mathbf x_b`$) | The 1-h HRRRCast forecast valid at `H`: from the reference at `H-1` for the first cycle, from the previous analysis after that |
| Analysis (an, $`\mathbf x_a`$) | The background corrected by the observations at `H` |
| Latent state (z) | HRRRCast's internal state: 256 channels on a grid 8 times coarser than the model grid |
| Blocks | Analysis increments on six surface fields directly on the model grid (`CONTROL=blocks`) |
| Hybrid | Blocks plus a latent increment through HRRRCast's decoder (`CONTROL=pca`) |
| Hold-out | Stations never assimilated (e.g. `HOLDOUT=0/5`: one in five), used only to score the analysis |
| IODA | The JEDI observation file format (NetCDF4 groups `MetaData`, `ObsValue`, ...) |
