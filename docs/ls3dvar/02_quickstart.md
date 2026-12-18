# 02. Quick start: run the Florida panhandle case from scratch

This page gets you from an empty machine to a finished LS-3DVar experiment. It uses the container;
the same runner also works in your own conda environment, on a laptop or on an instance you manage
yourself (section 7). The run commands in steps 4 to 6 were tested on 2026-12-11/12 on
the laptop listed below.

## 1. What you need

| | |
|---|---|
| CPU / OS | x86_64 Linux, or Windows with WSL2 (ARM / Graviton does not work) |
| GPU | NVIDIA, 16 GB or more. Tested: RTX PRO 4000 Blackwell 16 GB (laptop), A10G 24 GB (AWS g5) |
| Driver | NVIDIA 535 or newer (CUDA 12) |
| Software | Docker with the Compose plugin, and the NVIDIA Container Toolkit (`nvidia-ctk`) |
| Network | Only for new data: NOAA open-data S3 (HRRR, GFS, MRMS) and `mesonet.agron.iastate.edu` (ASOS). No credentials. The bundled example reruns offline |
| Disk | About 17 GB for the image, plus 1 to 2 GB per domain-day of cycling |

**WSL2:** install the Docker engine inside WSL and the NVIDIA Container Toolkit, and don't install a
Linux NVIDIA driver (the Windows driver provides it). If WSL doesn't run systemd, Docker stops when
WSL restarts; start it again with `sudo service docker start`. The error
`failed to connect to the docker API at unix:///var/run/docker.sock` means the daemon isn't running.

**AWS:** skip this page's setup and use `aws/ls3dvar/launch.sh`
([../../aws/ls3dvar/README.md](../../aws/ls3dvar/README.md)). It does steps 2 to 5 on a g5 instance.

Check that Docker sees the GPU:

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L
```

## 2. Get the bundle (image, weights, example data)

The bundle is one tar in S3. With the AWS CLI signed in through SSO (no access keys):

```bash
aws sso login --profile mantari
aws s3 cp s3://mantari-cast1/wxdas_df24c0f.tar . --profile mantari
tar xf wxdas_df24c0f.tar && cd wxdas
sha256sum -c SHA256SUMS
docker load < hrrrcast-ls3dvar_df24c0f.tar.gz          # about 5 GB compressed, 17 GB loaded
```

You now have:

```
wxdas/
  run.sh                              wrapper around docker run (GPU, mounts, your user id, settings)
  hrrrcast-ls3dvar_df24c0f.tar.gz     the image (already loaded)
  models/net-diffusion/               HRRRCast weights: model.keras, normalize-stats.nc
  source/                             source snapshot of the image
  ls3dvar-fl/                         example data folder, Florida panhandle, 2026-11-24 staged
  ls3dvar-socal/                      example data folder, Southern California, 2026-11-24 staged
```

The weights are never inside the image; `run.sh` mounts `models/net-diffusion` read-only.

## 3. Use the current code

The image in the bundle was built from commit `df24c0f` (blocks only). The current branch
`feature/ls3dvar` adds the hybrid PCA analysis and the case presets. Until the image is rebuilt, mount
the current source over the image's copy:

```bash
git clone git@github.com:<org>/hrrrcast-ls3dvar.git ~/merge/hrrrcast-ls3dvar    # SSH remote, no tokens
cd ~/merge/hrrrcast-ls3dvar && git checkout feature/ls3dvar

cd ~/wxdas
S=~/merge/hrrrcast-ls3dvar
cp $S/docker/run.sh ./run.sh            # the newer wrapper passes CONTROL, SIGMA_B, ... to the container
export DOCKER_ARGS="-v $S/wxldas:/opt/hrrrcast/wxldas -v $S/run:/opt/hrrrcast/run -v $S/docker:/opt/hrrrcast/docker -v $S/cases:/opt/hrrrcast/cases"
```

`DOCKER_ARGS` lasts for the shell session. Set it again in a new terminal. To build an image from the
current source instead: `cd $S && docker compose -f docker/compose.yaml build` (about 15 minutes the
first time, needs network).

## 4. Check the setup

```bash
DATA_DIR=./ls3dvar-fl ./run.sh check
```

Expected lines (versions may differ):

```
domain=socal bbox=... control=blocks
NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU, 16303 MiB, ...
tf 2.15.0 gpus [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
ok ls3dvar
...
bmatrix: blocks + pca (hybrid) | CONTROL = blocks
ok wgrib2
ok /models/model.keras
ok /models/normalize-stats.nc
ok run_cycles
```

Any line starting with `!!` is a problem. `bmatrix: blocks only` means the source mount from step 3 is
missing.

## 5. Run the Florida panhandle case

The case `fl_panhandle_20261124` is the Florida panhandle domain, 2026-11-24 12Z to 15Z (4 cycles),
one in five stations held out for scoring, forecasts to 3 h.

```bash
cd ~/wxdas
DATA_DIR=./ls3dvar-fl ./run.sh cases                                  # list the presets

# blocks: a surface 3DVar in model state space (no latent; page 01, What the analysis options are)
ASOS_SKIP_SYNC=1 SKIP_PREP=1 DATA_DIR=./ls3dvar-fl ./run.sh case fl_panhandle_20261124

# hybrid: latent-space 3DVar (PCA B) plus the same surface blocks
ASOS_SKIP_SYNC=1 SKIP_PREP=1 CONTROL=pca DATA_DIR=./ls3dvar-fl ./run.sh case fl_panhandle_20261124
```

- `SKIP_PREP=1` reuses the inputs already staged in `ls3dvar-fl` (HRRR/GFS, MRMS, ASOS through 18Z).
  Leave it out on a fresh data folder or a new date: the run then downloads and prepares everything
  first (see [03_inputs.md](03_inputs.md)). Preparation is the slow part: about 8 to 11 minutes per
  hour for HRRR/GFS on the laptop, and 20 to 40 minutes for the first ASOS sync of a month.
- `ASOS_SKIP_SYNC=1` skips refreshing the IEM station mirror. It only matters when `SKIP_PREP` is off.
- The experiment is named `<case>_<control>` (here `fl_panhandle_20261124_blocks` and `..._pca`). Set
  `EXP_NAME=...` to choose another name. Use a new name for each variant: rerunning an existing name
  resumes it (see [04_cycling.md](04_cycling.md#5-resume)).

**One cycle only:** override the period.

```bash
START=2026-11-24T12 END=2026-11-24T12 ASOS_SKIP_SYNC=1 SKIP_PREP=1 EXP_NAME=fl_1cyc \
  DATA_DIR=./ls3dvar-fl ./run.sh case fl_panhandle_20261124
```

Add `LEADS="[1]"` to forecast 1 h only, or `VERIFY=false` to skip forecasts and verification.

**Time** (laptop, per cycle, inputs staged): background 2 min, analysis 2.5 min (of which the solve
is about 30 s; the rest is loading the model and observations), forecasts from the analysis and from
the background about 2.5 to 4 min each, verification under 1 min. The 4-cycle case takes 45 to 60
minutes.

## 6. Read the results

Everything goes under the data folder:

```
ls3dvar-fl/experiments/fl_panhandle/fl_panhandle_20261124_blocks/
  run.log                      the console output (foreground and --detach runs alike)
  verification.csv             every station and every reference score, one row per state/variable/lead/cycle
  verification_heldout.csv     the same, held-out stations only
  obs_diag_all.csv             every observation of every cycle: O-B, O-A, QC status (assimilated,
                               held_out, rejected_*); obs_diag_summary.csv has the counts and rms
  20261124T12Z/ ... 20261124T15Z/   one folder per cycle (files listed in 04_cycling.md)
```

The end of `run.log` has two summary tables, all stations and held-out stations only. For example (blocks):

```
T2M
lead    obs bg    obs an   impr%      ref bg    ref an   impr%
   0     1.700     1.543   +9.25       1.006     0.910   +9.59
   1     2.294     2.149   +6.31       1.453     1.386   +4.62
```

| Column | Meaning |
|---|---|
| `lead` | Hours after the analysis (0 = the analysis itself) |
| `obs bg` / `obs an` | RMS of (model minus observation) at the stations: the background or the analysis at lead 0, and the forecasts started from each at leads 1 to 3 |
| `ref bg` / `ref an` | RMS difference from the HRRR analysis over the whole domain |
| `impr%` | `100 * (bg - an) / bg`: positive means DA helped |

To print the tables again: `DATA_DIR=./ls3dvar-fl ./run.sh python -m ls3dvar.cli.run_cycles results
/data/runs/fl_panhandle/config/experiment_fl_panhandle_20261124_blocks.yaml`.

**Comparing two experiments:** after the first cycle each experiment cycles its own analyses, so
their backgrounds differ. Compare the `obs an` (or `ref an`) columns of the two runs, not their
`impr%` columns.

**The slides' case:** the 24 Nov 2026 slides used a larger domain around the same region,
`fl_big1100km` (387 x 367). [06_case_fl_big1100km.md](06_case_fl_big1100km.md) reruns it and lists the
slides' numbers to compare.

## 7. Running without Docker

Everything the container runs is in the repository: `run/ls3dvar.sh` (the runner) reads `cases/` and
`domains/`, fills `run/config/*.template.yaml`, stages the inputs with `scripts/realtime/` and starts
`ls3dvar.cli.run_cycles`. Docker only provides the environment and the mounts, so with your own
environment you run the same script from a checkout:

```bash
git clone git@github.com:jongmantari/hrrrcast-ls3dvar.git && cd hrrrcast-ls3dvar
git checkout feature/ls3dvar

# the image's environment: conda lock (exact) or its source file (resolves again)
micromamba create -n hrrrcast -f aws/conda-linux-64.lock        # or: conda env create -n hrrrcast -f aws/environment.aws.yaml
conda activate hrrrcast
pip install requests boto3 pyyaml netCDF4 pandas xarray numcodecs   # only if missing (the image does the same)

# weights: model.keras and normalize-stats.nc into net-diffusion/ (from the bundle's models/ folder)
cp /path/to/wxdas/models/net-diffusion/* net-diffusion/

DATA=~/ls3dvar-data run/ls3dvar.sh check
DATA=~/ls3dvar-data run/ls3dvar.sh case fl_panhandle_20261124
DATA=~/ls3dvar-data CONTROL=pca run/ls3dvar.sh case fl_panhandle_20261124
```

What changes compared with the container:

| | Container | Own environment |
|---|---|---|
| Start | `DATA_DIR=... ./run.sh case NAME` | `DATA=... run/ls3dvar.sh case NAME` |
| Data folder | `DATA_DIR` on the host, `/data` inside | `DATA` (required: the default `/data` usually isn't writable) |
| Weights | the bundle's `models/`, mounted at `/models` | `MODELS` (default `<repo>/net-diffusion`) |
| Code | the image's copy, or a mount with `DOCKER_ARGS` | your checkout, as it is |
| Settings | the same variables (`CONTROL`, `SIGMA_B`, `HOLDOUT`, ...), passed by `run.sh` | the same variables, set in the shell |
| Compiled GPU kernels | kept in `NV_CACHE` (`~/.nv/ComputeCache`) | `CUDA_CACHE_PATH` (default `~/.nv/ComputeCache`) |
| Paths in the output | `/data/...` | your `DATA` folder |

The script works out the repository (its own checkout), `PYTHONPATH` and the weights folder itself;
`check` prints `running in: own environment` with the folders it uses. `wgrib2` must be on the `PATH`
(the conda environment above has it). `stage_reference.sh` activates the conda environment named by
`CONDA_ENV` (default `hrrrcast`), so either use that name or set `CONDA_ENV`.

On your own AWS instance the steps are the same: any NVIDIA GPU instance with the driver installed (for
example the Deep Learning Base AMI on a g5), then the commands above. `aws/ls3dvar/launch.sh` is the
managed alternative: it starts the instance, runs the container and copies the results to S3.

Tested so far outside the container (2026-12-17): `check`, the settings rendering, `run_cycles check`
and the two model tests. Full cycles have been run in the container.

## 8. Next

- A new date, a new domain or your own observations: [03_inputs.md](03_inputs.md).
- What each step does and which settings change it: [04_cycling.md](04_cycling.md).
- All container settings: [../../docker/README.md](../../docker/README.md); the runner and its templates:
  [05_repo_reference.md](05_repo_reference.md#1-run).
