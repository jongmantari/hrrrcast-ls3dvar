# 01. Quick start: run the Florida panhandle case from scratch

This page gets you from an empty machine to a finished LS-3DVar experiment. It uses the container,
which is the supported way to run. The run commands in steps 4 to 6 were tested on 2026-12-11/12 on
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
export DOCKER_ARGS="-v $S/wxldas:/opt/hrrrcast/wxldas -v $S/docker:/opt/hrrrcast/docker -v $S/cases:/opt/hrrrcast/cases"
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

# blocks (surface state blocks only)
ASOS_SKIP_SYNC=1 SKIP_PREP=1 DATA_DIR=./ls3dvar-fl ./run.sh case fl_panhandle_20261124

# hybrid (latent PCA B + the same blocks)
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
  run.log                      the console output
  verification.csv             every station and every reference score, one row per state/variable/lead/cycle
  verification_heldout.csv     the same, held-out stations only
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

**Slide figures:** the Florida data folder also holds `make_slide_figs.py`, written for the November
`fl_big` experiment: `DATA_DIR=./ls3dvar-fl ./run.sh python /data/make_slide_figs.py --exp
experiments/fl_big/fl_big_ws --domain fl_big` writes `ls3dvar-fl/slide_fig/`.

## 7. Next

- A new date, a new domain or your own observations: [03_inputs.md](03_inputs.md).
- What each step does and which settings change it: [04_cycling.md](04_cycling.md).
- All container settings: [../../docker/README.md](../../docker/README.md).
