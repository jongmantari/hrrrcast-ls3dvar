# LS-3DVar on AWS: one case per GPU instance

`aws/ls3dvar/launch.sh` runs one LS-3DVar case (for example the Florida panhandle, 2026-11-24)
in the `hrrrcast-ls3dvar` container on a GPU EC2 instance, copies the results to S3 and terminates
the instance. You run it from your own checkout; nothing needs to be installed on AWS beforehand.

```
workstation                               EC2 (Deep Learning Base GPU AMI, g5.xlarge)
  launch.sh --case fl_panhandle_20261124     1. s3 cp bundle tar: image + weights + example data
    upload checkout code -> S3               2. docker load; mount this checkout's code over the image
    run-instances (user-data) ------------>  3. run.sh check; run.sh case fl_panhandle_20261124
                                             4. s3 sync experiments, configs, logs, slide figures
  aws s3 sync <results> .   <-------------   5. terminate (also a watchdog: --max-hours)
```

## 1. Before the first run (once per person)

1. **Sign in with SSO** (no access keys):
   ```bash
   aws configure sso --profile mantari      # once
   aws sso login --profile mantari          # each session
   ```
2. **Check access** (read-only; launches nothing):
   ```bash
   aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --dry-run
   ```
   It checks that you're signed in, that the bundle is readable, that the output bucket is
   reachable, and looks up the AMI, then prints the plan and the instance's boot script.
3. **GPU quota.** `g5.xlarge` uses 4 vCPUs of the "Running On-Demand G and VT instances" quota
   (us-east-1). If the launch fails with `VcpuLimitExceeded`, request an increase in Service Quotas.

The instance runs as the IAM instance profile `hrrrcast-runner` (from the HRRRCast-live AWS setup).
It must be able to:

| Action | Resource |
|---|---|
| `s3:GetObject`, `s3:ListBucket` | the bundle, `s3://mantari-cast1/wxdas_df24c0f.tar`, and the code upload |
| `s3:PutObject`, `s3:GetObject` | `s3://mantari-cast1/ls3dvar-runs/*` |
| `ec2:TerminateInstances` | the instance itself (already granted for HRRRCast runs) |
| `AmazonSSMManagedInstanceCore` (optional) | live log with `aws ssm start-session` |

If the role was set up only for the `hrrrcast` prefix, an admin needs to add the two S3 lines.
Use `--instance-profile NAME` for another role.

## 2. Run the Florida panhandle case

```bash
aws sso login --profile mantari
aws/ls3dvar/launch.sh --case fl_panhandle_20261124                       # blocks (as in the Nov 2026 results)
aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --control pca         # hybrid: latent PCA B + blocks
```

The case file `cases/fl_panhandle_20261124.env` sets the domain (`fl_panhandle`), the period
(2026-11-24 12–15Z), `HOLDOUT=0/5` (one station in five is withheld and used only for scoring)
and leads 1–3 h. The instance starts from the bundle's `ls3dvar-fl` data folder, so the hours that are
already staged are reused, and it downloads only what is missing (HRRR, GFS and MRMS from NOAA open data;
ASOS from IEM). No credentials are needed for those.

Change settings with `--env` (space-separated `NAME=value`), for example:

```bash
# hybrid sensitivity: latent scale and length
aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --control pca --env "SIGMA_B=3 CORR_LENGTH=2"
# assimilate every station (no hold-out), keep the forecast npz files
aws/ls3dvar/launch.sh --case fl_panhandle_20261124 --env "HOLDOUT=null SYNC_NPZ=1"
# another period on the same domain
aws/ls3dvar/launch.sh --cycle "2026-11-20T12 2026-11-20T17" --data-seed ls3dvar-fl \
    --env "DOMAIN=fl_panhandle HOLDOUT=0/5"
```

| `--env` name | default | meaning |
|---|---|---|
| `SIGMA_B` | `5.0` | latent scale (pca only) |
| `LATENT_SEA_WEIGHT`, `LATENT_TAPER` | `1.0`, `10` | latent increment weight over open water (1 = off) and its coast taper in model cells (pca only) |
| `NMODES` | `65` | channel EOFs kept, of 256 latent channels (pca only) |
| `CORR_LENGTH` | `1.0` | latent correlation length, latent cells of 24 km (pca only) |
| `EOF_FILE`, `EOF_SAVE` | `null` | fixed EOF basis to load / this cycle's EOFs to save, as paths under `/data` (pca only) |
| `HOLDOUT` | from the case | `0/5` withholds 1/5 of stations; `null` assimilates all |
| `LEADS` | `[1, 2, 3]` | forecast leads [h] |
| `EXP_NAME` | `<case>_<control>` | experiment folder name |
| `ASOS_SKIP_SYNC` | unset | `1`: don't refresh the IEM ASOS mirror |
| `SYNC_NPZ` | `0` | `1`: also copy `background.npz` and `fcst_*.npz` to S3 (large) |
| `FIGS` | `1` | `0`: skip `make_slide_figs.py` |

## 3. Follow and collect

`launch.sh` prints these commands with the run id filled in:

```bash
aws s3 cp s3://mantari-cast1/ls3dvar-runs/<run id>/status.txt -     # running | success | failed(rc=N)
aws ssm start-session --target <instance id>                         # if SSM is allowed; then:
sudo tail -f /var/log/ls3dvar-run.log
aws s3 sync s3://mantari-cast1/ls3dvar-runs/<run id>/ ./<run id>/    # results
```

Results, under `s3://mantari-cast1/ls3dvar-runs/<case>_<control>_<UTC time>/`:

```
status.txt  run.log  code.tar.gz           what ran, and the exact code (CODE_VERSION inside)
experiments/<domain>/<exp>/                verification.csv, verification_heldout.csv, per-cycle
                                           analysis.npz, obs_diag_*.nc/.csv, refc_diag_*.nc, logs,
                                           ls3dvar/<pca_L..._sb..._blocks>/ solver detail
runs/<domain>/config/                      rendered analysis and experiment yaml
slide_fig/                                 figures and stats.json from make_slide_figs.py
```

To compare blocks and hybrid, run both and read `verification_heldout.csv` (same hold-out set), or
`python -m ls3dvar.cli.run_cycles results <experiment yaml>` in the container.

## 4. What runs where

- **Image**: the bundle's `hrrrcast-ls3dvar_df24c0f` image (Python env, TensorFlow 2.15, HRRRCast).
  `launch.sh` uploads `wxldas/ run/ docker/ cases/ scripts/realtime/` from your checkout and the instance
  mounts them over the image's copy, so code changes need no image rebuild. Rebuild and re-upload the
  bundle only when `aws/conda-linux-64.lock`, `src/` or the Dockerfile change.
- **Instance**: `g5.xlarge` (A10G 24 GB) is enough for the 267 × 247 subdomains (the full CONUS
  forecast needs 48 GB; that's not what this runs). `g6.xlarge` (L4 24 GB) also works.
- **Disk**: 300 GB gp3 root (bundle tar, image, example data, new staging).
- **Termination**: always at the end (success or failure) after the results are copied; a watchdog
  stops it after `--max-hours` (6) in any case. `--keep` leaves it running for debugging (with
  `--key-name` for SSH); the watchdog still applies.

Not yet measured on AWS: the timings in the bundle README are from the RTX PRO 4000 laptop (staging
8–11 min per hour, analysis about 2.5 min per cycle with model loading, forecasts and verification
3–4 min). Expect the first ASOS sync of a month to take 30–40 min (IEM rate limits).

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `not signed in` | `aws sso login --profile mantari` |
| `bundle not readable` | check the path (`aws s3 ls s3://mantari-cast1/`), pass `--bundle-s3` |
| `VcpuLimitExceeded` / `InsufficientInstanceCapacity` | raise the G quota; try `--instance-type g6.xlarge` or `--subnet-id` in another AZ |
| `status.txt` stays `running` past `--max-hours` | the watchdog stopped it before upload; relaunch with `--keep --key-name` to debug |
| `failed(rc=3)` | the bundle has no `run.sh` (a `--data-seed` folder that is missing is not an error: the run stages its inputs from scratch) |
| `failed(rc=4)` | Docker can't see the GPU: the AMI is not the Deep Learning Base GPU AMI |
| analysis fails with `control_vector pca is not available` | the code overlay was skipped: check `CODE_S3` in `run.log` |
