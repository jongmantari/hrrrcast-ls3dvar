"""
Compare composite reflectivity (REFC) in an experiment: the MRMS field the analysis fits, the HRRR analysis
it is verified against, and the background and analysis of each cycle. Run with

    python -m ls3dvar.tools.refc_compare --data DATA --domain DOMAIN --exp EXP [--models MODELS]

DATA holds mrms/<domain>/, runs/<domain>/reference/hrrr_ana/ and experiments/<domain>/<exp>/ (the layout
of run/ls3dvar.sh). For each cycle it prints, over the cells where MRMS has coverage, split into all /
land / sea:

    mean dBZ and percent of cells >= 20 dBZ of MRMS, the HRRR analysis, the background and the analysis;
    percent of cells below -5 dBZ (the clear-air value: MRMS and HRRR may use different ones);
    rms(MRMS - HRRR), and the rms of background and analysis against each of them.

If the analysis gets closer to MRMS and further from the HRRR analysis, a worse "vs TRUTH" REFC score in
the analysis log means MRMS and the HRRR analysis disagree, not that the analysis failed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ls3dvar.hrrrcast.channels import ChannelStats, channel_names, resolve_name


def refc_dbz(npz_path, stats_nc):
    """REFC in dBZ (H, W) from a state npz (model_input, normalized), and LAND_raw if present."""
    z = np.load(npz_path, allow_pickle=True)
    names = channel_names(z)
    nm = resolve_name(names, "REFC")
    mu, sd = ChannelStats({"normalize_stats_nc": str(stats_nc)}, names).get(nm)
    x = np.asarray(z["model_input"][0, ..., names.index(nm)], np.float32) * sd + mu
    land = np.asarray(z["LAND_raw"], np.float32) > 0.5 if "LAND_raw" in z.files else None
    return x, land


def rms(a):
    """Root mean square, NaN if empty."""
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) if a.size else np.nan


def main():
    """Print the REFC comparison table for every cycle of the experiment."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data folder (DATA_DIR on the host)")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--exp", required=True, help="experiment name")
    ap.add_argument("--models", default="/models",
                    help="folder with normalize-stats.nc (or its net-diffusion/ subfolder)")
    ap.add_argument("--field", default="refc_t_mean", help="MRMS field (as the analysis: refc_t_mean)")
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    exp = data / "experiments" / a.domain / a.exp
    stats_nc = Path(a.models).expanduser() / "normalize-stats.nc"
    if not stats_nc.exists() and (stats_nc.parent / "net-diffusion" / stats_nc.name).exists():
        stats_nc = stats_nc.parent / "net-diffusion" / stats_nc.name      # bundle layout: models/net-diffusion/
    cycles = sorted(p for p in exp.glob("*Z") if (p / "analysis.npz").exists())
    if not cycles:
        raise SystemExit(f"no cycles with analysis.npz under {exp}")
    print(f"REFC [dBZ] over cells with MRMS coverage; experiment {exp}")
    for cdir in cycles:
        cyc = cdir.name                                            # 20261124T15Z
        ymd_h = f"{cyc[:8]}_{cyc[9:11]}"
        mz = np.load(data / "mrms" / a.domain / cyc / f"mrms_{ymd_h}.npz", allow_pickle=True)
        mrms = np.asarray(mz[a.field], np.float32)
        hrrr, land = refc_dbz(data / "runs" / a.domain / "reference" / "hrrr_ana" / cyc / f"hrrr_{ymd_h}.npz",
                              stats_nc)
        bg, land_b = refc_dbz(cdir / "background.npz", stats_nc)
        an, _ = refc_dbz(cdir / "analysis.npz", stats_nc)
        land = land if land is not None else land_b
        ok = np.isfinite(mrms)
        print(f"\n{cyc}   MRMS coverage {100 * ok.mean():.1f}%   min dBZ: MRMS {np.nanmin(mrms):.1f}  "
              f"HRRR {hrrr.min():.1f}  bg {bg.min():.1f}  an {an.min():.1f}")
        print(f"  {'cells':5s} {'':5s} {'MRMS':>7s} {'HRRR':>7s} {'bg':>7s} {'an':>7s}   "
              f"{'M-H':>6s} {'bg-M':>6s} {'an-M':>6s} {'bg-H':>6s} {'an-H':>6s}  (rms)")
        parts = [("all", ok)]
        if land is not None:
            parts += [("land", ok & land), ("sea", ok & ~land)]
        for label, m in parts:
            f = {k: v[m] for k, v in (("M", mrms), ("H", hrrr), ("bg", bg), ("an", an))}
            for stat, fn in (("mean", np.mean), (">=20%", lambda v: 100 * np.mean(v >= 20)),
                             ("<-5%", lambda v: 100 * np.mean(v < -5))):
                vals = "".join(f" {fn(f[k]):7.2f}" for k in ("M", "H", "bg", "an"))
                tail = ""
                if stat == "mean":
                    tail = (f"   {rms(f['M'] - f['H']):6.2f} {rms(f['bg'] - f['M']):6.2f} {rms(f['an'] - f['M']):6.2f}"
                            f" {rms(f['bg'] - f['H']):6.2f} {rms(f['an'] - f['H']):6.2f}")
                print(f"  {label if stat == 'mean' else '':5s} {stat:5s}{vals}{tail}")


if __name__ == "__main__":
    main()
