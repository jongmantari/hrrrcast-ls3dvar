#!/usr/bin/env python3
"""
ls3dvar/tools/forcing_bstats.py

Statistics for the GFS forcing control (analysis/forcing_control.py) from archived
pairs of HRRR analysis and HRRRCast GFS forcing:

    D_n   = P( hrrr_phys - gfs_phys )          per pair, cycle n, coarse grid
    m     = mean_n D_n                         climatological offset   -> clim npz (m_<pair>)
    s_f   = rms_{n, cells}( D_n - m )          day-to-day large-scale GFS error -> sigma_f

P is exactly the low-pass of the cost function (same stride, cutoff, padding), so m can be
subtracted inside Jc. Use the same grid / subdomain as the analysis, and enough cycles
(several weeks, all hours of day) for m to be a climatology rather than weather.

    python -m ls3dvar.tools.forcing_bstats --reference-dir DATA/reference/hrrr_ana \\
        --config analysis.yaml --start 2026-07-01T00 --end 2026-08-31T23 \\
        --out forcing_clim.npz

Prints a forcing_control.pairs YAML block with sigma_f from the data and sigma_c = 0.25 sigma_f
as a starting point; choose sigma_c and the --fc-sigma-scale by held-out verification.
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import yaml

from ls3dvar.analysis import forcing_control as fcmod
from ls3dvar.hrrrcast.channels import ChannelStats


def dx_of(lats, lons):
    lat = np.deg2rad(lats)
    lon = np.deg2rad(((np.asarray(lons) + 180) % 360) - 180)
    return float(np.median(6371.0 * np.hypot(np.diff(lat, axis=1)[:-1, :],
                                             np.cos(lat[:-1, :-1]) * np.diff(lon, axis=1)[:-1, :])))


def cycles(ref_dir, start, end):
    out = []
    for d in sorted(glob.glob(os.path.join(ref_dir, "*T*Z"))):
        tag = os.path.basename(d)
        try:
            t = np.datetime64(f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}T{tag[9:11]}", "h")
        except ValueError:
            continue
        if (start and t < np.datetime64(start, "h")) or (end and t > np.datetime64(end, "h")):
            continue
        h = glob.glob(os.path.join(d, "hrrr_*.npz"))
        g = glob.glob(os.path.join(d, "gfs_*.npz"))
        if h and g:
            out.append((str(t), h[0], g[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-dir", required=True, help="<dir>/YYYYMMDDTHHZ/{hrrr,gfs}_*.npz")
    ap.add_argument("--config", required=True, help="analysis config (ls3dvar.forcing_control, stats)")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", required=True, help="clim npz (m_<pair>) for forcing_control.clim_file")
    ap.add_argument("--min-cycles", type=int, default=20)
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    s = fcmod.settings(cfg)
    stats = ChannelStats(cfg)
    cyc = cycles(a.reference_dir, a.start, a.end)
    if len(cyc) < a.min_cycles:
        raise SystemExit(f"{len(cyc)} cycles found (< --min-cycles {a.min_cycles}); m would be weather")
    print(f"{len(cyc)} cycles  {cyc[0][0]} .. {cyc[-1][0]}")

    acc, acc2, n, lp, pairs, shape = {}, {}, 0, None, None, None
    for t, hp, gp in cyc:
        h = np.load(hp, allow_pickle=True)
        g = np.load(gp, allow_pickle=True)
        gx = np.asarray(g["model_input"])
        hn = fcmod.names_of(h, "hrrr")
        x = np.asarray(h["model_input"][:1], np.float64)
        if pairs is None:
            stats.names = hn
            pairs = fcmod.build_pairs(s["pairs"], hn, fcmod.names_of(g, "gfs", gx.shape[-1]), stats)
            shape = x.shape[1:3]
            lp = fcmod.LowPass(shape, int(s["stride"]), float(s["cutoff_km"]), dx_of(h["lats"], h["lons"]))
            print(f"grid {shape}  coarse {lp.Hc}x{lp.Wc}  stride {lp.s}  cutoff {s['cutoff_km']:g} km")
        elif x.shape[1:3] != shape:
            raise SystemExit(f"{hp}: grid {x.shape[1:3]} != {shape}")
        t0, _ = fcmod.select_time_index(x, gx, pairs, int(s["stride"]), s["time_index"])
        for p in pairs:
            d = lp.np(p.h_phys_np(x[0]) - p.g_phys_np(gx[t0]))
            acc[p.name] = acc.get(p.name, 0.0) + d
            acc2[p.name] = acc2.get(p.name, 0.0) + d * d
        n += 1
        print(f"  {t}  gfs index {t0}")

    out, block = {}, []
    print(f"\n{'pair':10s} {'mean |m|':>9s} {'max |m|':>9s} {'sigma_f':>9s}   (physical units, large scale)")
    by_var = {}
    for p in pairs:
        m = acc[p.name] / n
        var = np.maximum(acc2[p.name] / n - m * m, 0.0)
        sf = float(np.sqrt(var.mean()))
        out[f"m_{p.name}"] = m.astype(np.float32)
        out[f"s_{p.name}"] = np.sqrt(var).astype(np.float32)
        print(f"{p.name:10s} {np.abs(m).mean():9.3f} {np.abs(m).max():9.3f} {sf:9.3f}")
        by_var[p.name] = sf
    out["info"] = np.array(f"n={n} start={cyc[0][0]} end={cyc[-1][0]} stride={lp.s} "
                           f"cutoff_km={s['cutoff_km']} grid={shape}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"\nwrote {a.out}")

    # YAML suggestion, one entry per pair (levels split so each gets its own sigma)
    for p in pairs:
        var, _, lev = p.name.rpartition("_")
        e = {"var": var, "levels": [int(lev)]} if var and lev.isdigit() else {"var": p.name}
        if getattr(p, "gvar", e["var"]) != e["var"]:
            e["gfs"] = p.gvar
        e.update(sigma_f=round(by_var[p.name], 3), sigma_c=round(0.25 * by_var[p.name], 3))
        block.append(e)
    print("\nls3dvar:\n  forcing_control:\n    clim_file: " + str(a.out) + "\n    pairs:")
    for e in block:
        print("      - " + yaml.safe_dump(e, default_flow_style=True).strip())


if __name__ == "__main__":
    main()
