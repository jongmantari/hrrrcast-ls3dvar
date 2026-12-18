"""
Desroziers diagnostics from an experiment's observation diagnostics (obs_diag_all.csv). Run with

    python -m ls3dvar.tools.desroziers <exp folder or obs_diag_all.csv> [--by-cycle]

With d_b = y - H(x_b) (ombg) and d_a = y - H(x_a) (oman), for the ASSIMILATED observations
(Desroziers et al. 2005, QJRMS 131, 3385-3396):

    sigma_o^2  ~  E[ d_a  d_b ]               observation error the data imply
    sigma_b^2  ~  E[ (d_b - d_a) d_b ]        background error in observation space (H B H^T)
(products of de-biased departures; the two add up to E[d_b^2] exactly, so they split the innovation
variance between background and observation errors and are no check on it).

Chi-square columns (Talagrand 1999): chi2_b = mean (d_b / sigma_o)^2, the normalized innovation variance,
expected (sigma_b^2 + sigma_o^2) / sigma_o^2 > 1; chi2_a = mean (d_a / sigma_o)^2 = 2 Jo(x_a) / p for the
variable, expected 1 - tr(H_k K) / p_k < 1. The analysis log line CHI2 gives the same per group and
2 J(x_a) / p over all groups, expected about 1 when B and R are right. Compare sigma_o with the error the analysis used (EffectiveError),
and sigma_b with what B gives at the stations: for blocks the block sigma (T2M 0.4 K, ...); for the hybrid
the block sigma plus what the latent part adds. Ratios far from 1 say which side to retune. The held-out
stations, never assimilated, are the independent check: with cycling, the background at assimilated
stations already holds the previous analyses' fit to them, so their innovations are smaller; a held-out
innovation rms well above innov_rms says sigma_b is underestimated.

The estimates are exact only when the analysis already uses the true B and R; with wrong ones they point
in the right direction, and repeating run -> diagnose -> retune converges. They need a few hundred
observations per variable (4 cycles of this case give about 150 to 200 per cycle) and assume uncorrelated
observation errors.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def desroziers(df):
    """One row per variable: n, used sigma_o, Desroziers sigma_o and sigma_b, innovation rms, held-out rms."""
    rows = []
    for var, g in df.groupby("variableName"):
        a = g[g["status"] == "assimilated"]
        h = g[g["status"] == "held_out"]
        if len(a) < 10:
            continue
        db = a["ombg"].to_numpy(float) - a["ombg"].mean()
        da = a["oman"].to_numpy(float) - a["oman"].mean()
        so2 = float(np.mean(da * db))
        sb2 = float(np.mean((db - da) * db))
        used = float(np.sqrt(np.mean(np.square(a["EffectiveError"].to_numpy(float)))))
        hb = h["ombg"].to_numpy(float) - h["ombg"].mean() if len(h) else np.array([])
        e = a["EffectiveError"].to_numpy(float)
        rows.append(dict(variable=var, n=len(a),
                         sigma_o_used=used,
                         sigma_o_est=np.sqrt(so2) if so2 > 0 else np.nan,
                         ratio_o=(np.sqrt(so2) / used) if so2 > 0 and used > 0 else np.nan,
                         sigma_b_est=np.sqrt(sb2) if sb2 > 0 else np.nan,
                         innov_rms=float(np.sqrt(np.mean(db * db))),
                         chi2_b=float(np.mean(np.square(a["ombg"].to_numpy(float) / e))),
                         chi2_a=float(np.mean(np.square(a["oman"].to_numpy(float) / e))),
                         heldout_n=len(h),
                         heldout_innov_rms=float(np.sqrt(np.mean(hb * hb))) if len(hb) else np.nan))
    return pd.DataFrame(rows)


def main():
    """Print the Desroziers table for the experiment (all cycles, or one table per cycle)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", help="experiment folder or its obs_diag_all.csv")
    ap.add_argument("--by-cycle", action="store_true", help="one table per cycle as well")
    a = ap.parse_args()
    p = Path(a.path).expanduser()
    p = p / "obs_diag_all.csv" if p.is_dir() else p
    df = pd.read_csv(p)
    pd.set_option("display.width", 200)
    fmt = {c: "{:.3f}".format for c in ("sigma_o_used", "sigma_o_est", "ratio_o", "sigma_b_est", "innov_rms",
                                        "chi2_b", "chi2_a", "heldout_innov_rms")}
    print(f"Desroziers diagnostics, assimilated observations, {p}")
    print("sigma_o_est^2 = E[d_a d_b]   sigma_b_est^2 = E[(d_b - d_a) d_b]   (they sum to innov_rms^2); "
          "heldout_innov_rms is the independent check\n")
    print(desroziers(df).to_string(index=False, formatters=fmt))
    if a.by_cycle and "cycle" in df.columns:
        for cyc, g in df.groupby("cycle"):
            print(f"\n{cyc}")
            print(desroziers(g).to_string(index=False, formatters=fmt))


if __name__ == "__main__":
    main()
