# ls3dvar/obs/diag.py
"""
Per-observation diagnostics for one LS-3DVar analysis: O-B and O-A for every observation
that reached the analysis (after the time window), including held-out and rejected ones.

Files (JEDI-style group names, one Location per station-variable report):

  obs_diag_<cycle>.nc / .csv
    MetaData/   stationIdentification provider variableName variableKey latitude longitude
                stationElevation dateTime (s since 1970-01-01T00:00:00Z) gridRow gridColumn qcReason
    ObsValue/value        observation y (physical units; station pressure at station height)
    ObsError/value        assigned error (observation_errors)
    EffectiveError/value  error used (after obs_qc network error_scale)
    hofx0/value hofx1/value   H(x_b), H(x_a)  (same operator as the analysis, height corrections incl.)
    ombg/value oman/value     y - H(x_b), y - H(x_a)
    EffectiveQC/value     0 assimilated, 1 held out, 2 blacklist, 3 network check, 4 buddy check,
                          5 innovation (background) check

  obsdiag_<input file name>   (write_like_input) for every observation file read: a copy of the input
    file (same Location dimension, groups, variables, attributes) with added groups, one variable per
    observed quantity (input name and units): hofx0 = H(x_b), hofx1 = H(x_a), ombg = y - H(x_b),
    oman = y - H(x_a), EffectiveError (error used), EffectiveQC (codes above, plus 6 missing in the file,
    7 not used: range check, time window, thinning or outside the domain). Fill value where not used.

  refc_diag_<cycle>.nc   MRMS REFC pseudo-obs (superob tiles)
    Location: tileRow tileColumn latitude longitude ObsValue ObsError hofx0 hofx1 ombg oman
    grid (tile_y, tile_x): obs hofx0 hofx1 ombg oman, NaN where no MRMS coverage
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

QC_ASSIMILATED, QC_HELDOUT, QC_BLACKLIST, QC_NETWORK, QC_BUDDY, QC_GROSS = range(6)
QC_MEANING = "0 assimilated, 1 held out, 2 blacklist, 3 network check, 4 buddy check, 5 innovation check"
QC_MISSING, QC_NOT_USED = 6, 7
QC_MEANING_FILE = (QC_MEANING + ", 6 missing in the file, 7 not used (range check, time window, thinning "
                   "or outside the domain)")
IODA_FILL_FLOAT = -3.3687953e38


def _qc_code(reason):
    """EffectiveQC code (0 to 5) of a rejection reason text."""
    r = str(reason)
    if r.startswith("blacklist"):
        return QC_BLACKLIST
    if r.startswith("network"):
        return QC_NETWORK
    if r.startswith("buddy"):
        return QC_BUDDY
    return QC_GROSS


def _epoch(t):
    """datetime64 to IODA int64 seconds since 1970; the IODA missing value when None."""
    if t is None:
        return np.iinfo(np.int64).min + 7             # IODA int64 missing (-9223372036854775801)
    return int(np.datetime64(t, "s").astype("int64"))


class ObsDiag:
    """collects each variable's full report list once, then the rejections; writes after the solve"""

    def __init__(self):
        """Empty per-variable collections."""
        self.vars = {}                                # key -> dict

    # ------------------------------------------------------------------
    def add(self, key, var, obs_list, iy, ix, op, err, sigma):
        """full list (after the time window, before any QC) and the operator built for it"""
        n = len(obs_list)
        s = np.asarray(sigma, np.float32)
        self.vars[key] = dict(var=var, obs=list(obs_list), iy=tf.identity(iy), ix=tf.identity(ix), op=op,
                              err=float(err), sigma=np.full(n, s, np.float32) if s.ndim == 0 else s.copy(),
                              qc=np.full(n, -1, np.int32), reason=[""] * n)

    def _mark(self, key, before, kept, reasons):
        """Mark the reports in `before` that are not in `kept` as rejected, with one reason per report."""
        v = self.vars.get(key)
        if v is None:
            return
        kept_ids = {id(o) for o in kept}
        pos = {id(o): i for i, o in enumerate(v["obs"])}
        for o in before:
            if id(o) in kept_ids or id(o) not in pos:
                continue
            i = pos[id(o)]
            if v["qc"][i] < 0:
                r = reasons(o)
                v["qc"][i], v["reason"][i] = _qc_code(r), r

    def reject_gross(self, key, before, kept, threshold=None):
        """_mark with the reason 'innovation abs(O-B) > threshold' (code 5)."""
        r = f"innovation |O-B|>{threshold:g}" if threshold is not None else "innovation check"
        self._mark(key, before, kept, lambda o: r)

    def reject_qc(self, key, before, kept, rejected_rows):
        """rejected_rows: ObsQC.rejected entries of this call (station, lat, lon, reason)"""
        by = {(str(r["station"]), round(float(r["lat"]), 5), round(float(r["lon"]), 5)): r["reason"]
              for r in rejected_rows}
        self._mark(key, before, kept,
                   lambda o: by.get((str(o.station), round(float(o.lat), 5), round(float(o.lon), 5)), "obs_qc"))

    # ------------------------------------------------------------------
    def table(self, x_b, x_a, held_flag):
        """
        One row per report: metadata, ObsValue, ObsError, EffectiveError, hofx0 = H(x_b), hofx1 = H(x_a),
        ombg, oman, EffectiveQC and qcReason. Returns a pandas DataFrame.
        """
        xb = tf.convert_to_tensor(x_b, tf.float32)
        xa = tf.convert_to_tensor(x_a, tf.float32)
        frames = []
        for key, v in self.vars.items():
            n = len(v["obs"])
            if n == 0:
                continue
            hb = v["op"](xb, v["iy"], v["ix"]).numpy().astype(np.float64)
            ha = v["op"](xa, v["iy"], v["ix"]).numpy().astype(np.float64)
            iy, ix = v["iy"].numpy(), v["ix"].numpy()
            y = np.array([o.value for o in v["obs"]], np.float64)
            qc = v["qc"].copy()
            for i, o in enumerate(v["obs"]):
                if qc[i] < 0:
                    qc[i] = QC_HELDOUT if held_flag(o, int(iy[i]), int(ix[i])) else QC_ASSIMILATED
            reason = [r or ("held out" if q == QC_HELDOUT else "") for r, q in zip(v["reason"], qc)]
            frames.append(pd.DataFrame(dict(
                variableKey=key, variableName=v["var"],
                stationIdentification=[str(o.station) for o in v["obs"]],
                provider=[str(o.source) for o in v["obs"]],
                latitude=[float(o.lat) for o in v["obs"]], longitude=[float(o.lon) for o in v["obs"]],
                stationElevation=[np.nan if o.elevation is None else float(o.elevation) for o in v["obs"]],
                dateTime=[_epoch(o.time) for o in v["obs"]],
                gridRow=iy.astype(np.int32), gridColumn=ix.astype(np.int32),
                ObsValue=y, ObsError=v["err"], EffectiveError=v["sigma"].astype(np.float64),
                hofx0=hb, hofx1=ha, ombg=y - hb, oman=y - ha,
                EffectiveQC=qc, qcReason=reason,
                sourceFile=[o.file for o in v["obs"]],
                locationIndex=[-1 if o.loc is None else int(o.loc) for o in v["obs"]])))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ------------------------------------------------------------------
    def write(self, path_nc, x_b, x_a, held_flag, attrs=None, csv=True):
        """
        Write the table as NetCDF4 with JEDI-style groups (MetaData/, ObsValue/, hofx0/, ...) and, with
        csv=True, as CSV next to it.
        """
        import netCDF4 as nc
        df = self.table(x_b, x_a, held_flag)
        path_nc = Path(path_nc)
        path_nc.parent.mkdir(parents=True, exist_ok=True)
        with nc.Dataset(path_nc, "w") as ds:
            ds.createDimension("Location", len(df))
            loc = ds.createVariable("Location", "i8", ("Location",))
            loc[:] = np.arange(len(df), dtype=np.int64)
            for k, v in (attrs or {}).items():
                ds.setncattr(k, str(v))
            ds.setncattr("EffectiveQC_meaning", QC_MEANING)
            meta = ds.createGroup("MetaData")
            for col in ("stationIdentification", "provider", "variableName", "variableKey", "qcReason"):
                var = meta.createVariable(col, str, ("Location",))
                var[:] = np.array(df[col].astype(str) if len(df) else [], dtype=object)
            for col, typ, fill, units in (("latitude", "f4", -3.3687953e38, "degrees_north"),
                                          ("longitude", "f4", -3.3687953e38, "degrees_east"),
                                          ("stationElevation", "f4", -3.3687953e38, "m"),
                                          ("dateTime", "i8", -9223372036854775801,
                                           "seconds since 1970-01-01T00:00:00Z"),
                                          ("gridRow", "i4", -2147483643, "1"),
                                          ("gridColumn", "i4", -2147483643, "1")):
                var = meta.createVariable(col, typ, ("Location",), fill_value=fill)
                var.units = units
                a = df[col].to_numpy() if len(df) else np.array([])
                var[:] = np.where(np.isnan(a), fill, a) if typ == "f4" else a
            for grp in ("ObsValue", "ObsError", "EffectiveError", "hofx0", "hofx1", "ombg", "oman"):
                g = ds.createGroup(grp)
                var = g.createVariable("value", "f4", ("Location",), fill_value=-3.3687953e38)
                var.long_name = f"{grp} (units of MetaData/variableName)"
                var[:] = df[grp].to_numpy(np.float32) if len(df) else []
            g = ds.createGroup("EffectiveQC")
            var = g.createVariable("value", "i4", ("Location",))
            var.flag_meanings = QC_MEANING
            var[:] = df["EffectiveQC"].to_numpy(np.int32) if len(df) else []
        if csv:
            df.to_csv(path_nc.with_suffix(".csv"), index=False)
        return df


def write_like_input(df, out_dir, prefix="obsdiag_", attrs=None):
    """
    JEDI-style diagnostics in the layout of the input: for every observation file in df (column
    sourceFile, from ObsDiag.table), a copy of that file named prefix + its name in out_dir, with the
    same Location dimension, groups, variables and attributes, plus the groups hofx0, hofx1, ombg, oman,
    EffectiveError and EffectiveQC. Each added group has one variable per observed quantity of that file,
    named as in ObsValue / DerivedObsValue, with its units. Locations the analysis did not use keep the
    fill value, with EffectiveQC 6 (missing in the file) or 7 (not used). Returns the written paths.
    """
    import shutil
    import netCDF4 as nc
    out_dir = Path(out_dir)
    if df is None or not len(df) or "sourceFile" not in df:
        return []
    used = df[df["sourceFile"].notna() & (df["locationIndex"] >= 0)]
    written = []
    for src, g in used.groupby("sourceFile"):
        out = out_dir / f"{prefix}{Path(src).name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        with nc.Dataset(out, "a") as ds:
            n = len(ds.dimensions["Location"])
            for k, v in (attrs or {}).items():
                ds.setncattr(f"ls3dvar_{k}", str(v))
            ds.setncattr("EffectiveQC_meaning", QC_MEANING_FILE)

            def source_var(name):
                for grp in ("ObsValue", "DerivedObsValue"):
                    if grp in ds.groups and name in ds.groups[grp].variables:
                        return ds.groups[grp].variables[name]
                return None

            for name, gv in g.groupby("variableName"):
                idx = gv["locationIndex"].to_numpy(np.int64)
                src_var = source_var(name)
                units = getattr(src_var, "units", None) if src_var is not None else None
                qc = np.full(n, QC_NOT_USED, np.int32)
                if src_var is not None:
                    vals = np.ma.filled(np.ma.asarray(src_var[:], dtype=np.float64), np.nan)
                    qc[~np.isfinite(vals) | (vals <= IODA_FILL_FLOAT * 0.99)] = QC_MISSING
                qc[idx] = gv["EffectiveQC"].to_numpy(np.int32)
                for grp, col, long_name in (("hofx0", "hofx0", "H(x) of the background"),
                                            ("hofx1", "hofx1", "H(x) of the analysis"),
                                            ("ombg", "ombg", "observation minus background"),
                                            ("oman", "oman", "observation minus analysis"),
                                            ("EffectiveError", "EffectiveError", "observation error used")):
                    G = ds.groups[grp] if grp in ds.groups else ds.createGroup(grp)
                    a = np.full(n, IODA_FILL_FLOAT, np.float32)
                    a[idx] = gv[col].to_numpy(np.float32)
                    var = G.createVariable(name, "f4", ("Location",), fill_value=IODA_FILL_FLOAT)
                    var.long_name = long_name
                    if units:
                        var.units = units
                    var[:] = a
                G = ds.groups["EffectiveQC"] if "EffectiveQC" in ds.groups else ds.createGroup("EffectiveQC")
                var = G.createVariable(name, "i4", ("Location",))
                var.flag_meanings = QC_MEANING_FILE
                var[:] = qc
        written.append(out)
    return written


def write_refc_diag(path_nc, pseudo, x_b, x_a, box, lats, lons, grid_shape, attrs=None):
    """pseudo: run_analysis pseudo-obs groups {name: dict(y, s, iy, ix, op)} (superob tiles)"""
    import netCDF4 as nc
    if not pseudo:
        return None
    xb = tf.convert_to_tensor(x_b, tf.float32)
    xa = tf.convert_to_tensor(x_a, tf.float32)
    H, W = grid_shape
    ny, nx = H // int(box), W // int(box)
    path_nc = Path(path_nc)
    path_nc.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    with nc.Dataset(path_nc, "w") as ds:
        for k, v in (attrs or {}).items():
            ds.setncattr(k, str(v))
        ds.setncattr("superob_box_cells", int(box))
        ds.createDimension("tile_y", ny)
        ds.createDimension("tile_x", nx)
        for name, d in pseudo.items():
            ty, tx = d["iy"].numpy().astype(np.int64), d["ix"].numpy().astype(np.int64)
            y = d["y"].numpy().astype(np.float64)
            hb = d["op"](xb, d["iy"], d["ix"]).numpy().astype(np.float64)
            ha = d["op"](xa, d["iy"], d["ix"]).numpy().astype(np.float64)
            cy = np.clip(ty * box + box // 2, 0, H - 1)
            cx = np.clip(tx * box + box // 2, 0, W - 1)
            g = ds.createGroup(name)
            dim = f"Location_{name}"
            g.createDimension(dim, len(y))
            cols = dict(tileRow=ty.astype(np.int32), tileColumn=tx.astype(np.int32),
                        latitude=np.asarray(lats)[cy, cx].astype(np.float32),
                        longitude=np.asarray(lons)[cy, cx].astype(np.float32),
                        ObsValue=y, ObsError=d["s"].numpy(), hofx0=hb, hofx1=ha, ombg=y - hb, oman=y - ha)
            for c, a in cols.items():
                typ = "i4" if a.dtype.kind == "i" else "f4"
                var = g.createVariable(c, typ, (dim,))
                var[:] = a.astype(typ)
            for c in ("ObsValue", "hofx0", "hofx1", "ombg", "oman"):
                grid = np.full((ny, nx), np.nan, np.float32)
                grid[ty, tx] = cols[c]
                var = g.createVariable(f"{c}_grid", "f4", ("tile_y", "tile_x"), fill_value=np.float32(np.nan))
                var[:] = grid
            summary[name] = dict(n=len(y), omb_rms=float(np.sqrt(np.mean((y - hb) ** 2))) if len(y) else np.nan,
                                 oma_rms=float(np.sqrt(np.mean((y - ha) ** 2))) if len(y) else np.nan)
    return summary
