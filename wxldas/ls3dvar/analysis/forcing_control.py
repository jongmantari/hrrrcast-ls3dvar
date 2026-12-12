"""
ls3dvar/analysis/forcing_control.py

GFS forcing ("lateral boundary condition") control for LS-3DVar.

HRRRCast has no lateral boundary zone. The GFS forcing (pl vars at 250/500/850/1000 hPa
plus surface fields, interpolated to the whole HRRR grid, one time per lead hour) drives
the forecast everywhere. This module adds a large-scale correction df of that forcing to
the control vector and ties it to the analysis with a large-scale consistency term
(a "Jk" term in the ALADIN/AROME sense, except that the large-scale reference itself is
adjustable):

    v       = [ v_base | v_f ]                              one flat control vector
    df_i    = sigma_f,i * G_Lf( v_f,i )                     coarse grid, physical units
    Jb     += 1/2 |v_f|^2                                   (the solver's Jb already does this)
    Jc      = 1/2 w_c sum_i sum_cells | r_i |^2
    r_i     = ( P(x_phys,i) - P(f_phys,i) - P(df_i) - m_i ) / sigma_c,i

    P       low-pass: s x s box mean (coarse grid, TF avg_pool SAME), then a Gaussian with
            half power at cutoff_km (same sigma as cli/large_scale_blend.py)
    m_i     climatological P(HRRR analysis - GFS) from tools/forcing_bstats.py (0 if none).
            Without it, systematic GFS-vs-HRRR differences (terrain, PBL) would be "corrected"
            every cycle, pushing the forcing away from what HRRRCast was trained on.
    w_c     n_eff / n_cells, n_eff = domain area / (cutoff_km / 2)^2: each half-cutoff
            patch counts as about one independent comparison (times jc_scale)

Who yields is set by sigma_f against the analysis' own large-scale B:
    sigma_f -> 0     forcing fixed; Jc pulls the analysis toward GFS (a variational
                     version of cli/large_scale_blend.py; do not use both)
    sigma_f large    analysis kept; the forcing is corrected toward the analysis
The corrected forcing for the forecast:
    model_input[t, ..., g_i] += w(t) * Up(df_i) / std_gfs,i,    w(t) = exp(-|t - t0| / tau)

Pairs (config ls3dvar.forcing_control.pairs), physical units:
    {var: TMP, levels: [250, 500, 850], sigma_f: 1.0, sigma_c: 0.3}
    {var: T2M, sigma_f: 1.5, sigma_c: 0.5}
    {var: MSLMA, gfs: PRMSL, sigma_f: 150, sigma_c: 50}      (different GFS name)
HRRR levels that are not GFS levels (250) are interpolated linearly in log p.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy.ndimage import convolve1d

from ls3dvar.analysis.bmatrix import gaussian_kernel_1d, gaussian_smooth
from ls3dvar.cli.large_scale_blend import levels_of, logp_weights, names_of
from ls3dvar.hrrrcast.channels import resolve_name

# Placeholder magnitudes, NOT derived from data: replace them with the output of
# tools/forcing_bstats.py for your domain and season before drawing conclusions.
DEFAULT_PAIRS = [
    {"var": "TMP", "levels": [250, 500, 850], "sigma_f": 1.0, "sigma_c": 0.3},
    {"var": "UGRD", "levels": [250, 500, 850], "sigma_f": 2.0, "sigma_c": 0.7},
    {"var": "VGRD", "levels": [250, 500, 850], "sigma_f": 2.0, "sigma_c": 0.7},
    {"var": "HGT", "levels": [250, 500, 850], "sigma_f": 15.0, "sigma_c": 5.0},
    {"var": "T2M", "sigma_f": 1.5, "sigma_c": 0.5},
    {"var": "D2M", "sigma_f": 2.0, "sigma_c": 0.7},
    {"var": "UGRD10M", "sigma_f": 1.5, "sigma_c": 0.5},
    {"var": "VGRD10M", "sigma_f": 1.5, "sigma_c": 0.5},
]

DEFAULTS = {
    "enabled": False,
    "pairs": None,             # None -> DEFAULT_PAIRS
    "stride": 8,               # coarse grid (model cells); 8 = one latent cell
    "cutoff_km": 1000.0,       # low-pass half-power wavelength of P
    "corr_length_km": 500.0,   # kernel std of the forcing increment (B_f)
    "tau_hours": 6.0,          # decay of df with |t - t0| when written; null = constant
    "time_index": "auto",      # GFS time index valid at the analysis time, or an int
    "clim_file": None,         # tools/forcing_bstats.py output (m_i); null = no offset
    "jc_scale": 1.0,           # multiplies w_c
    "sigma_scale": 1.0,        # multiplies every sigma_f (sweep with --fc-sigma-scale)
}


def settings(cfg, args=None):
    """ls3dvar.forcing_control merged over DEFAULTS; command-line flags win.
    Off unless enabled (config enabled: true or --forcing-control); --no-forcing-control
    always turns it off. --fc-sigma-scale 0 is NOT off: Jc still pulls the analysis to GFS."""
    s = dict(DEFAULTS)
    s.update((cfg.get("ls3dvar", {}) or {}).get("forcing_control") or {})
    unknown = set(s) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"ls3dvar.forcing_control: unknown keys {sorted(unknown)}")
    if args is not None:
        if getattr(args, "forcing_control", False):
            s["enabled"] = True
        if getattr(args, "fc_clim", None):
            s["clim_file"] = args.fc_clim
        if getattr(args, "no_forcing_control", False):
            s["enabled"] = False
    if s["pairs"] is None:
        s["pairs"] = DEFAULT_PAIRS
    return s


# ----------------------------------------------------------------------------
# low-pass operator P (TF for the cost, numpy for the statistics tool; same numbers)
# ----------------------------------------------------------------------------
def lowpass_sigma_cells(cutoff_km, dx_km):
    """Gaussian std [model cells] with response 0.5 at wavelength cutoff_km."""
    return 0.1874 * float(cutoff_km) / float(dx_km)


def _fit_kernel(k, n, norm):
    """Truncate a centred kernel to radius <= n - 1 (symmetric padding needs it), renormalize."""
    r = (len(k) - 1) // 2
    if r > n - 1:
        k = np.asarray(k, np.float64)[r - (n - 1): r + n]
        k = k / (k.sum() if norm == "sum" else np.sqrt(np.sum(k ** 2)))
    return np.asarray(k, np.float32)


def sum_kernel_1d(sig):
    """mean-preserving Gaussian (sum k = 1), radius ceil(3 sig)"""
    if sig <= 0:
        return np.ones(1, np.float32)
    r = int(np.ceil(3 * sig))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sig) ** 2)
    return (k / k.sum()).astype(np.float32)


def coarse_shape(H, W, s):
    return -(-H // s), -(-W // s)


def pool_tf(f, s):
    """(1, H, W) -> (1, Hc, Wc) box mean, TF avg_pool SAME (padding excluded from the mean)"""
    if s <= 1:
        return f
    return tf.nn.avg_pool2d(f[..., None], ksize=s, strides=s, padding="SAME")[..., 0]


def pool_np(f, s):
    """numpy twin of pool_tf (same block offsets: TF puts the extra padding at the end)"""
    f = np.asarray(f, np.float64)
    if s <= 1:
        return f
    H, W = f.shape
    Hc, Wc = coarse_shape(H, W, s)
    ph, pw = Hc * s - H, Wc * s - W
    g = np.pad(f, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)), constant_values=np.nan)
    return np.nanmean(g.reshape(Hc, s, Wc, s), axis=(1, 3))


def smooth_np(f, k):
    if len(k) == 1:
        return f
    f = convolve1d(f, k, axis=0, mode="reflect")       # reflect == TF SYMMETRIC
    return convolve1d(f, k, axis=1, mode="reflect")


class LowPass:
    """P(f): pool by `stride`, then mean-preserving Gaussian on the coarse grid."""

    def __init__(self, grid_shape, stride, cutoff_km, dx_km):
        self.H, self.W = map(int, grid_shape)
        self.s = int(stride)
        self.Hc, self.Wc = coarse_shape(self.H, self.W, self.s)
        self.sig = lowpass_sigma_cells(cutoff_km, dx_km) / self.s
        self.k = _fit_kernel(sum_kernel_1d(self.sig), min(self.Hc, self.Wc), "sum")

    def coarse_tf(self, fc):
        """Gaussian part only, on a coarse field (1, Hc, Wc) -> (1, Hc, Wc)"""
        return gaussian_smooth(fc[..., None], self.k)[..., 0]

    def tf(self, f):
        return self.coarse_tf(pool_tf(f, self.s))

    def np(self, f):
        return smooth_np(pool_np(f, self.s), self.k.astype(np.float64))


# ----------------------------------------------------------------------------
# pairs: HRRR state channel(s) <-> GFS forcing channel
# ----------------------------------------------------------------------------
class Pair:
    def __init__(self, name, h_terms, g_ch, g_stats, sigma_f, sigma_c):
        self.name = name              # e.g. TMP_250, T2M
        self.h_terms = h_terms        # [(channel, weight, mean, std)]  (log-p interpolation)
        self.g_ch = int(g_ch)
        self.g_mu, self.g_sd = map(float, g_stats)
        self.sigma_f = float(sigma_f)
        self.sigma_c = float(sigma_c)

    def h_phys_tf(self, x):
        out = 0.0
        for ch, w, mu, sd in self.h_terms:
            out = out + w * (x[..., ch] * sd + mu)
        return out

    def h_phys_np(self, x):
        out = 0.0
        for ch, w, mu, sd in self.h_terms:
            out = out + w * (np.asarray(x[..., ch], np.float64) * sd + mu)
        return out

    def g_phys_np(self, f):
        return np.asarray(f[..., self.g_ch], np.float64) * self.g_sd + self.g_mu


def build_pairs(spec, hnames, gnames, stats, verbose=True):
    """spec: list of {var, [gfs], [levels], sigma_f, sigma_c} -> [Pair]. Missing channels skipped."""
    pairs = []
    for e in spec:
        var = str(e["var"])
        gvar = str(e.get("gfs", var))
        sf, sc = float(e.get("sigma_f", 0.0)), float(e["sigma_c"])
        if sc <= 0:
            raise SystemExit(f"forcing_control pair {var}: sigma_c must be > 0")
        if e.get("levels"):
            hl = levels_of(hnames, var)
            for p in e["levels"]:
                gname, name = f"{gvar}_{int(p)}", f"{var}_{int(p)}"
                if not hl or gname not in gnames or not (hl[0] <= p <= hl[-1]):
                    if verbose:
                        print(f"  forcing_control: skip {name} (hrrr levels {hl[:1]}..{hl[-1:]}, "
                              f"gfs has {gname}: {gname in gnames})")
                    continue
                j0, j1, w = logp_weights(p, hl)
                terms = []
                for j, ww in ((j0, w), (j1, 1.0 - w)):
                    if ww == 0.0:
                        continue
                    nm = f"{var}_{int(hl[j])}"
                    mu, sd = stats.get(nm)
                    terms.append((hnames.index(nm), float(ww), mu, sd))
                pairs.append(Pair(name, terms, gnames.index(gname),
                                  stats.get(gname, gfs=True), sf, sc))
                pairs[-1].gvar = gvar
        else:
            try:
                hn = resolve_name(hnames, var)
            except KeyError:
                hn = None
            if hn is None or gvar not in gnames:
                if verbose:
                    print(f"  forcing_control: skip {var} (hrrr: {hn}, gfs {gvar}: {gvar in gnames})")
                continue
            mu, sd = stats.get(hn)
            pairs.append(Pair(hn, [(hnames.index(hn), 1.0, mu, sd)], gnames.index(gvar),
                              stats.get(gvar, gfs=True), sf, sc))
            pairs[-1].gvar = gvar
    if not pairs:
        raise SystemExit("forcing_control: no usable pairs (check names / levels)")
    return pairs


def select_time_index(x, gx, pairs, stride=8, choice="auto"):
    """GFS time index valid at the analysis time: closest to x in normalized rms (as large_scale_blend)."""
    if str(choice) != "auto":
        return int(choice), None
    xs = np.asarray(x[0, ::stride, ::stride])
    scores = []
    for t in range(gx.shape[0]):
        ft = np.asarray(gx[t, ::stride, ::stride])
        scores.append(float(np.sqrt(np.mean([np.mean(((p.h_phys_np(xs) - p.g_phys_np(ft)) / p.g_sd) ** 2)
                                             for p in pairs]))))
    return int(np.argmin(scores)), scores


# ----------------------------------------------------------------------------
# forcing control + consistency term
# ----------------------------------------------------------------------------
class ForcingControl:
    """
    x_b   (1, H, W, C)   background state (normalized), only for reporting
    gx    (T, H, W, Cg)  GFS forcing npz model_input (GFS-normalized)
    pairs [Pair]
    """

    def __init__(self, gx, pairs, dx_km, stride=8, cutoff_km=1000.0, corr_length_km=500.0,
                 t0=0, tau_hours=6.0, clim=None, jc_scale=1.0, sigma_scale=1.0):
        self.gx = gx
        self.t0 = int(t0)
        self.tau = None if tau_hours in (None, 0) else float(tau_hours)
        self.pairs = pairs
        H, W = gx.shape[1:3]
        self.lp = LowPass((H, W), stride, cutoff_km, dx_km)
        Hc, Wc = self.lp.Hc, self.lp.Wc
        self.dx_km, self.cutoff_km, self.corr_length_km = float(dx_km), float(cutoff_km), float(corr_length_km)
        self.sigma_scale = float(sigma_scale)

        # Jc weight: one comparison per (cutoff/2)^2 patch
        half = self.cutoff_km / 2.0
        n_eff = max(1.0, (H * dx_km / half) * (W * dx_km / half))
        self.w_c = float(jc_scale) * min(1.0, n_eff / (Hc * Wc))

        # constant part of every residual: P(f_phys) + m   (coarse, physical units)
        f0 = np.asarray(gx[self.t0])
        self.const = []
        self.clim_used = clim is not None
        for p in pairs:
            c = self.lp.np(p.g_phys_np(f0))
            if clim is not None:
                key = f"m_{p.name}"
                if key not in clim:
                    raise SystemExit(f"forcing_control clim file: no {key}")
                m = np.asarray(clim[key], np.float64)
                if m.shape != c.shape:
                    raise SystemExit(f"forcing_control clim {key}: shape {m.shape} != coarse grid {c.shape} "
                                     "(same stride / grid as forcing_bstats?)")
                c = c + m
            self.const.append(tf.constant(c[None].astype(np.float32)))

        # controlled pairs (sigma_f > 0)
        self.ctrl = [i for i, p in enumerate(pairs) if p.sigma_f * self.sigma_scale > 0]
        self.amp = np.array([pairs[i].sigma_f * self.sigma_scale for i in self.ctrl], np.float32)
        self.kf = _fit_kernel(gaussian_kernel_1d(self.corr_length_km / dx_km / self.lp.s),
                              min(Hc, Wc), "sq")
        self.size = Hc * Wc * len(self.ctrl)

    # ---- increments ---------------------------------------------------------
    def df_coarse(self, v_f):
        """(1, Hc, Wc, n_ctrl) physical units"""
        n = len(self.ctrl)
        if n == 0:
            return None
        v = tf.reshape(tf.convert_to_tensor(v_f, tf.float32), (1, self.lp.Hc, self.lp.Wc, n))
        return gaussian_smooth(v, self.kf) * tf.constant(self.amp)

    # ---- cost ----------------------------------------------------------------
    def residuals(self, x, v_f):
        """list of (1, Hc, Wc) residuals r_i (dimensionless), same order as pairs"""
        x = tf.convert_to_tensor(x, tf.float32)
        df = self.df_coarse(v_f)
        out = []
        for i, p in enumerate(self.pairs):
            d = self.lp.tf(p.h_phys_tf(x)) - self.const[i]
            if df is not None and i in self.ctrl:
                d = d - self.lp.coarse_tf(df[..., self.ctrl.index(i)])
            out.append(d / p.sigma_c)
        return out

    def cost(self, x, v_f):
        r = tf.concat([tf.reshape(q, [-1]) for q in self.residuals(x, v_f)], 0) * np.sqrt(self.w_c)
        return 0.5 * tf.reduce_sum(tf.square(r)), r

    # ---- output --------------------------------------------------------------
    def report(self, x_b, x_a, v_f):
        """per pair: rms large-scale mismatch (physical) before / after, rms df"""
        zero = tf.zeros([self.size], tf.float32)
        rb = self.residuals(x_b, zero)
        ra = self.residuals(x_a, v_f)
        df = self.df_coarse(v_f)
        rows = []
        for i, p in enumerate(self.pairs):
            dfi = (float(tf.sqrt(tf.reduce_mean(tf.square(df[..., self.ctrl.index(i)]))))
                   if df is not None and i in self.ctrl else 0.0)
            rows.append(dict(pair=p.name,
                             mismatch_b=float(tf.sqrt(tf.reduce_mean(tf.square(rb[i])))) * p.sigma_c,
                             mismatch_a=float(tf.sqrt(tf.reduce_mean(tf.square(ra[i])))) * p.sigma_c,
                             df_rms=dfi,
                             df_mean=(float(tf.reduce_mean(df[..., self.ctrl.index(i)]))
                                      if df is not None and i in self.ctrl else 0.0)))
        return rows

    def weights(self, T):
        t = np.arange(T)
        if self.tau is None:
            return np.ones(T)
        return np.exp(-np.abs(t - self.t0) / self.tau)

    def write(self, gfs_npz, v_f, path, info=""):
        """copy of the GFS npz with model_input[t] += w(t) * Up(df) / std_gfs"""
        out = {k: gfs_npz[k] for k in gfs_npz.files}
        mi = np.array(out["model_input"], np.float32, copy=True)
        df = self.df_coarse(v_f)
        w = self.weights(mi.shape[0])
        if df is not None:
            up = tf.image.resize(df, mi.shape[1:3], method="bilinear").numpy()[0]
            for k, i in enumerate(self.ctrl):
                p = self.pairs[i]
                inc = (up[..., k] / p.g_sd).astype(np.float32)
                for t in range(mi.shape[0]):
                    mi[t, ..., p.g_ch] += np.float32(w[t]) * inc
        out["model_input"] = mi.astype(gfs_npz["model_input"].dtype)
        out["forcing_control_info"] = np.array(
            f"t0={self.t0} tau_h={self.tau} stride={self.lp.s} cutoff_km={self.cutoff_km:g} "
            f"Lf_km={self.corr_length_km:g} sigma_scale={self.sigma_scale:g} "
            f"pairs={[self.pairs[i].name for i in self.ctrl]} clim={self.clim_used} {info}")
        np.savez(path, **out)
        return path

    def summary(self):
        return (f"pairs={len(self.pairs)} controlled={len(self.ctrl)} sigma_scale={self.sigma_scale:g}  "
                f"coarse {self.lp.Hc}x{self.lp.Wc} (stride {self.lp.s})  "
                f"P cutoff {self.cutoff_km:g} km (sigma {self.lp.sig:.2f} coarse cells)  "
                f"B_f L {self.corr_length_km:g} km  w_c={self.w_c:.4f}  control size={self.size:,}  "
                f"GFS t0={self.t0}  clim offsets: {'yes' if self.clim_used else 'no'}")


class ForcingAugmentedRuntime:
    """
    Wraps a pca / blocks control runtime: v = [v_base | v_f], Jb = 1/2 |v|^2.
    forecast_only(v) is the base analysis state (the forcing does not change x at analysis
    time); the solver adds extra_terms(v, x) = {"fc": (Jc, r)} to J.
    """

    def __init__(self, base, fc, base_shape):
        self.base = base
        self.fc = fc
        self.base_shape = tuple(int(n) for n in base_shape)
        self.n_base = int(np.prod(self.base_shape))
        self.size = self.n_base + fc.size

    @property
    def control_shape(self):
        return (self.size,)

    def split(self, v):
        v = tf.reshape(tf.convert_to_tensor(v, tf.float32), [-1])
        return tf.reshape(v[:self.n_base], self.base_shape), v[self.n_base:]

    def to_latent(self, v):
        vb, _ = self.split(v)
        return self.base.to_latent(vb) if hasattr(self.base, "to_latent") else vb

    def forecast_only(self, v, state):
        vb, _ = self.split(v)
        return self.base.forecast_only(vb, state)

    analysis_state = forecast_only

    def forcing_part(self, v):
        return self.split(v)[1]

    def extra_terms(self, v, x):
        J, r = self.fc.cost(x, self.forcing_part(v))
        return {"fc": (J, r)}
