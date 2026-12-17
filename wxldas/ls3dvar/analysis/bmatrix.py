# ls3dvar/analysis/bmatrix.py  (extracted from mantari/ls3dvar/latent_bmatrix.py)
"""
Background-error structures for LS-3DVar control vectors.

control_vector: blocks   state-space blocks only (latent state stays at z_b)
control_vector: pca      structured latent B, optionally plus state-space blocks (hybrid)

Structured latent B (LatentBMatrix):

    dz = sigma_b * B_z^(1/2) v_z,      B_z^(1/2) v = G_L( v @ (Lambda^(1/2) E) )

    v_z     (1, ny, nx, k)   control, Jb = 1/2 |v|^2
    E       (k, C)           leading channel EOFs of the background latent (C = 256)
    Lambda  (k,)             their variances
    G_L                      Gaussian horizontal smoother, std = L latent cells,
                             normalized so sum(kernel^2) = 1 (white noise keeps
                             unit variance)  -> spreads increments spatially

E / Lambda come from an SVD of the background latent itself (ny*nx grid points as
samples x C channels, centred per channel, not standardized), recomputed every
cycle, the same construction as mantari/pca.py LatentPCA. Optionally a fixed basis
is saved / loaded (eof_file), e.g. one computed from NMC or lagged differences.

Hybrid (HybridControlRuntime, one flat control vector):

    v = [ v_z (1, ny, nx, k) | v_1 (1, H, W, 1) | v_2 ... ]

    z     = z_b + sigma_b * B_z^(1/2) v_z
    x(v)  = x_b + [D(z) - D(z_b)] + sum_i e_{c_i} * sigma_i * G_{L_i}(v_i)
    Jb    = 1/2 |v|^2

Optional latent land/sea weight (latent_weight, (1, H, W, C)): the decoded latent increment is
scaled per grid point and channel,  x = x_b + W * [D(z) - D(z_b)] + blocks,  with
W = s + (1 - s) * smooth(land) on the chosen channels (s = latent_sea_weight) and 1 elsewhere.
s = 1 (default) is off. It damps latent increments over open water, where surface obs can't
constrain them, while keeping them over land and near the coast.

blocks: list of (channel_index, sigma_normalized, corr_length_cells, name[, mask]).
Each block is a variance-preserving Gaussian-correlated field on the model grid added
to one channel (e.g. PRES, T2M, D2M, U10, V10, REFC). Optional mask (H, W) in [0, 1]
multiplies the block's standard deviation (e.g. land fraction). bmat=None -> blocks only.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tensorflow as tf


# ----------------------------------------------------------------------------
# channel EOFs
# ----------------------------------------------------------------------------
def channel_eofs(latent_b, nmodes):
    """EOFs across channels of one latent state: grid points are the samples.
    Returns E (k, C) float32, Lambda (k,) float32, fraction of variance kept."""
    X = np.asarray(latent_b, np.float64)[0].reshape(-1, latent_b.shape[-1])
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    lam = s ** 2 / (X.shape[0] - 1)
    nmodes = min(int(nmodes), vt.shape[0])
    frac = lam[:nmodes].sum() / lam.sum()
    return vt[:nmodes].astype(np.float32), lam[:nmodes].astype(np.float32), float(frac)


def save_eofs(path, E, lam, frac, **meta):
    """Write EOFs to an npz: E (k, C), lam (k,), var_frac, plus any **meta as extra arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, E=np.asarray(E, np.float32), lam=np.asarray(lam, np.float32),
             var_frac=np.float64(frac), **{k: np.asarray(v) for k, v in meta.items()})
    return path


def load_eofs(path, nmodes, n_channels):
    """
    Read an EOF npz written by save_eofs, check it has n_channels channels, keep the first nmodes. Returns
    (E, lam, var_frac).
    """
    z = np.load(path, allow_pickle=False)
    E, lam = np.asarray(z["E"], np.float32), np.asarray(z["lam"], np.float32)
    if E.shape[1] != n_channels:
        raise ValueError(f"{path}: EOFs have {E.shape[1]} channels, latent has {n_channels}")
    if E.shape[0] < nmodes:
        raise ValueError(f"{path}: {E.shape[0]} modes stored, nmodes={nmodes} requested")
    frac = float(z["var_frac"]) if "var_frac" in z.files else float("nan")
    if E.shape[0] > nmodes and np.isfinite(frac):
        frac = frac * lam[:nmodes].sum() / lam.sum()
    return E[:nmodes], lam[:nmodes], frac


# ----------------------------------------------------------------------------
# Gaussian horizontal correlation
# ----------------------------------------------------------------------------
def gaussian_kernel_1d(L):
    """
    1-D Gaussian of standard deviation L cells, normalized so the sum of squares is 1: smoothing white noise
    keeps unit variance.
    """
    if L <= 0:
        return np.ones(1, np.float32)
    r = int(np.ceil(3 * L))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / L) ** 2)
    k /= np.sqrt(np.sum(k ** 2))          # 1D: sum k^2 = 1; 2D separable -> also 1
    return k.astype(np.float32)


def gaussian_smooth(v, k1):
    """Separable Gaussian along y and x of a (1, ny, nx, k) field.
    k1: 1D kernel (normalized sum k^2 = 1 -> variance preserving)."""
    r = (len(k1) - 1) // 2
    if r == 0:
        return v
    ky = tf.constant(np.asarray(k1, np.float32).reshape(-1, 1, 1, 1))
    kx = tf.constant(np.asarray(k1, np.float32).reshape(1, -1, 1, 1))
    f = tf.transpose(v, [3, 1, 2, 0])                      # (k, ny, nx, 1)
    f = tf.pad(f, [[0, 0], [r, r], [0, 0], [0, 0]], mode="SYMMETRIC")
    f = tf.nn.conv2d(f, ky, strides=1, padding="VALID")
    f = tf.pad(f, [[0, 0], [0, 0], [r, r], [0, 0]], mode="SYMMETRIC")
    f = tf.nn.conv2d(f, kx, strides=1, padding="VALID")
    return tf.transpose(f, [3, 1, 2, 0])


def latent_weight_field(land, sea_weight, taper_cells, channels, n_channels):
    """(1, H, W, C) weight on the decoded latent increment: s + (1 - s) * smooth(land) on
    `channels`, 1 on the other channels. land: (H, W) in [0, 1]; taper_cells: Gaussian std
    [model cells] that softens the coast. None when sea_weight >= 1 (off)."""
    s = float(sea_weight)
    if s >= 1.0 or not channels:
        return None
    land = np.clip(np.asarray(land, np.float32), 0.0, 1.0)
    if taper_cells and taper_cells > 0:
        r = int(np.ceil(3 * taper_cells))
        x = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / taper_cells) ** 2)
        k = (k / k.sum()).astype(np.float32)               # sum 1: keeps 0..1 range
        land = gaussian_smooth(tf.constant(land[None, :, :, None]), k).numpy()[0, :, :, 0]
    w2 = s + (1.0 - s) * np.clip(land, 0.0, 1.0)
    w = np.ones((1,) + land.shape + (int(n_channels),), np.float32)
    for c in channels:
        w[0, :, :, int(c)] = w2
    return w


# ----------------------------------------------------------------------------
# structured latent B
# ----------------------------------------------------------------------------
class LatentBMatrix:
    """
    latent_b: (1, ny, nx, C) background latent.
    eof_file: optional .npz (E, lam[, var_frac]) to use instead of this cycle's EOFs.
    eof_save: optional path: write this cycle's EOFs there (ignored with eof_file).
    Environment fallbacks: LS3DVAR_EOF_FILE, LS3DVAR_EOF_SAVE.
    """

    def __init__(self, latent_b, nmodes=65, corr_length=2.0, eof_file=None, eof_save=None):
        """
        EOFs from eof_file, else from latent_b (and written to eof_save if given); smoothing kernel of
        corr_length latent cells.
        """
        self.shape = tuple(latent_b.shape)                 # (1, ny, nx, C)
        self.nmodes = int(nmodes)
        self.corr_length = float(corr_length)
        eof_file = eof_file or os.environ.get("LS3DVAR_EOF_FILE") or None
        eof_save = eof_save or os.environ.get("LS3DVAR_EOF_SAVE") or None
        if eof_file:
            E, lam, self.var_frac = load_eofs(eof_file, self.nmodes, self.shape[-1])
            self.source = f"file {eof_file}"
        else:
            E, lam, self.var_frac = channel_eofs(latent_b, self.nmodes)
            self.source = "background latent (this cycle)"
            if eof_save:
                save_eofs(eof_save, E, lam, self.var_frac)
                self.source += f", saved to {eof_save}"
        self.nmodes = E.shape[0]
        self.E, self.lam = E, lam
        self.W = tf.constant(np.sqrt(lam)[:, None] * E)   # (k, C)
        self.k1 = gaussian_kernel_1d(self.corr_length)

    @property
    def control_shape(self):
        """Shape of the latent control v: (1, ny, nx, nmodes)."""
        return (1, self.shape[1], self.shape[2], self.nmodes)

    def smooth(self, v):
        """Separable Gaussian on each mode field. v: (1, ny, nx, k)"""
        return gaussian_smooth(v, self.k1)

    def sqrt_apply(self, v):
        """B^(1/2) v -> latent increment (1, ny, nx, C)"""
        return tf.einsum("byxk,kc->byxc", self.smooth(v), self.W)

    def summary(self):
        """One-line description (modes, variance kept, L, control size, EOF source) for the log."""
        ny, nx = self.shape[1:3]
        return (f"nmodes={self.nmodes} of C={self.shape[-1]} (variance kept {100 * self.var_frac:.1f}%)  "
                f"L={self.corr_length:g} latent cells (~{8 * self.corr_length:g} model cells)  "
                f"control size={ny * nx * self.nmodes:,}  EOFs: {self.source}")


class ControlSpaceRuntime:
    """v -> z = z_b + sigma_b * B^(1/2) v -> x(z). Drop-in for the solver (latent only)."""

    def __init__(self, base_runtime, bmat, latent_b, sigma_b, latent_weight=None, x_b=None):
        """
        base_runtime: AnalysisStateRuntimeTF; bmat: LatentBMatrix; sigma_b: latent scale; latent_weight
        (optional, with x_b): weight field that damps the decoded increment, e.g. over open water.
        """
        self.base = base_runtime
        self.bmat = bmat
        self.latent_b = tf.convert_to_tensor(latent_b, tf.float32)
        self.sigma_b = float(sigma_b)
        self.latent_weight, self.x_b = _weight_setup(base_runtime, latent_weight, x_b)

    def to_latent(self, v):
        """z = z_b + sigma_b B^(1/2) v."""
        v = tf.convert_to_tensor(v, tf.float32)
        return self.latent_b + self.sigma_b * self.bmat.sqrt_apply(v)

    def forecast_only(self, v, state):
        """
        Analysis state x(z(v)), with the optional latent weight applied to the increment. Also available as
        analysis_state.
        """
        x = self.base.analysis_state(self.to_latent(v), state)
        return _weighted(x, self.x_b, self.latent_weight)

    analysis_state = forecast_only


def _weight_setup(base, latent_weight, x_b):
    """
    Weight tensor and the x_b it applies to (taken from the base runtime when not given); (None, None)
    without a weight.
    """
    if latent_weight is None:
        return None, None
    xb = x_b if x_b is not None else getattr(base, "x_b", None)
    if xb is None:
        raise ValueError("latent_weight needs x_b (the decoded background)")
    return tf.constant(np.asarray(latent_weight, np.float32)), tf.convert_to_tensor(xb, tf.float32)


def _weighted(x, x_b, w):
    """x_b + w (x - x_b), or x when w is None."""
    return x if w is None else x_b + w * (x - x_b)


class HybridControlRuntime:
    """Latent (structured B) + state-space blocks in one flat control vector; see module doc."""

    def __init__(self, base_runtime, bmat, latent_b, sigma_b, blocks,
                 grid_shape, n_channels, latent_weight=None, x_b=None):
        """
        Latent part as ControlSpaceRuntime (bmat may be None for blocks only); blocks: (channel, sigma, L,
        name[, mask]) each adding one smoothed grid field to one channel; grid_shape (H, W) and n_channels
        of the state.
        """
        self.base = base_runtime
        self.latent_weight, self.x_b = _weight_setup(base_runtime, latent_weight, x_b)
        self.bmat = bmat
        self.latent_b = tf.convert_to_tensor(latent_b, tf.float32)
        self.sigma_b = float(sigma_b)
        self.H, self.W = int(grid_shape[0]), int(grid_shape[1])
        self.blocks = []
        for blk in blocks:
            ch, sig, L, name = blk[:4]
            mask = blk[4] if len(blk) > 4 else None
            e = np.zeros((1, 1, 1, n_channels), np.float32)
            e[..., ch] = 1.0
            amp = float(sig) if mask is None else tf.constant(
                (float(sig) * np.asarray(mask, np.float32))[None, :, :, None])
            self.blocks.append(dict(ch=ch, sigma=amp, k1=gaussian_kernel_1d(float(L)),
                                    e=tf.constant(e), L=float(L), name=name,
                                    masked=mask is not None))
        self.n_z = int(np.prod(bmat.control_shape)) if bmat is not None else 0
        self.n_blk = self.H * self.W
        self.size = self.n_z + self.n_blk * len(self.blocks)

    @property
    def control_shape(self):
        """Shape of the flat control vector: (n_z + number of blocks * H * W,)."""
        return (self.size,)

    def _parts(self, v):
        """
        Split the flat control into v_z (latent part, None when there is none) and one (1, H, W, 1) field
        per block.
        """
        v = tf.reshape(tf.convert_to_tensor(v, tf.float32), [-1])
        v_z = tf.reshape(v[:self.n_z], self.bmat.control_shape) if self.n_z else None
        fields = []
        for i in range(len(self.blocks)):
            a = self.n_z + i * self.n_blk
            fields.append(tf.reshape(v[a:a + self.n_blk], (1, self.H, self.W, 1)))
        return v_z, fields

    def to_latent(self, v):
        """z = z_b + sigma_b B^(1/2) v_z (z_b when there is no latent part)."""
        v_z, _ = self._parts(v)
        if v_z is None:
            return self.latent_b
        return self.latent_b + self.sigma_b * self.bmat.sqrt_apply(v_z)

    def block_increment(self, v):
        """sum of direct channel increments, normalized units (1, H, W, C)"""
        _, fields = self._parts(v)
        inc = 0.0
        for b, f in zip(self.blocks, fields):
            inc = inc + b["sigma"] * gaussian_smooth(f, b["k1"]) * b["e"]
        return inc

    def forecast_only(self, v, state):
        """
        Analysis state: decoded latent part (weighted) plus the block increments. Also available as
        analysis_state. Without a latent part (blocks only) the latent stays at z_b, whose anchored decode
        is x_b (checked by run_analysis), so x_b is used directly and the decoder is not run.
        """
        if not self.n_z:
            x = tf.convert_to_tensor(self.base.x_b, tf.float32)
        else:
            x = self.base.analysis_state(self.to_latent(v), state)
            x = _weighted(x, self.x_b, self.latent_weight)
        return x + self.block_increment(v) if self.blocks else x

    analysis_state = forecast_only
