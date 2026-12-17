"""
Unit tests for ls3dvar/analysis/bmatrix.py (no model weights, CPU is fine). Run with

    python -m ls3dvar.tests.test_bmatrix        or        pytest ls3dvar/tests/test_bmatrix.py
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import tensorflow as tf

from ls3dvar.analysis.bmatrix import (
    ControlSpaceRuntime, HybridControlRuntime, LatentBMatrix, channel_eofs,
    gaussian_kernel_1d, gaussian_smooth, latent_weight_field, load_eofs, save_eofs,
)

NY, NX, C = 12, 10, 16          # latent grid (real: ~33 x 30 x 256)
H, W = 8 * NY, 8 * NX           # model grid
NCH = 5                         # model channels


def _latent(seed=0):
    """Synthetic latent (1, NY, NX, C): 4 dominant cross-channel modes plus small noise."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(4, C))                         # 4 dominant cross-channel modes
    z = rng.normal(size=(NY * NX, 4)) @ mix + 0.1 * rng.normal(size=(NY * NX, C))
    return z.reshape(1, NY, NX, C).astype(np.float32)


class FakeRuntime:
    """x(z) = x_b + linear 'decode' of (z - z_b): stands in for AnalysisStateRuntimeTF"""

    def __init__(self, latent_b):
        """Background latent, zero x_b, and a random linear map P from latent channels to state channels."""
        self.zb = tf.constant(latent_b)
        self.x_b = tf.zeros((1, H, W, NCH))
        self.P = tf.constant(np.random.default_rng(1).normal(size=(C, NCH)).astype(np.float32))

    def analysis_state(self, z, state):
        """Linear 'decode' of z - z_b: project with P and upsample by nearest neighbour."""
        dz = tf.einsum("byxc,ck->byxk", z - self.zb, self.P)
        return tf.image.resize(dz, (H, W), method="nearest")


def test_channel_eofs():
    """
    channel_eofs: orthonormal EOFs, eigenvalues in descending order, the 4 dominant modes carry over 90
    percent of the variance, all modes 100 percent, nmodes capped at C.
    """
    zb = _latent()
    E, lam, frac = channel_eofs(zb, 6)
    assert E.shape == (6, C) and lam.shape == (6,)
    np.testing.assert_allclose(E @ E.T, np.eye(6), atol=1e-5)
    assert np.all(np.diff(lam) <= 1e-6) and 0.9 < frac <= 1.0      # 4 dominant modes
    _, _, frac_all = channel_eofs(zb, C)
    assert abs(frac_all - 1.0) < 1e-6
    E2, _, _ = channel_eofs(zb, 10 * C)                             # nmodes capped at C
    assert E2.shape[0] == C


def test_smoother_preserves_variance():
    """
    gaussian_kernel_1d has unit sum of squares, so smoothing white noise keeps unit variance; L = 0 leaves
    the field unchanged.
    """
    k = gaussian_kernel_1d(2.0)
    assert abs(np.sum(k ** 2) - 1.0) < 1e-6
    v = tf.constant(np.random.default_rng(2).normal(size=(1, 200, 200, 1)).astype(np.float32))
    s = gaussian_smooth(v, k).numpy()[0, 20:-20, 20:-20, 0]
    assert abs(s.var() - 1.0) < 0.15
    assert gaussian_smooth(v, gaussian_kernel_1d(0)) is v


def test_latent_bmatrix_and_eof_file():
    """
    LatentBMatrix: control shape, B^(1/2) is linear, EOFs written with eof_save and read with eof_file (or
    LS3DVAR_EOF_FILE) give the same B, a channel-count mismatch raises.
    """
    zb = _latent()
    b = LatentBMatrix(zb, nmodes=6, corr_length=1.0)
    assert b.control_shape == (1, NY, NX, 6)
    v = np.random.default_rng(3).normal(size=b.control_shape).astype(np.float32)
    dz = b.sqrt_apply(tf.constant(v)).numpy()
    assert dz.shape == zb.shape
    np.testing.assert_allclose(b.sqrt_apply(tf.constant(2 * v)).numpy(), 2 * dz, rtol=1e-5, atol=1e-5)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "eofs.npz")
        b_save = LatentBMatrix(zb, nmodes=6, corr_length=1.0, eof_save=f)
        assert os.path.exists(f) and "saved" in b_save.source
        b2 = LatentBMatrix(_latent(seed=9), nmodes=4, corr_length=1.0, eof_file=f)  # other z_b, file wins
        assert b2.nmodes == 4 and "file" in b2.source
        np.testing.assert_allclose(b2.W.numpy(), b.W.numpy()[:4], rtol=1e-6)
        os.environ["LS3DVAR_EOF_FILE"] = f
        try:
            assert "file" in LatentBMatrix(zb, nmodes=6).source
        finally:
            del os.environ["LS3DVAR_EOF_FILE"]
        E, lam, _ = load_eofs(f, 6, C)
        save_eofs(os.path.join(d, "x.npz"), E, lam, 0.5)
        try:
            load_eofs(f, 6, C + 1)
            raise AssertionError("channel mismatch not caught")
        except ValueError:
            pass


def test_control_space_runtime():
    """ControlSpaceRuntime is anchored: v = 0 gives x = x_b."""
    zb = _latent()
    b = LatentBMatrix(zb, nmodes=6, corr_length=1.0)
    cs = ControlSpaceRuntime(FakeRuntime(zb), b, zb, sigma_b=2.0)
    x0 = cs.analysis_state(tf.zeros(b.control_shape), None).numpy()
    assert np.abs(x0).max() == 0.0                     # v = 0 -> background


def _blocks():
    """Two test blocks: T2M with a land mask on the left half of the grid, and PRES unmasked."""
    land = np.zeros((H, W), np.float32)
    land[:, : W // 2] = 1.0
    return [(1, 0.5, 3.0, "T2M@land", land), (3, 0.2, 2.0, "PRES")]


def test_hybrid_split_and_gradient():
    """
    HybridControlRuntime splits the control into latent and block parts, masks the land block, and gives
    gradients through both parts.
    """
    zb = _latent()
    b = LatentBMatrix(zb, nmodes=6, corr_length=1.0)
    hy = HybridControlRuntime(FakeRuntime(zb), b, zb, 3.0, _blocks(), (H, W), NCH)
    n_z = NY * NX * 6
    assert hy.n_z == n_z and hy.control_shape == (n_z + 2 * H * W,)
    rng = np.random.default_rng(4)

    v = np.zeros(hy.control_shape, np.float32)
    assert np.abs(hy.analysis_state(v, None).numpy()).max() == 0.0

    v_blk = v.copy()
    v_blk[n_z:] = rng.normal(size=2 * H * W)           # blocks only: latent untouched
    x = hy.analysis_state(v_blk, None).numpy()
    np.testing.assert_array_equal(hy.to_latent(v_blk).numpy(), zb)
    assert np.abs(x[..., [0, 2, 4]]).max() == 0.0      # only channels 1 and 3 move
    assert np.abs(x[0, :, W // 2 + 10:, 1]).max() == 0.0   # land mask (beyond smoothing reach)

    v_z = v.copy()
    v_z[:n_z] = rng.normal(size=n_z)                   # latent only: all channels can move
    x = hy.analysis_state(v_z, None).numpy()
    assert np.all(np.abs(x).reshape(-1, NCH).max(axis=0) > 0)

    vt = tf.Variable(rng.normal(size=hy.control_shape).astype(np.float32))
    with tf.GradientTape() as tape:
        J = 0.5 * tf.reduce_sum(vt ** 2) + 0.5 * tf.reduce_sum(hy.analysis_state(vt, None) ** 2)
    g = tape.gradient(J, vt).numpy()
    assert np.all(np.isfinite(g)) and np.abs(g[:n_z]).max() > 0 and np.abs(g[n_z:]).max() > 0


def test_blocks_only_unchanged():
    """With bmat None the hybrid has only block controls, leaves the latent at z_b and uses x_b directly."""
    zb = _latent()
    hy = HybridControlRuntime(FakeRuntime(zb), None, zb, 0.0, _blocks(), (H, W), NCH)
    assert hy.n_z == 0 and hy.control_shape == (2 * H * W,)
    v = np.random.default_rng(5).normal(size=hy.control_shape).astype(np.float32)
    np.testing.assert_array_equal(hy.to_latent(v).numpy(), zb)
    # the state is x_b plus the block increments (no decode), and gradients reach the block controls
    x = hy.forecast_only(tf.constant(v), None)
    np.testing.assert_allclose(x.numpy(), (hy.base.x_b + hy.block_increment(tf.constant(v))).numpy(), atol=1e-6)
    vv = tf.Variable(v)
    with tf.GradientTape() as tape:
        s = tf.reduce_sum(hy.forecast_only(vv, None) ** 2)
    g = tape.gradient(s, vv)
    assert g is not None and float(tf.norm(g)) > 0


def test_latent_sea_weight():
    """
    latent_weight_field: off at weight 1, land 1 and sea `weight` on the masked channels only, and a
    monotone coastal taper.
    """
    land = np.zeros((H, W), np.float32)
    land[:, : W // 2] = 1.0
    assert latent_weight_field(land, 1.0, 5, [1], NCH) is None            # off
    w = latent_weight_field(land, 0.2, 0, [1, 2], NCH)                    # no taper
    assert w.shape == (1, H, W, NCH)
    np.testing.assert_allclose(w[0, :, 0, 1], 1.0)                        # land
    np.testing.assert_allclose(w[0, :, -1, 2], 0.2)                       # sea
    np.testing.assert_allclose(w[..., [0, 3, 4]], 1.0)                    # other channels
    wt = latent_weight_field(land, 0.2, 4, [1], NCH)[0, H // 2, :, 1]     # tapered coast
    assert np.all(np.diff(wt) <= 1e-6) and 0.2 - 1e-5 <= wt.min() and wt.max() <= 1 + 1e-5
    assert 0.25 < wt[W // 2] < 0.95

    zb = _latent()
    b = LatentBMatrix(zb, nmodes=6, corr_length=1.0)
    rt = FakeRuntime(zb)
    off = HybridControlRuntime(rt, b, zb, 3.0, _blocks(), (H, W), NCH)
    on = HybridControlRuntime(rt, b, zb, 3.0, _blocks(), (H, W), NCH,
                              latent_weight=latent_weight_field(land, 0.0, 0, [1, 2], NCH))
    n_z = NY * NX * 6
    v = np.zeros(on.control_shape, np.float32)
    v[:n_z] = np.random.default_rng(6).normal(size=n_z)                  # latent part only
    x_off, x_on = off.analysis_state(v, None).numpy(), on.analysis_state(v, None).numpy()
    sea = slice(W // 2, None)
    assert np.abs(x_on[0, :, sea, 1:3]).max() == 0.0                      # sea weight 0
    np.testing.assert_allclose(x_on[0, :, : W // 2], x_off[0, :, : W // 2], atol=1e-6)  # land same
    np.testing.assert_allclose(x_on[..., [0, 3, 4]], x_off[..., [0, 3, 4]], atol=1e-6)
    v2 = np.zeros(on.control_shape, np.float32)
    v2[n_z:] = np.random.default_rng(7).normal(size=2 * H * W)           # blocks are not weighted
    np.testing.assert_allclose(on.analysis_state(v2, None).numpy(),
                               off.analysis_state(v2, None).numpy(), atol=1e-6)
    cs = ControlSpaceRuntime(rt, b, zb, 3.0,
                             latent_weight=latent_weight_field(land, 0.0, 0, [1], NCH))
    vz = v[:n_z].reshape(b.control_shape)
    assert np.abs(cs.analysis_state(vz, None).numpy()[0, :, sea, 1]).max() == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
