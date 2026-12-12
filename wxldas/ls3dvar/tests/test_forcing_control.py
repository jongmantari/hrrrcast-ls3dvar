"""
Tests for analysis/forcing_control.py (no HRRRCast model needed).

    python -m pytest ls3dvar/tests/test_forcing_control.py -q
"""
import numpy as np
import pytest
import tensorflow as tf

from ls3dvar.analysis import forcing_control as fcmod
from ls3dvar.analysis.bmatrix import HybridControlRuntime
from ls3dvar.analysis.solver import LS3DVARMultiSolver

PL = ["UGRD", "VGRD", "VVEL", "TMP", "HGT", "SPFH"]
HLEV = [200, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 825, 850, 875, 900, 925,
        950, 975, 1000]
SFC = ["PRES", "MSLMA", "REFC", "T2M", "UGRD10M", "VGRD10M", "UGRD80M", "VGRD80M", "D2M", "TCDC",
       "LCDC", "MCDC", "HCDC", "VIS", "APCP", "HGTCC", "CAPE", "CIN"]
GLEV = [250, 500, 850, 1000]
GSFC = ["PRES", "PRMSL", "REFC", "T2M", "UGRD10M", "VGRD10M", "UGRD80M", "VGRD80M", "D2M", "TCDC",
        "LCDC", "MCDC", "HCDC", "VIS", "APCP", "HGTCC", "CAPE", "CIN"]
HNAMES = [f"{v}_{l}" for v in PL for l in HLEV] + SFC
GNAMES = [f"{v}_{l}" for v in PL for l in GLEV] + GSFC
H, W, DX = 61, 77, 3.0


class FakeStats:
    """HRRR: mean 250 K / std 5 for TMP; GFS: mean 252 / std 6 (different on purpose)"""

    def get(self, name, gfs=False):
        if name.startswith("TMP"):
            return (252.0, 6.0) if gfs else (250.0, 5.0)
        return (0.0, 1.0)


def gfs_npz(tmp_path, gx):
    p = tmp_path / "gfs.npz"
    np.savez(p, model_input=gx, pl_vars=np.array([f"GFS-{v}" for v in PL]), levels=np.array(GLEV),
             sfc_vars=np.array([f"GFS-{v}" for v in GSFC]))
    return np.load(p, allow_pickle=True)


def tmp500_pairs(sigma_f, sigma_c=0.2):
    return fcmod.build_pairs([{"var": "TMP", "levels": [500], "sigma_f": sigma_f, "sigma_c": sigma_c}],
                             HNAMES, GNAMES, FakeStats(), verbose=False)


# ---------------------------------------------------------------------------
def test_pool_and_lowpass_np_match_tf():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(H, W))
    for s in (1, 4, 8):
        a = fcmod.pool_np(f, s)
        b = fcmod.pool_tf(tf.constant(f[None], tf.float32), s).numpy()[0]
        assert a.shape == b.shape == fcmod.coarse_shape(H, W, s)
        np.testing.assert_allclose(a, b, atol=1e-5)
        lp = fcmod.LowPass((H, W), s, cutoff_km=120.0, dx_km=DX)
        np.testing.assert_allclose(lp.np(f), lp.tf(tf.constant(f[None], tf.float32)).numpy()[0],
                                   atol=1e-5)


def test_lowpass_keeps_constants_and_kernel_fits_small_domain():
    lp = fcmod.LowPass((H, W), 8, cutoff_km=5000.0, dx_km=DX)     # kernel wider than the domain
    assert (len(lp.k) - 1) // 2 <= min(lp.Hc, lp.Wc) - 1
    out = lp.tf(tf.fill((1, H, W), 7.0)).numpy()
    np.testing.assert_allclose(out, 7.0, atol=1e-4)


def test_pairs_log_p_interpolation_at_250():
    p = fcmod.build_pairs([{"var": "TMP", "levels": [250], "sigma_f": 1, "sigma_c": 1}],
                          HNAMES, GNAMES, FakeStats(), verbose=False)[0]
    chans = [HNAMES[c] for c, *_ in p.h_terms]
    w = [t[1] for t in p.h_terms]
    assert chans == ["TMP_200", "TMP_300"] and abs(sum(w) - 1) < 1e-9
    w200 = (np.log(300) - np.log(250)) / (np.log(300) - np.log(200))
    assert abs(w[0] - w200) < 1e-9
    assert p.g_ch == GNAMES.index("TMP_250")


def test_forcing_increment_std_is_sigma_f():
    gx = np.zeros((3, 240, 240, len(GNAMES)), np.float32)
    fc = fcmod.ForcingControl(gx, tmp500_pairs(2.0), DX, stride=4, cutoff_km=120, corr_length_km=24)
    v = tf.random.stateless_normal([fc.size], seed=[1, 2])
    d = fc.df_coarse(v).numpy()[0, 10:-10, 10:-10, 0]            # interior (no edge effects)
    assert 1.7 < d.std() < 2.3


def test_zero_cost_when_consistent_and_clim_offset_removes_bias():
    rng = np.random.default_rng(1)
    gx = rng.normal(size=(3, H, W, len(GNAMES))).astype(np.float32)
    pairs = tmp500_pairs(1.0)
    p = pairs[0]
    x = np.zeros((1, H, W, len(HNAMES)), np.float32)
    # x such that TMP_500 (HRRR phys) == GFS TMP_500 at t0=1 (GFS phys)
    x[0, ..., HNAMES.index("TMP_500")] = (p.g_phys_np(gx[1]) - 250.0) / 5.0
    fc = fcmod.ForcingControl(gx, pairs, DX, stride=4, cutoff_km=120, t0=1)
    J, _ = fc.cost(x, tf.zeros([fc.size]))
    assert float(J) < 1e-6
    # add a 3 K systematic offset to x; with m = 3 K the cost is zero again
    x2 = x.copy()
    x2[0, ..., HNAMES.index("TMP_500")] += 3.0 / 5.0
    assert float(fc.cost(x2, tf.zeros([fc.size]))[0]) > 1.0
    clim = {"m_TMP_500": np.full((fc.lp.Hc, fc.lp.Wc), 3.0, np.float32)}
    fc2 = fcmod.ForcingControl(gx, pairs, DX, stride=4, cutoff_km=120, t0=1, clim=clim)
    assert float(fc2.cost(x2, tf.zeros([fc2.size]))[0]) < 1e-6


# ---------------------------------------------------------------------------
# end to end through the real solver and HybridControlRuntime (state block on TMP_500)
# ---------------------------------------------------------------------------
class ToyBase:
    """analysis_state(latent) = x_b (the latent part is unused in blocks-only control)"""

    def __init__(self, x_b):
        self.x_b = tf.constant(x_b)

    def analysis_state(self, latent, state):
        return self.x_b


def run_case(tmp_path, block_sigma_k, sigma_f_k, offset_k=2.0):
    ch = HNAMES.index("TMP_500")
    gx = np.zeros((4, H, W, len(GNAMES)), np.float32)
    gx[..., GNAMES.index("TMP_500")] = (250.0 - 252.0) / 6.0          # GFS: 250 K everywhere
    x_b = np.zeros((1, H, W, len(HNAMES)), np.float32)
    x_b[..., ch] = offset_k / 5.0                                     # background: 250 + offset K
    pairs = tmp500_pairs(sigma_f_k)
    fc = fcmod.ForcingControl(gx, pairs, DX, stride=4, cutoff_km=120, corr_length_km=60,
                              t0=1, tau_hours=2.0)
    blocks = [(ch, block_sigma_k / 5.0, 15.0, "TMP_500")]
    base = HybridControlRuntime(ToyBase(x_b), None, tf.zeros((1, 2, 2, 4)), 1.0, blocks, (H, W),
                                len(HNAMES))
    cs = fcmod.ForcingAugmentedRuntime(base, fc, base.control_shape)
    c_b = tf.zeros(cs.control_shape, tf.float32)
    c_a, _, hist = LS3DVARMultiSolver(cs).solve(c_b, None, {}, 1.0, max_iters=200,
                                                grad_tol=1e-6, cost_tol=1e-9)
    assert "J_fc" in hist[0]
    x_a = cs.forecast_only(c_a, None).numpy()
    rep = fc.report(x_b, x_a, cs.forcing_part(c_a))[0]
    shift_x = float((x_a[..., ch] - x_b[..., ch]).mean() * 5.0)       # K
    out = fc.write(gfs_npz(tmp_path, gx), cs.forcing_part(c_a), tmp_path / "f.npz")
    return rep, shift_x, np.load(out)["model_input"], gx, fc


def test_forcing_fixed_pulls_analysis_to_gfs(tmp_path):
    rep, shift_x, mi, gx, fc = run_case(tmp_path, block_sigma_k=2.0, sigma_f_k=0.0)
    assert fc.size == 0
    assert rep["mismatch_a"] < 0.4 * rep["mismatch_b"]
    assert -2.2 < shift_x < -1.2                    # analysis moved most of the 2 K toward GFS
    np.testing.assert_array_equal(mi, gx)          # forcing untouched


def test_forcing_follows_analysis_when_trusted_less(tmp_path):
    rep, shift_x, mi, gx, fc = run_case(tmp_path, block_sigma_k=0.05, sigma_f_k=3.0)
    assert abs(shift_x) < 0.2                       # analysis barely moves
    assert 1.3 < rep["df_mean"] < 2.2               # forcing absorbs the 2 K
    assert rep["mismatch_a"] < 0.4 * rep["mismatch_b"]
    g = GNAMES.index("TMP_500")
    inc = (mi[..., g] - gx[..., g]) * 6.0          # K, per time index
    m = inc[:, 10:-10, 10:-10].mean(axis=(1, 2))
    assert m[1] > 1.2                               # t0 = 1 full correction
    np.testing.assert_allclose(m[3] / m[1], np.exp(-2 / 2.0), rtol=0.05)   # tau = 2 h decay
    others = [k for k in range(len(GNAMES)) if k != g]
    np.testing.assert_array_equal(mi[..., others], gx[..., others])


def test_settings_reject_unknown_keys():
    with pytest.raises(SystemExit):
        fcmod.settings({"ls3dvar": {"forcing_control": {"sigma_scal": 2}}})


def test_switches():
    from types import SimpleNamespace as NS
    on = {"ls3dvar": {"forcing_control": {"enabled": True}}}
    assert fcmod.settings({})["enabled"] is False                                  # default off
    assert fcmod.settings({}, NS(forcing_control=True))["enabled"] is True
    assert fcmod.settings(on)["enabled"] is True
    assert fcmod.settings(on, NS(no_forcing_control=True))["enabled"] is False     # off wins
    assert fcmod.settings({}, NS(forcing_control=True, no_forcing_control=True))["enabled"] is False
