"""
Background bias correction (run_analysis.correct_background_bias): the first cycle adds the full mean
O-B over land only; the next cycle blends it with the previous estimate (memory 0.5) read from
bias_state.json; the limit max_abs holds.

    python -m ls3dvar.tests.test_bias_correction
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from ls3dvar.cli.run_analysis import correct_background_bias


class _Stats:
    def get(self, name):
        return (280.0, 2.0)                    # mean, std: normalized x 1 = 2 K


class _Npz(dict):
    files = ["LAND_raw"]


def _op(x, iy, ix):
    return tf.gather_nd(x[0, ..., 0], tf.stack([iy, ix], 1)) * 2.0 + 280.0


def _group(y):
    return {"y": tf.constant(y, tf.float32), "op": _op, "iy": tf.constant([0, 1, 2]),
            "ix": tf.constant([0, 1, 2]), "n": 3}


def test_bias_correction():
    land = np.zeros((4, 5), np.float32)
    land[:, :3] = 1.0
    hrrr = _Npz(LAND_raw=land)
    x_b = np.zeros((1, 4, 5, 2), np.float32)
    cfg = {"enabled": True, "memory": 0.5, "max_abs": {"t2m": 1.5}}
    with tempfile.TemporaryDirectory() as tmp:
        exp = Path(tmp)
        for c in ("2026112412", "2026112413", "2026112414"):
            (exp / c / "ls3dvar").mkdir(parents=True)
        x1, b1 = correct_background_bias(x_b, {"t2m": _group([281.0, 281.2, 280.8])}, cfg, ["T2M", "D2M"],
                                         _Stats(), hrrr, exp / "2026112412" / "ls3dvar")
        assert abs(b1["t2m"] - 1.0) < 1e-6
        assert np.allclose(x1[0, :, :3, 0], 0.5) and np.allclose(x1[0, :, 3:, 0], 0.0)   # land only
        assert np.allclose(x1[..., 1], 0.0)                                              # D2M untouched
        _, b2 = correct_background_bias(x_b, {"t2m": _group([281.6] * 3)}, cfg, ["T2M", "D2M"],
                                        _Stats(), hrrr, exp / "2026112413" / "ls3dvar")
        assert abs(b2["t2m"] - 1.3) < 1e-5                                               # 0.5*1.0 + 0.5*1.6
        _, b3 = correct_background_bias(x_b, {"t2m": _group([284.0] * 3)}, cfg, ["T2M", "D2M"],
                                        _Stats(), hrrr, exp / "2026112414" / "ls3dvar")
        assert abs(b3["t2m"] - 1.5) < 1e-6                                               # limited
        hist = json.loads((exp / "bias_state.json").read_text())
        assert sorted(hist) == ["2026112412", "2026112413", "2026112414"]


if __name__ == "__main__":
    test_bias_correction()
    print("ok test_bias_correction")
