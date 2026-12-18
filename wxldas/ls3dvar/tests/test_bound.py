"""
Unit test for the bound constraint (obs/operators.make_bound_operator in the L-BFGS solver), no model
weights: an observation pulls x below 0; with the penalty the analysis stays at about 0. Run with

    python -m ls3dvar.tests.test_bound      or      pytest ls3dvar/tests/test_bound.py
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from ls3dvar.analysis.solver import LS3DVARMultiSolver
from ls3dvar.obs.operators import make_bound_operator


class _Identity:
    """Runtime with x = control, shape (1, 4, 4, 1)."""

    def forecast_only(self, c, state):
        """The control is the state."""
        return c


def _point(x, iy, ix):
    """Point observation operator on channel 0."""
    return tf.gather_nd(x[0, ..., 0], tf.stack([iy, ix], 1))


def test_bound_keeps_x_nonnegative():
    """free: x at the obs goes to -1.5; with a 0.1 penalty sigma it stays within 0.05 of 0."""
    obs = {"o": dict(op=_point, y=tf.constant([-3.0, -3.0]), s=tf.constant([1.0, 1.0]),
                     iy=tf.constant([1, 2]), ix=tf.constant([1, 2]), n=2)}
    c_b = np.zeros((1, 4, 4, 1), np.float32)
    free, _, _ = LS3DVARMultiSolver(_Identity()).solve(c_b, None, obs, 1.0, 50)
    bound = {"bound_X": dict(op=make_bound_operator(0, 0.0, 1.0, 0.0), y=tf.zeros([16]),
                             s=tf.constant(np.full(16, 0.1, np.float32)), iy=None, ix=None, n=16, bound=True)}
    con, _, hist = LS3DVARMultiSolver(_Identity()).solve(c_b, None, {**obs, **bound}, 1.0, 50)
    assert free.numpy().min() < -1.0
    assert con.numpy().min() > -0.05
    assert "J_bound_X" in hist[-1]


if __name__ == "__main__":
    test_bound_keeps_x_nonnegative()
    print("ok test_bound_keeps_x_nonnegative")
