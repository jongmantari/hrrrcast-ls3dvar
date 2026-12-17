"""
Unit test for gradient checkpointing in hrrrcast/decoder.py (no model weights, CPU is fine): with
recompute on, the decoder output and its gradient to the latent are the same as with it off. Run with

    python -m ls3dvar.tests.test_decoder_recompute      or      pytest ls3dvar/tests/test_decoder_recompute.py
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from ls3dvar.hrrrcast.decoder import DecoderRuntimeTF


def _stage(cin, cout, name):
    """A small stand-in for one decoder stage: inputs [features, time vector], two convolutions."""
    x = tf.keras.Input((None, None, cin))
    t = tf.keras.Input((4,))
    h = tf.keras.layers.Conv2D(cout, 3, padding="same", activation="gelu")(x)
    h = h + tf.keras.layers.Reshape((1, 1, cout))(tf.keras.layers.Dense(cout)(t))
    h = tf.keras.layers.Conv2D(cout, 3, padding="same", activation="gelu")(h)
    return tf.keras.Model([x, t], h, name=name)


class _Wrapped:
    """Like the model's RecomputeSubModel layers: the stage is in .submodel."""

    def __init__(self, submodel):
        self.submodel = submodel


class _Model:
    """Stand-in for the Keras model: get_layer returns the four decoder stages."""

    def __init__(self):
        self.layers = {"decoder_0_recomp": _Wrapped(_stage(8 + 6, 8, "d0")),
                       "decoder_1_recomp": _Wrapped(_stage(8 + 5, 8, "d1")),
                       "decoder_2_recomp": _Wrapped(_stage(8 + 4, 8, "d2")),
                       "output_refine_recomp": _Wrapped(_stage(8, 3, "refine"))}

    def get_layer(self, name):
        """The stage of that name."""
        return self.layers[name]


def test_recompute_same_value_and_gradient():
    """recompute on and off: same refine output and same d<w, refine(z)>/dz."""
    model = _Model()
    rng = np.random.default_rng(0)
    f = lambda *shape: tf.constant(rng.normal(size=shape), tf.float32)
    z, skip1, skip0, processed, tvec = f(1, 4, 5, 8), f(1, 8, 10, 6), f(1, 16, 20, 5), f(1, 32, 40, 4), f(1, 4)
    w = f(1, 32, 40, 3)
    out = {}
    for rc in (False, True):
        dec = DecoderRuntimeTF(model, recompute=rc)
        zv = tf.Variable(z)
        with tf.GradientTape() as tape:
            y = dec.decode_features(zv, skip1, skip0, processed, tvec)["refine"]
            j = tf.reduce_sum(w * y)
        out[rc] = (y.numpy(), tape.gradient(j, zv).numpy())
    np.testing.assert_allclose(out[True][0], out[False][0], atol=1e-6)
    np.testing.assert_allclose(out[True][1], out[False][1], rtol=1e-5, atol=1e-6)
    assert np.linalg.norm(out[True][1]) > 0


if __name__ == "__main__":
    test_recompute_same_value_and_gradient()
    print("ok test_recompute_same_value_and_gradient")
