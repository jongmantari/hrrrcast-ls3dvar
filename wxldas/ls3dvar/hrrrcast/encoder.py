# ls3dvar/hrrrcast/encoder.py  (extracted from mantari/encoder_runtime.py)
"""HRRRCast encoder alone (input to encoder_2_maxpooling); used by the parity tests."""
from __future__ import annotations

import tensorflow as tf


class EncoderRuntime:
    """Sub-model of the HRRRCast Keras model from the input to encoder_2_maxpooling (the latent)."""

    def __init__(self, model):
        """Build the encoder sub-model from the loaded Keras model."""

        self.encoder = tf.keras.Model(
            inputs=model.input,
            outputs=model.get_layer(
                "encoder_2_maxpooling"
            ).output,
        )

    def encode(
        self,
        x,
    ):
        """Encode a model input (1, H, W, 329) to the latent, as numpy."""

        z = self.encoder(
            x,
            training=False,
        )

        return z.numpy()

    def latent_shape(self):
        """Output shape of the encoder (batch dimension included)."""

        return self.encoder.output_shape
