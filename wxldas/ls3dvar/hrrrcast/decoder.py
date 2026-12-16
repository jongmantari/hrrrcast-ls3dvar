# ls3dvar/hrrrcast/decoder.py  (extracted from mantari/decoder_runtime_tf.py)
"""
HRRRCast decoder in TensorFlow, differentiable: the latent (processor output) to the refine output, used by
analysis.state_map for x(z).
"""
from __future__ import annotations

import tensorflow as tf


class DecoderRuntimeTF:
    """
    The decoder half of the HRRRCast Keras model as four sub-models (decoder_0/1/2_recomp,
    output_refine_recomp). Returns tensors so gradients flow back to the latent.
    """

    def __init__(self, model):
        """Take the four decoder sub-models from the loaded Keras model."""

        self.dec0 = model.get_layer(
            "decoder_0_recomp"
        ).submodel

        self.dec1 = model.get_layer(
            "decoder_1_recomp"
        ).submodel

        self.dec2 = model.get_layer(
            "decoder_2_recomp"
        ).submodel

        self.output_refine = model.get_layer(
            "output_refine_recomp"
        ).submodel

    def decode_features(
        self,
        processor_output,
        skip1,
        skip0,
        processed,
        time_vec,
    ):
        """
        Decode the processor output. Three times: nearest-neighbour upsample by 2, concatenate the skip
        connection (skip1, skip0, processed), run the stage with the time embedding; then the refine stage.
        Returns {d0, d1, d2, refine} as tensors.
        """

        x = tf.image.resize(
            processor_output,
            (
                skip1.shape[1],
                skip1.shape[2],
            ),
            method="nearest",
        )

        x = tf.concat(
            [x, skip1],
            axis=-1,
        )

        d0 = self.dec0(
            [x, time_vec],
            training=False,
        )

        x = tf.image.resize(
            d0,
            (
                skip0.shape[1],
                skip0.shape[2],
            ),
            method="nearest",
        )

        x = tf.concat(
            [x, skip0],
            axis=-1,
        )

        d1 = self.dec1(
            [x, time_vec],
            training=False,
        )

        x = tf.image.resize(
            d1,
            (
                processed.shape[1],
                processed.shape[2],
            ),
            method="nearest",
        )

        x = tf.concat(
            [x, processed],
            axis=-1,
        )

        d2 = self.dec2(
            [x, time_vec],
            training=False,
        )

        refine = self.output_refine(
            [d2, time_vec],
            training=False,
        )

        return {

            "d0": d0,

            "d1": d1,

            "d2": d2,

            "refine": refine,
        }
