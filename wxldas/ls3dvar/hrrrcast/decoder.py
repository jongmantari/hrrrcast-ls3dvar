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

    def __init__(self, model, recompute=False):
        """
        Take the four decoder sub-models from the loaded Keras model.

        recompute: gradient checkpointing, as in training (src/resnet.py RecomputeSubModel). Each stage keeps
        only its input for the backward pass and runs again to get its inner activations, so the gradient
        holds one stage's activations at a time instead of all four: less GPU memory, about one more
        decoder pass per gradient. The forward values are unchanged. The stages' weights are then set
        non-trainable, so the gradient tape does not differentiate them (the analysis never needs it).
        """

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

        self.recompute = bool(recompute)
        self._stage = {}
        for key, sub in (("dec0", self.dec0), ("dec1", self.dec1), ("dec2", self.dec2),
                         ("refine", self.output_refine)):
            self._stage[key] = self._make_stage(sub)

    def _make_stage(self, sub):
        """f(x, time_vec) = sub([x, time_vec]); wrapped in tf.recompute_grad when recompute is on."""
        def run(x, t):
            return sub([x, t], training=False)
        if not self.recompute:
            return run
        sub.trainable = False
        return tf.recompute_grad(run)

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

        d0 = self._stage["dec0"](x, time_vec)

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

        d1 = self._stage["dec1"](x, time_vec)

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

        d2 = self._stage["dec2"](x, time_vec)

        refine = self._stage["refine"](d2, time_vec)

        return {

            "d0": d0,

            "d1": d1,

            "d2": d2,

            "refine": refine,
        }
