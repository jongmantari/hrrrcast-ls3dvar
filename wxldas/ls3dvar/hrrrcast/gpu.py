"""
GPU check for the steps that run HRRRCast (run_analysis, make_forecast_background).

TensorFlow falls back to the CPU without a word when it sees no GPU. A container that lost the GPU (WSL:
"GPU access blocked by the operating system", for example after the host slept) then runs 10 to 15 times
slower and the cycle looks hung. require_gpu stops the step instead, with exit code 4, which run_cycles
does not retry (workflow.core.NO_RETRY_EXITS).
"""
from __future__ import annotations

import os
import sys

import tensorflow as tf


def require_gpu(step):
    """Print the GPU in use; with none visible, stop (exit 4) unless LS3DVAR_ALLOW_CPU=1."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"GPU        : {len(gpus)} visible ({gpus[0].name})")
        return
    if os.environ.get("LS3DVAR_ALLOW_CPU", "0") == "1":
        print(f"GPU        : none; {step} runs on the CPU (LS3DVAR_ALLOW_CPU=1)")
        return
    print(f"FAIL: {step}: no GPU visible to TensorFlow. In a container check `nvidia-smi` inside it; on WSL "
          "run `wsl --shutdown` in Windows PowerShell and restart Docker Desktop. LS3DVAR_ALLOW_CPU=1 runs on "
          "the CPU anyway (10 to 15 times slower).")
    sys.exit(4)
