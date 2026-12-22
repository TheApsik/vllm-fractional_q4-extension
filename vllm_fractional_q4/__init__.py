# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""vLLM plugin package for the fractional_q4 weight format.

Install with the ``vllm`` extra (``pip install vllm-fractional-q4[vllm]``) and
the ``fractional_q4`` quantization method is registered with vLLM automatically
via the ``vllm.general_plugins`` entry point.
"""

from __future__ import annotations

__all__ = ["register"]


def register() -> None:
    """Register the ``fractional_q4`` quantization method with vLLM.

    This is the ``vllm.general_plugins`` entry point. It is a no-op when vLLM
    is not installed, so importing this package never requires vLLM. The
    function is idempotent: vLLM loads general plugins in several processes,
    and re-registering the same method is harmless.
    """
    try:
        from vllm.model_executor.layers.quantization import (
            register_quantization_config,
        )
    except ImportError:
        return

    from .fractional_q4 import FractionalQ4Config

    register_quantization_config("fractional_q4")(FractionalQ4Config)
