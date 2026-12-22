# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the fractional_q4 plugin tests.

vLLM's parameter classes (``PackedvLLMParameter``, ``GroupQuantScaleParameter``,
``ModelWeightParameter``) call ``get_tensor_model_parallel_rank()`` and
``get_tensor_model_parallel_world_size()`` in ``__init__``.  These require an
initialised TP group.  For unit tests that only check shapes and dequantisation
math (not actual TP sharding), we monkeypatch them to return rank 0 / size 1.
"""

import pytest


@pytest.fixture(autouse=True)
def _tp_identity(monkeypatch):
    """Make vLLM parameter classes think TP rank=0, world_size=1."""
    import vllm.model_executor.parameter as param_mod

    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        param_mod, "get_tensor_model_parallel_world_size", lambda: 1
    )
