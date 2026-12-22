#!/usr/bin/env python3
"""Patch vLLM's ``MuseGlimmerModel`` so ``embed_tokens`` is built with
``quant_config``.

fractional_q4 checkpoints store ``embed_tokens`` in the packed 4-bit
format (``weight_packed`` / ``weight_scale`` / ``weight_offset``), which
requires the plugin's ``FractionalQ4EmbeddingMethod``. Upstream vLLM
constructs ``VocabParallelEmbedding`` without ``quant_config``, so the
checkpoint tensors have no parameter to load into and startup fails with:

    ValueError: There is no module or parameter named
    'model.embed_tokens.weight_offset' ...

This script adds the single missing ``quant_config=quant_config,`` line.
It is idempotent, works on both the unpatched and patched file, and does
not touch anything else. It only edits the vLLM source tree; run it once
after cloning/updating vLLM, and again after pulling new upstream changes.

Usage:
    python3 scripts/patch_vllm_embed_tokens.py [--vllm-root PATH] [--check]

``--vllm-root`` defaults to the ``vllm`` package found by the current
interpreter (``python -c 'import vllm; print(vllm.__file__)'``'s parent).
``--check`` only reports whether the patch is present and exits 0/1
without modifying anything.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TARGET_REL = Path("vllm") / "model_executor" / "models" / "muse_glimmer.py"

# Unpatched: embed_tokens constructed without quant_config.
UNPATCHED = """        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )"""

# Patched: pass quant_config so fractional_q4 embedding tensors load.
PATCHED = """        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
        )"""


def find_target(vllm_root: Path | None) -> Path:
    if vllm_root is not None:
        return vllm_root / TARGET_REL

    import vllm  # noqa: PLC0415 - only needed on the default path

    return Path(vllm.__file__).resolve().parent.parent / TARGET_REL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        help="Root of the vLLM source tree (default: the installed package).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only report whether the patch is present; do not modify files.",
    )
    args = parser.parse_args()

    target = find_target(args.vllm_root)
    if not target.is_file():
        print(f"error: {target} not found", file=sys.stderr)
        return 2

    text = target.read_text()
    if PATCHED in text:
        print(f"already patched: {target}")
        return 0
    if UNPATCHED not in text:
        print(
            f"error: expected unpatched embed_tokens block not found in {target}; "
            "upstream may have changed the file. Patch it manually by adding "
            "quant_config=quant_config, to the VocabParallelEmbedding call.",
            file=sys.stderr,
        )
        return 2
    if args.check:
        print(f"not patched: {target}")
        return 1

    target.write_text(text.replace(UNPATCHED, PATCHED, 1))
    print(f"patched: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
