#!/usr/bin/env python3
"""Apply this repo's local vLLM patches to a vLLM source tree.

The patches in ``patches/`` contain the Muse-Glimmer changes developed
in the ``vllm-xpu-build`` checkout (vision-tower quantization,
``num_frames`` override, debug logging, and the ``embed_tokens``
``quant_config`` fix). Applying them to a plain upstream ``vllm`` checkout
reproduces that setup.

The script is idempotent: already-applied patches are detected via
``git apply --reverse --check`` and skipped. It refuses to apply a patch
that neither applies cleanly nor is already applied, reporting the
conflict instead of leaving a half-patched tree.

Usage:
    python3 scripts/apply_xpu_patches.py [--vllm-root PATH] [--check]

``--vllm-root`` defaults to the ``vllm`` package found by the current
interpreter (``python -c 'import vllm; print(vllm.__file__)'``'s parent).
``--check`` only reports which patches are applied / missing / conflicted
and exits 0 when all are applied, 1 otherwise, without modifying files.

Requires ``git`` on ``PATH`` (the target must be a git checkout).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parent.parent / "patches"
# Apply in dependency order: the embed_tokens fix is part of the
# muse_glimmer diff, so the single combined patch covers everything.
PATCHES = ["vllm-xpu-local.patch"]


def find_vllm_root(vllm_root: Path | None) -> Path:
    if vllm_root is not None:
        return vllm_root

    import vllm  # noqa: PLC0415 - only needed on the default path

    return Path(vllm.__file__).resolve().parent.parent


def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def patch_state(root: Path, patch: Path) -> str:
    """Return 'applied', 'applicable' or 'conflict' for a patch file."""
    if run_git(root, "apply", "--reverse", "--check", str(patch)).returncode == 0:
        return "applied"
    if run_git(root, "apply", "--check", str(patch)).returncode == 0:
        return "applicable"
    return "conflict"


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
        help="Only report patch status; do not modify files.",
    )
    args = parser.parse_args()

    root = find_vllm_root(args.vllm_root)
    if run_git(root, "rev-parse", "--git-dir").returncode != 0:
        print(f"error: {root} is not a git checkout", file=sys.stderr)
        return 2

    failed = False
    for name in PATCHES:
        patch = PATCH_DIR / name
        if not patch.is_file():
            print(f"error: missing patch file {patch}", file=sys.stderr)
            return 2
        state = patch_state(root, patch)
        print(f"{name}: {state}")
        if args.check:
            failed = failed or state != "applied"
        elif state == "applied":
            continue
        elif state == "conflict":
            print(
                f"error: {patch.name} neither applies cleanly nor is already "
                f"applied in {root}. Upstream may have drifted; apply "
                "manually or regenerate the patch.",
                file=sys.stderr,
            )
            failed = True
        else:
            result = run_git(root, "apply", str(patch))
            if result.returncode != 0:
                print(result.stderr, file=sys.stderr)
                failed = True
            else:
                print(f"  applied {patch.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
