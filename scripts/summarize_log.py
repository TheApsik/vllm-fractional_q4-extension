#!/usr/bin/env python3
"""Summarize prompt/decode throughput from a serve log.

Parses the per-iteration lines emitted with --enable-logging-iteration-details
("Iteration(N): C context requests, X context tokens, G generation requests,
Y generation tokens") plus the 10s "Avg prompt/generation throughput" lines,
and reports per-prefill-run tok/s, overall decode tok/s, and peak prompt
throughput from the engine averages.

Usage:
    python3 scripts/summarize_log.py [logs/serve-*.log]   # latest if omitted
"""

from __future__ import annotations

import glob
import re
import sys
from datetime import datetime

ITER_RE = re.compile(
    r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*Iteration\((\d+)\): "
    r"(\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens"
)
AVG_RE = re.compile(
    r"Avg prompt throughput: ([0-9.]+) tokens/s, "
    r"Avg generation throughput: ([0-9.]+) tokens/s"
)


def parse(path: str) -> tuple[list, list]:
    rows, avgs = [], []
    for line in open(path, errors="replace"):
        m = ITER_RE.search(line)
        if m:
            rows.append(
                (
                    datetime.strptime(m.group(1) + " 2000", "%m-%d %H:%M:%S %Y"),
                    int(m.group(2)),
                    int(m.group(4)),
                    int(m.group(6)),
                )
            )
        m = AVG_RE.search(line)
        if m:
            avgs.append((float(m.group(1)), float(m.group(2))))
    return rows, avgs


def main() -> None:
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else max(glob.glob("logs/serve-*.log"), key=lambda p: p.stat().st_mtime)
    )
    rows, avgs = parse(path)
    print(f"{path}: {len(rows)} iterations, {len(avgs)} throughput samples")
    if not rows:
        print("No Iteration() lines — was --enable-logging-iteration-details set?")
        return

    # Contiguous runs of context iterations = one prefill (chunked prefill
    # splits a prompt into several 2048/8192-token iterations).
    runs = []
    i = 0
    while i < len(rows):
        if rows[i][2] > 0:
            j = i
            while j < len(rows) and rows[j][2] > 0:
                j += 1
            runs.append((rows[i][0], rows[j - 1][0], j - i, rows[i][2]))
            i = j
        else:
            i += 1

    print(f"\nPrefill runs: {len(runs)}")
    for start, end, n, tok in runs[:15]:
        dt = max((end - start).total_seconds(), 1)
        print(
            f"  {start.strftime('%H:%M:%S')}->{end.strftime('%H:%M:%S')}: "
            f"{n} iters x {tok} = {n * tok} tok in {dt:.0f}s "
            f"-> {n * tok / dt:.0f} tok/s"
        )
    if runs:
        total_tok = sum(n * t for _, _, n, t in runs)
        total_s = sum(
            max((e - s).total_seconds(), 1) for s, e, _, _ in runs
        )
        print(f"  overall prefill: {total_tok} tok in {total_s:.0f}s "
              f"-> {total_tok / total_s:.0f} tok/s")

    gen = [r for r in rows if r[3] > 0]
    if len(gen) > 1:
        span = (gen[-1][0] - gen[0][0]).total_seconds()
        print(f"\nDecode: {len(gen)} iters in {span:.0f}s -> {len(gen) / span:.1f} tok/s")
    if avgs:
        print(
            f"Engine averages: peak prompt {max(a[0] for a in avgs):.0f} tok/s, "
            f"peak generation {max(a[1] for a in avgs):.1f} tok/s, "
            f"mean generation {sum(a[1] for a in avgs) / len(avgs):.1f} tok/s"
        )


if __name__ == "__main__":
    main()
