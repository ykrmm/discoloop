"""Print final and best test accuracy of every run under runs/.

    uv run python summarize.py [runs]
"""

import glob
import json
import os
import sys


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs"
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "s*", "metrics.jsonl"))):
        lines = [json.loads(line) for line in open(path) if line.strip()]
        if not lines:
            continue
        last = lines[-1]
        run, seed = path.split(os.sep)[-3:-1]
        for key in sorted(k for k in last if k.startswith("acc/test")):
            best = max(lines, key=lambda m: m[key])
            rows.append((run, seed, last["epoch"], key[4:], last[key], best[key], best["epoch"],
                         last.get("stage1/" + key[4:])))
    print(f"{'run':28s} {'seed':4s} {'epoch':>5s} {'split':16s} {'final':>6s} {'best':>6s} "
          f"{'@ep':>5s} {'stage1':>6s}")
    for run, seed, ep, split, fin, best, best_ep, s1 in rows:
        s1 = "" if s1 is None else f"{s1:.3f}"
        print(f"{run:28s} {seed:4s} {ep:5d} {split:16s} {fin:6.3f} {best:6.3f} {best_ep:5d} {s1:>6s}")


if __name__ == "__main__":
    main()
