"""Score a folder of runs against what a person saw on their keyframe sheets.

    uv run python testbed/check_truth.py runs/session --truth testbed/review_truth.json

The truth file is the one `compare_reviewers.py` uses: per run folder (relative to the root),
the true `lift`, `real` (for each rep the analysis had found when the sheet was read, whether
it is a lift) and `missed` (lifts it had not found). The number of lifts in the clip is the
real ones plus the missed ones, and that is what a later version of the code is scored against,
so the file stays useful after the analysis changes.

Prints lift and rep-count accuracy and one line per clip that is off. A lift the pipeline has
no analysis for (anything not in its list, such as a strict press) counts as wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def expected(truth: dict[str, Any]) -> tuple[str, int]:
    return truth["lift"], sum(bool(r) for r in truth["real"]) + int(truth["missed"])


def score(root: Path, truth: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run, t in sorted(truth.items()):
        path = root / run / "analysis.json"
        lift, reps = expected(t)
        row: dict[str, Any] = {"run": run, "lift": lift, "reps": reps, "found_lift": None, "found_reps": None,
                               "sure": bool(t.get("confident", True))}
        if path.exists():
            got = json.loads(path.read_text(encoding="utf-8"))
            row |= {"found_lift": got.get("lift"), "found_reps": sum(not r.get("failed") for r in got.get("reps", []))}
        rows.append(row)
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ran = [r for r in rows if r["found_reps"] is not None]
    by_lift: dict[str, list[int]] = {}
    for r in rows:
        ok = r["found_reps"] == r["reps"]
        by_lift.setdefault(r["lift"], [0, 0, 0, 0])
        by_lift[r["lift"]][0] += 1
        by_lift[r["lift"]][1] += int(ok)
        by_lift[r["lift"]][2] += max(0, r["reps"] - (r["found_reps"] or 0))
        by_lift[r["lift"]][3] += max(0, (r["found_reps"] or 0) - r["reps"])
    return {
        "clips": len(rows), "ran": len(ran),
        "lift_right": sum(r["found_lift"] == r["lift"] for r in rows),
        "reps_right": sum(r["found_reps"] == r["reps"] for r in rows),
        "lifts": sum(r["reps"] for r in rows),
        "too_few": sum(max(0, r["reps"] - (r["found_reps"] or 0)) for r in rows),
        "too_many": sum(max(0, (r["found_reps"] or 0) - r["reps"]) for r in rows),
        "by_lift": by_lift,
    }  # fmt: skip


def to_text(rows: list[dict[str, Any]]) -> str:
    s = summary(rows)
    lines = [f"{s['clips']} clips with a known answer, {s['ran']} analysed, {s['lifts']} lifts in them",
             f"lift type right: {s['lift_right']}/{s['clips']}",
             f"rep count right: {s['reps_right']}/{s['clips']}  (lifts not found: {s['too_few']}, extra reps: {s['too_many']})",
             "", "by lift: clips, rep count right, lifts not found, extra reps"]  # fmt: skip
    lines += [f"  {lift}: {n}, {ok}, {few}, {many}" for lift, (n, ok, few, many) in sorted(s["by_lift"].items())]
    off = [r for r in rows if r["found_lift"] != r["lift"] or r["found_reps"] != r["reps"]]
    if off:
        lines += ["", "off:"]
    for r in off:
        what = "not analysed" if r["found_reps"] is None else f"{r['found_lift']} x{r['found_reps']}"
        lines.append(f"  {r['run']}: {what}, should be {r['lift']} x{r['reps']}" + ("" if r["sure"] else "  (truth unsure)"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path, help="folder of run folders")
    ap.add_argument("--truth", type=Path, required=True)
    args = ap.parse_args(argv)
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    if not truth:
        print("the truth file is empty")
        return 1
    print(to_text(score(args.root, truth)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
