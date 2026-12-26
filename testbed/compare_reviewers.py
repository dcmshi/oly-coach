"""Compare vision models as keyframe reviewers on runs whose true answer is known.

    uv run python testbed/compare_reviewers.py runs/session --truth testbed/review_truth.json \
        --models anthropic/claude-sonnet-5.6 anthropic/claude-haiku-5.5

Each model reviews every run folder under the root that has keyframes.jpg and analysis.json.
Answers are kept in <root>/reviewers/<model>/<run>.json, so a rerun only asks what is missing.

The truth file says, per run folder (path relative to the root), what a careful person sees
on the sheet:

    {"clip a": {"lift": "jerk", "real": [true, true], "missed": 0},
     "clip b": {"lift": "clean", "real": [false, true, true], "missed": 1}}

`lift` is the true lift, `real` says for each rep the analysis found whether it is a lift,
`missed` is how many lifts it did not find. A reviewer is right about a run when it agrees on
all three. Runs where the analysis is wrong are the ones that tell models apart, so keep some.

This sends the sheets (frames of your videos) to OpenRouter. Needs OPENROUTER_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oly_coach import review


def slug(model: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in model)


def score(verdict: dict[str, Any], analysis: dict[str, Any], truth: dict[str, Any]) -> dict[str, bool]:
    """Per question, whether the reviewer's answer matches the truth for one run."""
    lift_right = analysis["lift"] == truth["lift"]
    said = {r["index"]: bool(r["real"]) for r in verdict["reps"]}
    reps = [said.get(i + 1) for i in range(len(truth["real"]))]
    parts = {"lift": bool(verdict["lift_agrees"]) == lift_right,
             "reps": reps == [bool(x) for x in truth["real"]],
             "missed": int(verdict["missed_lifts"]) == int(truth["missed"])}
    return parts | {"all": all(parts.values())}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r["score"] for r in rows if r.get("score")]
    out: dict[str, Any] = {"runs": len(rows), "failed": sum(1 for r in rows if r.get("error")), "scored": len(scored)}
    for name in ("all", "lift", "reps", "missed"):
        out[name] = sum(s[name] for s in scored) / len(scored) if scored else None
    # a wrong analysis that the reviewer waved through is the costly mistake; count those separately
    wrong = [r for r in rows if r.get("score") and r["analysis_wrong"]]
    out["caught"] = sum(1 for r in wrong if r["flagged"]) / len(wrong) if wrong else None
    right = [r for r in rows if r.get("score") and not r["analysis_wrong"]]
    out["false_alarms"] = sum(1 for r in right if r["flagged"]) / len(right) if right else None
    out["prompt_tokens"] = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in rows)
    out["completion_tokens"] = sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows)
    out["cost_usd"] = sum(r.get("usage", {}).get("cost", 0) or 0 for r in rows)
    return out


def main(argv: list[str] | None = None, post: review.Post | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="folder of run folders (e.g. the output of `oly-coach batch`)")
    ap.add_argument("--models", nargs="+", required=True, help="OpenRouter model ids")
    ap.add_argument("--truth", help="JSON of true answers per run; without it the models are only compared to each other")
    ap.add_argument("--again", action="store_true", help="ask again even where an answer is saved")
    args = ap.parse_args(argv)
    key = os.environ.get(review.KEY_ENV)
    if not key:
        print(f"set {review.KEY_ENV}")
        return 1
    root = Path(args.root)
    runs = sorted(p.parent for p in root.rglob("analysis.json") if (p.parent / "keyframes.jpg").exists())
    if not runs:
        print(f"no runs with keyframes.jpg under {root}")
        return 1
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8")) if args.truth else {}
    table = {}
    for model in args.models:
        rows = []
        for run in runs:
            name = run.relative_to(root).as_posix()
            saved = root / "reviewers" / slug(model) / (name.replace("/", "__") + ".json")
            sheet, analysis = review.load_run(run)
            row = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() and not args.again else {}
            if "review" not in row:  # nothing saved, or the last attempt failed
                try:
                    verdict, usage = review.ask(sheet, analysis, model, key, post)
                    row = {"run": name, "review": verdict, "usage": usage}
                except review.ReviewError as e:
                    row = {"run": name, "error": str(e)}
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_text(json.dumps(row, indent=1), encoding="utf-8")
            if "review" in row:
                row["flagged"] = bool(review.problems(row["review"]))
                if name in truth:
                    t = truth[name]
                    row["score"] = score(row["review"], analysis, t)
                    row["analysis_wrong"] = analysis["lift"] != t["lift"] or not all(t["real"]) or t["missed"] > 0
            print(f"{model}  {name}: " + (row.get("error") or ("flags a problem" if row["flagged"] else "agrees")
                                          + ("" if "score" not in row else "  [right]" if row["score"]["all"] else "  [WRONG]")))
            rows.append(row)
        table[model] = summarise(rows)

    def pct(v: float | None) -> str:
        return "  n/a" if v is None else f"{v:5.0%}"

    print(f"\n{'model':42s} runs fail  right  lift  reps missed caught false-alarm   tokens in/out      cost")
    for model, s in table.items():
        print(f"{model:42s} {s['runs']:4d} {s['failed']:4d}  {pct(s['all'])} {pct(s['lift'])} {pct(s['reps'])}  {pct(s['missed'])}  "
              f"{pct(s['caught'])}       {pct(s['false_alarms'])}  {s['prompt_tokens']:8d}/{s['completion_tokens']:<7d} ${s['cost_usd']:.3f}")
    (root / "reviewers").mkdir(exist_ok=True)
    (root / "reviewers" / "summary.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
