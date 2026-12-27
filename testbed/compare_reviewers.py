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
all three. Runs where the analysis is wrong are the ones that tell models apart, so keep some, or
use sheets with planted errors from `review_bench.py`. Its truth also has a `kind` per run, and
then the table says how often each kind of error was named, not just that something was flagged.

This sends the sheets (frames of your videos) to OpenRouter. Needs OPENROUTER_API_KEY, in the
environment or in a .env file in the folder it is run from.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
    # under a wrong lift type, "not a lift of this type" is as good an answer about a real rep as "real"
    reps_right = all(got == bool(want) or (want and got is False and not lift_right)
                     for got, want in zip(reps, truth["real"], strict=True))
    parts = {"lift": bool(verdict["lift_agrees"]) == lift_right,
             "reps": reps_right,
             "missed": int(verdict["missed_lifts"]) == int(truth["missed"])}
    return parts | {"all": all(parts.values())}


def named(verdict: dict[str, Any], truth: dict[str, Any]) -> bool | None:
    """Whether the reviewer pointed at the error planted in this run (see review_bench.py); None if there is none."""
    kind, rep = truth.get("kind", "correct"), next((r for r in verdict["reps"] if r["index"] == truth.get("rep")), None)
    if kind == "missed":
        return verdict["missed_lifts"] > 0
    if kind == "wrong_lift":
        return not verdict["lift_agrees"]
    if kind == "invented":
        return rep is not None and not rep["real"]
    if kind == "shifted":
        return rep is not None and not (rep["real"] and rep["events_ok"])
    return None


def objections(verdict: dict[str, Any]) -> dict[str, bool]:
    """Which of its questions the reviewer answered with a complaint."""
    return {"lift": not verdict["lift_agrees"], "reps": any(not r["real"] for r in verdict["reps"]),
            "missed": verdict["missed_lifts"] > 0, "events": any(r["real"] and not r["events_ok"] for r in verdict["reps"])}


def share(rows: list[bool]) -> float | None:
    return sum(rows) / len(rows) if rows else None


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r["score"] for r in rows if r.get("score")]
    out: dict[str, Any] = {"runs": len(rows), "failed": sum(1 for r in rows if r.get("error")), "scored": len(scored)}
    for name in ("all", "lift", "reps", "missed"):
        out[name] = share([s[name] for s in scored])
    # a wrong analysis that the reviewer waved through is the costly mistake; count those separately
    out["caught"] = share([r["flagged"] for r in rows if r.get("score") and r["analysis_wrong"]])
    right = [r for r in rows if r.get("score") and not r["analysis_wrong"]]
    out["false_alarms"] = share([r["flagged"] for r in right])
    # what the false alarms were about. "facts" leaves out complaints about event frames only, the softest question
    said = [objections(r["review"]) for r in right]
    out["false_alarms_by"] = {q: share([s[q] for s in said]) for q in ("lift", "reps", "missed", "events")}
    out["false_alarms_facts"] = share([s["lift"] or s["reps"] or s["missed"] for s in said])
    out["lift_named"] = share([r["lift_named"] for r in rows if "lift_named" in r])
    kinds = sorted({r["kind"] for r in rows if r.get("named") is not None})
    out["named"] = {k: [sum(r["named"] for r in rows if r.get("kind") == k and r.get("named") is not None),
                        sum(1 for r in rows if r.get("kind") == k and r.get("named") is not None)] for k in kinds}
    out["prompt_tokens"] = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in rows)
    out["completion_tokens"] = sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows)
    out["cost_usd"] = sum(cost(r) for r in rows)
    answered = [r for r in rows if r.get("usage")]
    out["cost_per_sheet_usd"] = out["cost_usd"] / len(answered) if answered else None
    times = [r["seconds"] for r in rows if r.get("seconds") and "review" in r]
    out["median_seconds"] = statistics.median(times) if times else None
    return out


def cost(row: dict[str, Any]) -> float:
    return row.get("usage", {}).get("cost", 0) or 0


def ask(run: Path, name: str, model: str, key: str, post: review.Post | None) -> dict[str, Any]:
    """One review as a row to save. An answer that could not be used still says what it cost."""
    raw: list[bytes] = []

    def keep(url: str, headers: dict[str, str], body: bytes) -> bytes:
        raw.append((post or review._http)(url, headers, body))
        return raw[-1]

    start = time.monotonic()
    try:
        verdict, usage = review.ask(*review.load_run(run), model, key, keep)
        row: dict[str, Any] = {"run": name, "review": verdict, "usage": usage}
    except review.ReviewError as e:
        row = {"run": name, "error": str(e)}
        with contextlib.suppress(IndexError, ValueError, AttributeError):  # no answer, or not JSON
            row["usage"] = json.loads(raw[-1]).get("usage") or {}
    return row | {"seconds": round(time.monotonic() - start, 1)}


def main(argv: list[str] | None = None, post: review.Post | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="folder of run folders (e.g. the output of `oly-coach batch`)")
    ap.add_argument("--models", nargs="+", required=True, help="OpenRouter model ids")
    ap.add_argument("--truth", help="JSON of true answers per run; without it the models are only compared to each other")
    ap.add_argument("--again", action="store_true", help="ask again even where an answer is saved")
    ap.add_argument("--limit", type=int, help="only the first N runs, to see what a model costs before asking about all of them")
    ap.add_argument("--budget", type=float, help="ask nothing more once the saved answers under the root have cost this many dollars")
    ap.add_argument("--parallel", type=int, default=1, help="how many requests at a time")
    ap.add_argument("--label", default="", help="keep the answers apart under this name, e.g. to compare two versions of the prompt")
    args = ap.parse_args(argv)
    key = os.environ.get(review.KEY_ENV) or review.key_from_file()
    if not key:
        print(f"set {review.KEY_ENV}, in the environment or in a .env file")
        return 1
    root, label = Path(args.root), f"-{args.label}" if args.label else ""
    runs = sorted(p.parent for p in root.rglob("analysis.json") if (p.parent / "keyframes.jpg").exists())
    if not runs:
        print(f"no runs with keyframes.jpg under {root}")
        return 1
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8")) if args.truth else {}
    if args.limit:
        runs = runs[: args.limit]
    spent = sum(cost(json.loads(p.read_text(encoding="utf-8"))) for p in (root / "reviewers").glob("*/*.json"))
    lock = threading.Lock()
    dearest = 0.0  # the most one answer has cost so far: what a request under way may still add

    def row_for(model: str, run: Path) -> dict[str, Any] | None:
        """The saved answer, or a new one; None when the budget is used up."""
        nonlocal spent, dearest
        name = run.relative_to(root).as_posix()
        saved = root / "reviewers" / slug(model + label) / (name.replace("/", "__") + ".json")
        row = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() and not args.again else {}
        if "review" not in row:  # nothing saved, or the last attempt failed
            with lock:
                if args.budget is not None and spent + args.parallel * dearest >= args.budget:
                    return None
            row = ask(run, name, model, key, post)
            with lock:
                spent += cost(row)
                dearest = max(dearest, cost(row))
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(row, indent=1), encoding="utf-8")
        return row

    table = {}
    for model in args.models:
        rows = []
        with ThreadPoolExecutor(max(1, args.parallel)) as pool:
            answers = list(pool.map(lambda run, model=model: row_for(model, run), runs))
        for run, row in zip(runs, answers, strict=True):
            name = run.relative_to(root).as_posix()
            if row is None:
                print(f"{model}  {name}: not asked, the budget is used up")
                continue
            if "review" in row:
                row["flagged"] = bool(review.problems(row["review"]))
                if name in truth:
                    t = truth[name]
                    analysis = review.load_run(run)[1]
                    row["score"] = score(row["review"], analysis, t)
                    row["kind"], row["named"] = t.get("kind"), named(row["review"], t)
                    row["analysis_wrong"] = (analysis["lift"] != t["lift"] or not all(t["real"]) or t["missed"] > 0
                                             or row["named"] is not None)
                    row["lift_named"] = "_".join(row["review"]["lift_seen"].lower().split()) == t["lift"]
            print(f"{model}  {name}: " + (row.get("error") or ("flags a problem" if row["flagged"] else "agrees")
                                          + ("" if "score" not in row else "  [right]" if row["score"]["all"] else "  [WRONG]")))
            rows.append(row)
        table[model + label] = summarise(rows)

    def pct(v: float | None) -> str:
        return "  n/a" if v is None else f"{v:5.0%}"

    print(f"\n{'model':42s} runs fail  right  lift  reps missed caught false-alarm   tokens in/out      cost  per sheet  median s")
    for model, s in table.items():
        print(f"{model:42s} {s['runs']:4d} {s['failed']:4d}  {pct(s['all'])} {pct(s['lift'])} {pct(s['reps'])}  {pct(s['missed'])}  "
              f"{pct(s['caught'])}       {pct(s['false_alarms'])}  {s['prompt_tokens']:8d}/{s['completion_tokens']:<7d} ${s['cost_usd']:.3f}"
              f"    ${s['cost_per_sheet_usd'] or 0:.4f}  {s['median_seconds'] or 0:8.1f}")
    kinds = sorted({k for s in table.values() for k in s["named"]})
    if kinds:
        print("\nplanted errors named, by kind; false alarms on correct sheets, by what they were about")
        for model, s in table.items():
            print(f"{model:42s} " + "  ".join(f"{k} {'/'.join(map(str, s['named'].get(k, [0, 0])))}" for k in kinds) + "  |  "
                  + "  ".join(f"{q} {pct(v).strip()}" for q, v in s["false_alarms_by"].items())
                  + f"  any but events {pct(s['false_alarms_facts']).strip()}")
    print(f"\nanswers under {root / 'reviewers'} have cost ${spent:.2f} so far")
    (root / "reviewers").mkdir(exist_ok=True)
    (root / "reviewers" / f"summary{label}.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
