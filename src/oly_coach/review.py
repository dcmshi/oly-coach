"""Optional second opinion on a finished analysis from a vision model, through OpenRouter.

The measurements stay deterministic; this only looks at the keyframe contact sheet the way a
person would and says whether the boxed reps are real lifts, whether a lift went unboxed, and
whether the lift type is right. It sends keyframes.jpg (frames of the video) and the rep
events to a third party, so it is off unless asked for and needs OPENROUTER_API_KEY.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-5.6"
KEY_ENV, MODEL_ENV = "OPENROUTER_API_KEY", "OLY_COACH_REVIEW_MODEL"

SYSTEM = """You check the output of a program that analyses weightlifting videos (back squat, front squat, \
snatch, clean, clean and jerk, jerk from the rack, push press). You are given a contact sheet and the program's results.

The contact sheet has two parts.
- Top: video frames, one per event of each rep the program found, in time order. Each is labelled with the \
frame number and "r<rep number> <event>" (for example "r2 catch"); a frame may carry several events. The white \
lines are the detected skeleton of the lifter. The dot is where the program thinks the middle of the bar is, and \
the line through it is the bar: green when a plate was detected, light blue when the bar's shaft was, yellow when \
the position was only inferred from the hands. If the program found no reps, the frames are ten evenly spaced \
frames labelled "no reps found".
- Bottom: bar height over the whole clip (left is the start, frame numbers along the bottom), in green, blue and \
orange for the same three cases. Each rep the program found is a dark blue box labelled r1, r2, ...

First decide from the frames alone which lift it is, and only then compare with the program's lift type:
- Back squat: the bar lies across the upper back, behind the neck, elbows down or back. Front squat: the bar lies \
on the front of the shoulders, under the chin, elbows and forearms pointing forward. From behind, look at which side \
of the neck the bar and the plates are on.
- Snatch: from the floor to straight arms overhead in one movement, wide grip. Clean: from the floor to the front of \
the shoulders; the bar never goes overhead. Clean and jerk: a clean, then a jerk from the shoulders.
- Jerk and push press both start with a dip and drive from the shoulders. In a jerk the lifter drops under the bar: \
feet split, or knees bent again, when the bar arrives overhead. In a push press the legs stay straight after the \
drive and the feet stay side by side. The event names start with "jerk" for both, so they tell you nothing.

What the events mean:
- Squats: descent start (standing), bottom (deepest point), peak velocity (on the way up), ascent end (standing).
- From the floor: liftoff (bar still on the floor), peak velocity (bar about hip high, body extended), peak height \
(top of the pull), catch (lowest point of the bar after that; just after the peak, or the same frame, when it is \
caught high), recovery end (standing with the bar).
- Jerk and push press: dip start (bar on the shoulders), dip bottom (knees bent), peak velocity (driving up), peak \
height, catch, end (the bar has come to rest overhead; the feet may still be split). In a push press the last three are \
often one frame.
- In a clean and jerk set, a clean without a jerk is a rep of its own, and so is a further jerk from the shoulders.

Judge only what you can see. Things that go wrong:
- A box over something that is not a lift: the lifter walking to or past the camera, setting up, picking the bar \
up, re-racking, loading plates. The frames for that rep will not show the lift's positions.
- A lift with no box: a rise and fall in the trace shaped like the boxed ones, outside any box. The bar held or lowered after \
a box, a practice dip with no rise after it, and jumps of the trace while the lifter walks in and out are not lifts.
- Events on the wrong frame: for instance a "catch" frame where the bar is still at the hips, or a "bottom" \
where the lifter is not down yet. Do not object to a difference of a few frames.
- The wrong lift type.
- The bar dot far from the actual bar.
Be specific and brief. Do not give coaching advice."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lift_seen", "lift_agrees", "reps", "missed_lifts", "missed_where", "concerns", "summary"],
    "properties": {
        "lift_seen": {"type": "string", "description": "the lift you see: back_squat, front_squat, snatch, clean, "
                                                        "clean_and_jerk, jerk, push_press, or other/unclear"},
        "lift_agrees": {"type": "boolean", "description": "true if that matches the program's lift type"},
        "reps": {
            "type": "array",
            "description": "one entry per rep the program found, in order",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["index", "real", "events_ok", "comment"],
                "properties": {
                    "index": {"type": "integer"},
                    "real": {"type": "boolean", "description": "the box is over an actual lift, even if the lift type is wrong"},
                    "events_ok": {"type": "boolean", "description": "the event frames show what their labels say"},
                    "comment": {"type": "string", "description": "empty if nothing to say"},
                },
            },
        },
        "missed_lifts": {"type": "integer", "description": "lifts visible in the trace with no box"},
        "missed_where": {"type": "string", "description": "approximate frame numbers of those, or empty"},
        "concerns": {"type": "array", "items": {"type": "string"}, "description": "anything else wrong; may be empty"},
        "summary": {"type": "string", "description": "one or two sentences"},
    },
}

Post = Callable[[str, dict[str, str], bytes], bytes]


class ReviewError(RuntimeError):
    pass


def _http(url: str, headers: dict[str, str], body: bytes) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise ReviewError(f"OpenRouter answered {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ReviewError(f"could not reach OpenRouter: {e}") from e


def facts(analysis: dict[str, Any]) -> dict[str, Any]:
    """What the model is told about the run: lift, reps and their events. No file names or paths."""
    return {
        "lift": analysis["lift"],
        "fps": round(float(analysis["fps"]), 2),
        "notes": [n for n in analysis.get("notes", []) if not n.startswith("From the file name")],
        "reps": [{"index": r["index"], "start_frame": r["start"], "end_frame": r["end"], "events": r["events"]}
                 for r in analysis["reps"]],
    }


def build_request(sheet: bytes, analysis: dict[str, Any], model: str) -> dict[str, Any]:
    image = "data:image/jpeg;base64," + base64.b64encode(sheet).decode("ascii")
    text = "The program's results:\n" + json.dumps(facts(analysis), indent=1)
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": text},
                                         {"type": "image_url", "image_url": {"url": image}}]},
        ],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "keyframe_review", "strict": True, "schema": SCHEMA}},
        # structured output is supported per endpoint, not per model: only route to one that honours it
        "provider": {"require_parameters": True},
    }


def parse(raw: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """(review, usage) from the API's answer."""
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise ReviewError("OpenRouter's answer was not JSON") from e
    if "error" in data:
        raise ReviewError(f"OpenRouter error: {data['error'].get('message', data['error'])}")
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise ReviewError("OpenRouter's answer had no message") from e
    if isinstance(content, list):  # some providers return parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    found = re.search(r"\{.*\}", content or "", re.DOTALL)  # tolerate a code fence around the object
    try:
        review = json.loads(found.group(0)) if found else None
    except ValueError:
        review = None
    if not isinstance(review, dict) or not set(SCHEMA["required"]) <= review.keys():
        raise ReviewError("the model did not return the review in the expected shape")
    return review, data.get("usage") or {}


def ask(sheet: bytes, analysis: dict[str, Any], model: str, key: str, post: Post | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """One request: (review, usage)."""
    body = json.dumps(build_request(sheet, analysis, model)).encode("utf-8")
    return parse((post or _http)(URL, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body))


def load_run(out: Path) -> tuple[bytes, dict[str, Any]]:
    sheet, results = out / "keyframes.jpg", out / "analysis.json"
    if not sheet.exists() or not results.exists():
        raise ReviewError(f"{out} has no keyframes.jpg and analysis.json to review; run analyze first")
    return sheet.read_bytes(), json.loads(results.read_text(encoding="utf-8"))


ENV_FILE = ".env"  # looked for in the folder the command is run from


def key_from_file(path: str | Path | None = None) -> str | None:
    """The key from a `KEY=value` line of a .env file in the working folder, if there is one. Never printed."""
    try:
        lines = Path(path or ENV_FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ").strip() == KEY_ENV and value.strip():
            return value.strip().strip("'\"")
    return None


def review_run(out: Path, model: str | None = None, key: str | None = None, post: Post | None = None) -> Path:
    """Review the run in folder `out` (needs keyframes.jpg and analysis.json); writes review.json and review.md."""
    key = key or os.environ.get(KEY_ENV) or key_from_file()
    if not key:
        raise ReviewError(f"set {KEY_ENV}, in the environment or in a .env file in the folder you run from, to use --review")
    model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
    sheet, analysis = load_run(out)
    verdict, usage = ask(sheet, analysis, model, key, post)
    (out / "review.json").write_text(json.dumps({"model": model, "usage": usage, "review": verdict}, indent=1),
                                     encoding="utf-8")
    path = out / "review.md"
    path.write_text(to_markdown(verdict, analysis, model), encoding="utf-8")
    return path


def problems(verdict: dict[str, Any]) -> list[str]:
    """Short list of what the reviewer objected to; empty when it agrees with the analysis."""
    found = []
    if not verdict["lift_agrees"]:
        found.append(f"lift looks like {verdict['lift_seen'].replace('_', ' ')}")
    for r in verdict["reps"]:
        if not r["real"]:
            found.append(f"rep {r['index']} is not a lift")
        elif not r["events_ok"]:
            found.append(f"rep {r['index']} events off")
    if verdict["missed_lifts"] > 0:
        found.append(f"{verdict['missed_lifts']} lift{'s' if verdict['missed_lifts'] > 1 else ''} missed")
    return found


def to_markdown(verdict: dict[str, Any], analysis: dict[str, Any], model: str) -> str:
    bad = problems(verdict)
    lines = [f"# Keyframe review ({model})", "",
             "A vision model's reading of `keyframes.jpg`. It can be wrong; it is a prompt to look, not a measurement.", "",
             f"**Verdict:** {'disagrees: ' + '; '.join(bad) if bad else 'agrees with the analysis'}  ",
             f"**Lift:** analysis says {analysis['lift'].replace('_', ' ')}, reviewer sees "
             f"{verdict['lift_seen'].replace('_', ' ')}", "", verdict["summary"], ""]
    if verdict["reps"]:
        lines += ["| rep | real lift | events | comment |", "|---|---|---|---|"]
        lines += [f"| {r['index']} | {'yes' if r['real'] else 'NO'} | {'ok' if r['events_ok'] else 'OFF'} | "
                  f"{r['comment'].replace('|', '/')} |" for r in verdict["reps"]]
        lines.append("")
    if verdict["missed_lifts"] > 0:
        lines += [f"**Missed lifts:** {verdict['missed_lifts']} ({verdict['missed_where'] or 'location not given'})", ""]
    if verdict["concerns"]:
        lines += ["**Other concerns:**", *[f"- {c}" for c in verdict["concerns"]], ""]
    return "\n".join(lines)
