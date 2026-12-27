"""Read lift metadata from file names like 'tempo clean + jerk set 2 @ 165lbs.mp4'."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

LB_TO_KG = 0.45359237

# Checked in order; the first pattern found in the exercise name wins.
# Value None = recognised, but there is no analysis for it yet.
_EXERCISES: list[tuple[str, str | None]] = [
    (r"press in split", None),
    (r"snatch push press", None),
    (r"\b(ext|extension|pull)\b", None),  # pulls and extensions: bar never goes overhead or to the rack
    (r"overhead squat|snatch balance", None),
    (r"clean\s*(\+|and|&)?\s*jerk|\bc\s*&\s*j\b", "clean_and_jerk"),
    (r"push press", "push_press"),
    (r"jerk", "jerk"),
    (r"snatch", "snatch"),
    (r"clean", "clean"),
    (r"front squat", "front_squat"),
    (r"back squat|\bsquat\b", "back_squat"),
]
_MODIFIERS = ("tempo", "pause", "power", "hang", "below knee", "push press")


@dataclass
class ClipMeta:
    exercise: str  # as written, e.g. "tempo clean + jerk"
    lift: str | None  # analysis to run, or None if unsupported / unknown
    recognised: bool  # False when the name says nothing about the lift (e.g. a camera file name)
    set_number: int | None = None
    load_kg: float | None = None
    load_text: str = ""
    modifiers: tuple[str, ...] = ()


def parse_name(path: str | Path, unit: str = "lb") -> ClipMeta:
    stem = re.sub(r"[_\-]+", " ", Path(path).stem.lower()).strip()  # snatch_set_2 reads like 'snatch set 2'
    load_kg, load_text = None, ""
    m = re.search(r"@\s*(\d+(?:\.\d+)?)\s*(lbs?|kgs?)?", stem)
    if m:
        value, given = float(m.group(1)), (m.group(2) or unit)
        load_kg = value * (LB_TO_KG if given.startswith("lb") else 1.0)
        load_text = f"{value:g} {'lb' if given.startswith('lb') else 'kg'}"
    s = re.search(r"\bset\s*(\d+)", stem)
    exercise = re.split(r"\bset\s*\d+|@", stem)[0].strip(" -_")
    for pattern, lift in _EXERCISES:
        if re.search(pattern, exercise):
            return ClipMeta(exercise, lift, True, int(s.group(1)) if s else None, load_kg, load_text,
                            tuple(w for w in _MODIFIERS if w in exercise))
    return ClipMeta(exercise, None, False, int(s.group(1)) if s else None, load_kg, load_text)
