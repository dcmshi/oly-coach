"""What a person has said about a clip, and when it was recorded.

Folders and file names can say what a clip shows, but most videos are called whatever the phone called
them. `meta.json` in the run folder holds what was typed on the page. Each field in it takes the place of
what the names say; a field that is not there leaves the names, or the video itself, to say it. The analysis
never reads this file, and `analyze` and `batch` never touch it.

  exercise  text, as it should be shown: "pause snatch"
  lift      one of the lifts there is an analysis for, if the analysis took the clip for another one
  load      {"value": 60, "unit": "kg"}, or null for none, whatever the file name says
  set       a number, or null
  date      "2025-10-17"
  session   text, or null for none, whatever the folder is called
  notes     text
  tags      list of texts
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
import time
import unicodedata
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ..meta import LB_TO_KG, parse_name
from ..types import LIFTS

META = "meta.json"
FIELDS = ("exercise", "lift", "load", "set", "date", "session", "notes", "tags")
MOST_NAME, MOST_NOTES, MOST_TAGS, MOST_TAG = 80, 4000, 20, 40
MOST_CLIPS = 500  # changed at once
MOST_STEPS = 20  # changes that can be taken back, the last one first
_SINCE_1904 = 2082844800  # seconds from the epoch of MP4 files to that of everything else
_lock = threading.Lock()


class Unusable(ValueError):
    """A value that cannot be kept, said so that the person who typed it knows what to change."""


# ------------------------------------------------------------------------------- checking


def _line(v: Any, what: str, most: int) -> str:
    if not isinstance(v, str):
        raise Unusable(f"{what} must be text")
    text = " ".join("".join(c if c.isprintable() else " " for c in unicodedata.normalize("NFC", v)).split())
    if len(text) > most:
        raise Unusable(f"{what} can have at most {most} characters")
    return text


def _exercise(v: Any) -> str | None:
    return _line(v, "the exercise", MOST_NAME) or None


def _lift(v: Any) -> str:
    if v not in LIFTS:
        raise Unusable("there is no analysis for that lift")
    return v


def _load(v: Any) -> dict[str, Any]:
    value, unit = (v.get("value"), v.get("unit")) if isinstance(v, dict) else (None, None)
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1000 or unit not in ("kg", "lb"):
        raise Unusable("the load must be a number up to 1000, in kg or lb")
    return {"value": round(float(value), 2), "unit": unit}


def _set(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 99:
        raise Unusable("the set must be a whole number from 1 to 99")
    return v


def _date(v: Any) -> str:
    try:
        day = date.fromisoformat(v) if isinstance(v, str) and len(v) == 10 else None
    except ValueError:
        day = None
    if day is None or not 1970 <= day.year <= 2100:
        raise Unusable("the date must be a day such as 2025-10-17")
    return day.isoformat()


def _session(v: Any) -> str | None:
    return _line(v, "the session", MOST_NAME) or None


def _notes(v: Any) -> str | None:
    if not isinstance(v, str):
        raise Unusable("the notes must be text")
    text = "".join(c for c in v.replace("\r\n", "\n").replace("\r", "\n") if c in "\n\t" or c.isprintable()).strip()
    if len(text) > MOST_NOTES:
        raise Unusable(f"the notes can have at most {MOST_NOTES} characters")
    return text or None


def clean_tags(v: Any) -> list[str]:
    if not isinstance(v, list):
        raise Unusable("the tags must be a list")
    tags: dict[str, str] = {}
    for given in v:
        tag = _line(given, "a tag", MOST_TAG + 8).lstrip("#").strip(" ,")
        if len(tag) > MOST_TAG:
            raise Unusable(f"a tag can have at most {MOST_TAG} characters")
        if tag:
            tags.setdefault(tag.casefold(), tag)
    if len(tags) > MOST_TAGS:
        raise Unusable(f"a clip can have at most {MOST_TAGS} tags")
    return list(tags.values())


_CHECKS = {"exercise": _exercise, "lift": _lift, "load": _load, "set": _set, "date": _date, "session": _session, "notes": _notes, "tags": clean_tags}
_MAY_BE_NONE = ("load", "set", "session")  # where "none" is itself an answer, against what the names say


def checked(given: Any) -> dict[str, Any]:
    """`given` as it will be kept. A field left empty is left out, which gives the word back to the names."""
    if not isinstance(given, dict):
        raise Unusable("the details are not in the form this server expects")
    out: dict[str, Any] = {}
    for name, value in given.items():
        if name not in _CHECKS:
            raise Unusable(f"there is no such field: {name[:40]}")
        if value is None:
            if name in _MAY_BE_NONE:
                out[name] = None
            continue
        kept = _CHECKS[name](value)
        if kept not in (None, []):
            out[name] = kept
    return out


# ----------------------------------------------------------------------- reading and writing


def _raw(run: Path) -> dict[str, Any]:
    try:
        got = json.loads((run / META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def said(run: Path) -> dict[str, Any]:
    """The fields of a run's `meta.json`. One that makes no sense, in a file edited by hand, is passed over."""
    out: dict[str, Any] = {}
    for name, value in _raw(run).items():
        if name in _CHECKS:
            try:
                out |= checked({name: value})
            except Unusable:
                continue
    return out


def changed(before: dict[str, Any], change: Any) -> dict[str, Any]:
    """`before` with a change from the page: `set` fields to a value, `forget` them, `add_tags`, `remove_tags`,
    `rename_tag` from one name to another, or `replace` the lot, which is how a change is undone."""
    if not isinstance(change, dict) or not change or set(change) - {"set", "forget", "add_tags", "remove_tags", "rename_tag", "replace"}:
        raise Unusable("the change is not in the form this server expects")
    if "replace" in change:
        return checked(change["replace"])
    after = dict(before)
    given = change.get("set", {})
    kept = checked(given)
    for name in given:
        after.pop(name, None)
    after |= kept
    forget = change.get("forget", [])
    if not isinstance(forget, list) or any(n not in _CHECKS for n in forget):
        raise Unusable("the change is not in the form this server expects")
    for name in forget:
        after.pop(name, None)
    if "add_tags" in change or "remove_tags" in change:
        gone = {t.casefold() for t in clean_tags(change.get("remove_tags", []))}
        tags = [t for t in clean_tags([*after.get("tags", []), *clean_tags(change.get("add_tags", []))]) if t.casefold() not in gone]
        after.pop("tags", None)
        after |= {"tags": tags} if tags else {}
    if "rename_tag" in change:
        old, new = renaming(change["rename_tag"])
        if any(t.casefold() == old.casefold() for t in after.get("tags", [])):
            after["tags"] = clean_tags([new if t.casefold() == old.casefold() else t for t in after["tags"]])
    return after


def renaming(given: Any) -> tuple[str, str]:
    """(old, new) of `{"from": ..., "to": ...}`, the names tidied as tags are."""
    names = [clean_tags([given[k]]) for k in ("from", "to")] if isinstance(given, dict) and set(given) == {"from", "to"} else []
    if len(names) != 2 or not all(names):
        raise Unusable("renaming a tag takes the name it has and the name it is to have")
    return names[0][0], names[1][0]


def write(run: Path, fields: dict[str, Any]) -> None:
    """Put `fields` in a run's `meta.json`, all or nothing. Entries this version does not know are kept as they are."""
    other = {k: v for k, v in _raw(run).items() if k not in _CHECKS}
    path = run / META
    if not fields and not other:
        path.unlink(missing_ok=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    part = path.with_name(META + ".part")
    part.write_text(json.dumps({**{k: fields[k] for k in FIELDS if k in fields}, **other}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for left in reversed(range(20)):
        try:
            part.replace(path)
            return
        except PermissionError:  # on Windows, while another program has it open
            if not left:
                part.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def change_all(changes: Iterable[tuple[Path, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Make changes to several runs, each `(run folder, change)`: (before, after) for each. If any of them
    cannot be made, none is."""
    with _lock:
        plan: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
        for run, change in changes:
            before = said(run)
            plan.append((run, before, changed(before, change)))
        for run, before, after in plan:
            if after != before:
                write(run, after)
    return [(before, after) for _, before, after in plan]


# ------------------------------------------------------------------------------ in words


def load_text(load: dict[str, Any] | None) -> str:
    return f"{load['value']:g} {load['unit']}" if load else ""


def load_kg(load: dict[str, Any] | None) -> float | None:
    return load["value"] * (LB_TO_KG if load["unit"] == "lb" else 1.0) if load else None


def from_name(name: str) -> dict[str, Any]:
    """What a video's file name says about it, for filling in the form before it is analysed."""
    got = parse_name(name)
    return {"exercise": got.exercise if got.recognised else "", "load": got.load_text, "set": got.set_number,
            "names": {"load": got.load_text, "set": got.set_number}}


# --------------------------------------------------------------------- when it was recorded


def _container_time(video: Path) -> float | None:
    """The creation time an MP4 or MOV file carries, in seconds since 1970. Phones set it; many programs that
    convert or cut a video leave it at zero."""
    with video.open("rb") as f:
        at, end = 0, video.stat().st_size
        for _ in range(10_000):  # boxes, of which a sound file has a few dozen
            if at + 8 > end:
                return None
            f.seek(at)
            head = f.read(16)
            size, kind = struct.unpack(">I4s", head[:8])
            start = 8
            if size == 1 and len(head) == 16:
                size, start = struct.unpack(">Q", head[8:])[0], 16
            elif size == 0:
                size = end - at
            if size < start:
                return None
            if kind == b"moov":
                at, end = at + start, min(end, at + size)
                continue
            if kind == b"mvhd":
                f.seek(at + start)
                body = f.read(12)
                if len(body) < 12:
                    return None
                since = struct.unpack(">Q", body[4:12])[0] if body[0] == 1 else struct.unpack(">I", body[4:8])[0]
                return float(since - _SINCE_1904) if since else None
            at += size
    return None


def _name_time(name: str) -> float | None:
    """The time in names such as PXL_20240102_030405678.mp4, which Pixel phones give in UTC, or VID_20240102_190405.mp4."""
    m = re.search(r"(?<!\d)(20\d{2})[-_.]?([01]\d)[-_.]?([0-3]\d)[-_. T]+([0-2]\d)[-_.:]?([0-5]\d)[-_.:]?([0-5]\d)", name)
    if not m:
        return None
    try:
        when = datetime(*(int(g) for g in m.groups()), tzinfo=UTC if name.upper().startswith("PXL") else None)
        return when.timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def recorded(video: Path) -> tuple[float, str]:
    """(seconds since 1970, how that is known): "recorded" if the file or its name says when it was filmed, else
    "file", the file's own date, which copying or downloading may have changed."""
    sane = (datetime(1995, 1, 1, tzinfo=UTC).timestamp(), time.time() + 2 * 86400)
    try:
        inside = _container_time(video) if video.suffix.lower() in (".mp4", ".mov", ".m4v") else None
    except (OSError, struct.error):
        inside = None
    for when in (inside, _name_time(video.name)):
        if when is not None and sane[0] <= when <= sane[1]:
            return when, "recorded"
    return video.stat().st_mtime, "file"


def upload_time(given: str, path: Path) -> None:
    """Give an uploaded file the date it had on the computer it came from, which the browser passes on in milliseconds."""
    if re.fullmatch(r"\d{11,14}", given):
        when = int(given) / 1000
        if when < time.time() + 86400:
            os.utime(path, (when, when))
