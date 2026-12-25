"""Write a manifest skeleton for the test bed from a folder of videos.

    uv run python testbed/make_manifest.py "path/to/videos"

The expected lift is guessed from each file name with oly_coach.meta.parse_name; `reps` is
left null for you to fill in after watching the clip. Check the lifts too: the guess is
only what the name says. Running it again on the same output keeps what you already
filled in and only adds clips that are new.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".avi")  # the same set `oly-coach batch` picks up


def scan(folder: Path, match: str | None = None) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if match:
        files = [p for p in files if match.lower() in str(p.relative_to(folder)).lower()]
    return files


def skeleton(video: Path, written: str) -> dict:
    """One manifest entry. `written` is the path as it should appear in the file."""
    from oly_coach.meta import parse_name

    clip = parse_name(video)
    if not clip.recognised:
        note = "file name does not say what the lift is: set \"lift\" by hand"
    elif clip.lift is None:
        note = f"'{clip.exercise}' has no analysis yet: leave \"lift\" null, or set the closest lift to test that"
    else:
        note = ""
    return {"video": written, "lift": clip.lift, "reps": None, "notes": note}


def build(folder: Path, out: Path, match: str | None = None, relative: bool = False) -> tuple[list[dict], int, int]:
    """Entries for every video under `folder`, merged with an existing manifest at `out`.

    Returns (entries, how many are new, how many were kept from the existing file).
    """
    existing: list[dict] = []
    if out.exists():
        data = json.loads(out.read_text(encoding="utf-8"))
        existing = data["clips"] if isinstance(data, dict) else data

    def key(written: str) -> str:
        p = Path(written).expanduser()
        return str((p if p.is_absolute() else out.parent / p).resolve()).lower()

    known = {key(e["video"]) for e in existing}
    entries, added = list(existing), 0
    for video in scan(folder, match):
        video = video.resolve()
        if str(video).lower() in known:
            continue
        written = video.as_posix()
        if relative:
            with contextlib.suppress(ValueError):  # not under the manifest's folder: keep it absolute
                written = video.relative_to(out.parent.resolve()).as_posix()
        entries.append(skeleton(video, written))
        added += 1
    return entries, added, len(existing)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="See testbed/README.md.")
    p.add_argument("folder", type=Path, help="folder to scan (recursively) for videos")
    p.add_argument("--out", type=Path, default=HERE / "manifest.json",
                   help="manifest to write or add to (default: testbed/manifest.json)")
    p.add_argument("--match", help="only files whose path under the folder contains this text (case-insensitive)")
    p.add_argument("--relative", action="store_true",
                   help="write video paths relative to the manifest when they are under its folder")
    args = p.parse_args(argv)
    if not args.folder.is_dir():
        print(f"not a folder: {args.folder}", file=sys.stderr)
        return 2
    entries, added, kept = build(args.folder, args.out, args.match, args.relative)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    need_lift = sum(e["lift"] is None for e in entries)
    need_reps = sum(e["reps"] is None for e in entries)
    print(f"{args.out}: {len(entries)} clips ({added} new, {kept} kept)")
    print(f"  to fill in by hand: reps for {need_reps} clips, lift for {need_lift} (see each entry's notes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
