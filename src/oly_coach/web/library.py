"""The runs under a folder: what the overview and the clip page say about them, and where their videos are."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

from ..meta import ClipMeta, parse_name

SOURCE = "source.json"  # written by `analyze`: where the run's video is
ANALYSIS = "analysis.json"
PREVIEW = "web_preview.mp4"  # a copy the browser can play, made on request by media.py
SCENE, CLOUD = "scene.rrd", "cloud.bin"  # the viewer recording, and the points cloud.py takes from it

# Files of a run that a request may name, and what they are served as.
FILES = {
    "keyframes.jpg": "image/jpeg",
    "bar_path.png": "image/png",
    "report.md": "text/plain; charset=utf-8",
    "review.md": "text/plain; charset=utf-8",
    "overlay.mp4": "video/mp4",
}
VIDEO_TYPES = {  # .mov is the same container as .mp4, and browsers are fussier about its own type
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
    ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".ogv": "video/ogg",
}
SPEEDS = ("peak_velocity_mps", "peak_concentric_velocity_mps", "jerk_peak_velocity_mps")  # as in batch's index.md
_NOT_A_NAME = re.compile(r'[\\:\x00-\x1f<>"|?*]' if os.name == "nt" else r"\x00")  # what no file or folder can be called here
SEVERITY = {"good": 0, "info": 0, "warn": 1, "fault": 2}


class NotFound(LookupError):
    """There is no such run or file, or the request may not have it."""


def remember_video(run: Path, video: Path) -> Path:
    """Write down where a run's video is, so that the web UI can play it."""
    out = run / SOURCE
    out.write_text(json.dumps({"video": str(video.resolve())}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def finite(v: Any) -> Any:
    """`v` with NaN and infinities as None: they are not JSON, and the page would refuse the whole answer."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [finite(x) for x in v]
    return v


def natural(text: str) -> list[tuple[int, int, str]]:
    """Sort key under which 'week 10' comes after 'week 9'."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", text.lower()) if p]


def _read_json(path: Path) -> Any:
    try:
        return finite(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def _title_in_report(run: Path) -> str:
    """The video's file name as the report's heading gives it; empty if there is none."""
    try:
        with (run / "report.md").open(encoding="utf-8") as f:
            line = f.readline()
    except (OSError, UnicodeDecodeError):
        return ""
    name = line[2:].strip() if line.startswith("# ") else ""
    return name if Path(name).suffix.lower() in VIDEO_TYPES else ""


def _review(run: Path) -> dict[str, Any] | None:
    from ..review import problems

    got = _read_json(run / "review.json")
    try:
        return {"model": str(got.get("model", "")), "problems": problems(got["review"]), "verdict": got["review"]}
    except (AttributeError, KeyError, TypeError):
        return None  # no review, or not one this version understands


def _lift_from(notes: list[str]) -> str:
    """How the lift type was chosen, when it was not simply read from the file name."""
    for n in notes:
        if n.startswith("Lift type from the pose classifier"):
            return "classifier"
        if n.startswith("Detected lift"):
            return "guessed"
    return ""


class Library:
    """The runs under `root`, and optionally the folder their videos came from."""

    def __init__(self, root: str | Path, videos: str | Path | None = None):
        self.root = Path(root).resolve()
        self.videos = Path(videos).resolve() if videos else None
        self._lock = threading.Lock()
        self._entries: dict[Path, tuple[tuple, dict[str, Any]]] = {}
        self._by_name: dict[str, list[Path]] | None = None

    # ---------------------------------------------------------------- runs and files

    def run_dir(self, run_id: str) -> Path:
        """The folder of a run named by its path relative to the root. Anything else is refused.

        The name is checked as text before it touches the file system: on Windows even looking at
        a path such as //host/share goes out on the network.
        """
        run = self.root
        if run_id != ".":
            parts = run_id.split("/")
            if any(p in ("", ".", "..") or _NOT_A_NAME.search(p) for p in parts):
                raise NotFound(f"no such run: {run_id}")
            run = self.root.joinpath(*parts)
        try:
            if run.resolve().is_relative_to(self.root) and (run / ANALYSIS).is_file():
                return run
        except OSError:
            pass
        raise NotFound(f"no such run: {run_id}")

    def file(self, run_id: str, name: str) -> tuple[Path, str]:
        """(path, content type) of one of a run's own files, from a fixed list."""
        path = self.run_dir(run_id) / name
        if name not in FILES or not path.is_file():
            raise NotFound(f"this run has no {name}")
        return path, FILES[name]

    def _index_videos(self) -> dict[str, list[Path]]:
        found: dict[str, list[Path]] = {}
        if self.videos is not None:
            for folder, _, names in os.walk(self.videos):
                for name in names:
                    if Path(name).suffix.lower() in VIDEO_TYPES:
                        found.setdefault(name, []).append(Path(folder) / name)
        return found

    def video(self, run_id: str) -> Path | None:
        """The run's video: where `analyze` said it was, else at the same relative path under the videos
        folder, else the only file there with the name the report gives."""
        run = self.run_dir(run_id)
        said = _read_json(run / SOURCE)
        if isinstance(said, dict) and isinstance(said.get("video"), str):
            path = Path(said["video"])
            if path.suffix.lower() in VIDEO_TYPES and path.is_file():
                return path
        if self.videos is None:
            return None
        parts = run_id.split("/") if run_id != "." else [self.root.name]
        for i in range(len(parts)):  # the runs may sit deeper than the videos: runs/block/day/clip, videos/day/clip
            for suffix in VIDEO_TYPES:
                path = self.videos.joinpath(*parts[i:-1], parts[-1] + suffix)
                if path.is_file() and path.resolve().is_relative_to(self.videos):
                    return path
        if self._by_name is None:
            self._by_name = self._index_videos()
        same = self._by_name.get(_title_in_report(run), [])
        return same[0] if len(same) == 1 and same[0].is_file() else None

    # ---------------------------------------------------------------------- overview

    def _meta(self, run: Path) -> tuple[str, ClipMeta]:
        said = _read_json(run / SOURCE)
        name = Path(said["video"]).name if isinstance(said, dict) and isinstance(said.get("video"), str) else ""
        name = name or _title_in_report(run) or run.name + ".mp4"  # a folder is named like its video, without the extension
        return name, parse_name(name)

    def _entry(self, run: Path) -> dict[str, Any] | None:
        """One clip as the overview needs it, cached until the run's files change."""
        stamp = tuple((run / n).stat().st_mtime_ns if (run / n).exists() else 0 for n in (ANALYSIS, "review.json", SOURCE, "body3d.npz"))
        with self._lock:
            have = self._entries.get(run)
        if have and have[0] == stamp:
            return have[1]
        an = _read_json(run / ANALYSIS)
        if not isinstance(an, dict) or not isinstance(an.get("reps"), list):
            return None
        rel = run.relative_to(self.root)
        name, meta = self._meta(run)
        notes = an.get("notes") or []
        angle = next((m for n in notes if (m := re.match(r"Camera is about (\d+)", n))), None)
        reps = []
        for r in an["reps"]:
            metrics, findings = r.get("metrics") or {}, r.get("findings") or []
            flagged = [f for f in findings if SEVERITY.get(f.get("severity"), 0)]
            flagged.sort(key=lambda f: -SEVERITY[f["severity"]])
            reps.append({
                "index": r["index"], "start": r["start"], "failed": bool(r.get("failed")),
                "speed": next((metrics[k] for k in SPEEDS if metrics.get(k) is not None), None),
                "worst": flagged[0]["severity"] if flagged else "",
                "flags": [[f["code"], f["severity"]] for f in flagged],
                "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
            })
        review = _review(run)
        entry = {
            "id": rel.as_posix(), "folder": rel.parent.as_posix() if rel.parts else ".", "name": Path(name).stem,
            "exercise": meta.exercise, "recognised": meta.recognised, "modifiers": list(meta.modifiers),
            "lift": an.get("lift", ""), "lift_from": _lift_from(notes), "set": meta.set_number,
            "load": meta.load_text, "load_kg": meta.load_kg, "reps": reps,
            "unreliable": any(n.startswith("UNRELIABLE") for n in notes),
            "scale_doubt": any(n.startswith("Scale check") for n in notes),
            "off_side_on": int(angle.group(1)) if angle else None,
            "body": (run / "body3d.npz").is_file(), "review": review["problems"] if review else None,
        }
        with self._lock:
            self._entries[run] = (stamp, entry)
        return entry

    def _not_analysed(self, index: Path) -> list[dict[str, Any]]:
        """Clips that a batch's index.md lists without results, and why."""
        out = []
        try:
            lines = index.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            return out
        base = index.parent.relative_to(self.root)
        for line in lines:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 7 or cells[3] or not re.match(r"(skipped|failed): ", cells[6]) or cells[0].startswith("["):
                continue
            kind, why = cells[6].split(": ", 1)
            rel = (base / cells[0]).as_posix()
            out.append({"path": rel, "folder": Path(rel).parent.as_posix(), "name": Path(rel).stem, "exercise": cells[1],
                        "load": cells[2], "kind": kind, "why": why})
        return out

    def overview(self) -> dict[str, Any]:
        """Every clip under the root in reading order, and the clips that have no analysis."""
        clips, missing, title = [], [], ""
        found: list[Path] = []
        for folder, below, names in os.walk(self.root):
            here = Path(folder)
            below.sort(key=natural)
            if ANALYSIS in names:
                found.append(here)
            elif "crash.log" in names or "tracks.npz" in names:
                rel = here.relative_to(self.root)
                missing.append({"path": rel.as_posix(), "folder": rel.parent.as_posix(), "name": here.name,
                                "exercise": parse_name(here.name + ".mp4").exercise, "load": parse_name(here.name + ".mp4").load_text,
                                "kind": "unfinished", "why": "the analysis did not finish; run it again"})
            if "index.md" in names:
                missing += self._not_analysed(here / "index.md")
                if here == self.root:
                    title = _heading(here / "index.md")
        self._by_name = self._index_videos()
        has_video: set[Path] = set()
        for run in found:
            entry = self._entry(run)
            if entry is None:
                rel = run.relative_to(self.root)
                missing.append({"path": rel.as_posix(), "folder": rel.parent.as_posix(), "name": run.name, "exercise": "", "load": "",
                                "kind": "unreadable", "why": f"{ANALYSIS} could not be read; analyse the clip again"})
                continue
            video = self.video(entry["id"])
            if video is not None:
                has_video.add(video.resolve())
            clips.append({**entry, "video": video is not None})
        clips.sort(key=lambda c: (natural(c["folder"]), natural(c["name"])))
        listed = {(m["folder"], m["name"]) for m in missing}
        for same_name in self._by_name.values():
            for path in same_name:
                rel = path.relative_to(self.videos) if self.videos else path
                if path.resolve() not in has_video and (rel.parent.as_posix(), path.stem) not in listed:
                    meta = parse_name(path)
                    missing.append({"path": rel.as_posix(), "folder": rel.parent.as_posix(), "name": path.stem, "exercise": meta.exercise,
                                    "load": meta.load_text, "kind": "new", "why": "not analysed yet"})
        missing.sort(key=lambda m: (natural(m["folder"]), natural(m["name"])))
        return {"title": title or self.root.name.replace("_", " "), "clips": clips, "missing": missing,
                "videos_folder": self.videos is not None}

    # -------------------------------------------------------------------------- clip

    def clip(self, run_id: str) -> dict[str, Any]:
        """Everything the clip page shows except the per-frame data."""
        run = self.run_dir(run_id)
        entry, an = self._entry(run), _read_json(run / ANALYSIS)
        if entry is None or an is None:
            raise NotFound(f"{ANALYSIS} of {run_id} could not be read; analyse the clip again")
        for r in an["reps"]:
            r["failed"] = bool(r.get("failed"))
        return {
            **{k: entry[k] for k in ("id", "folder", "name", "exercise", "recognised", "lift", "lift_from", "set", "load", "load_kg")},
            "fps": an["fps"], "reps": an["reps"], "notes": an.get("notes") or [], "facing": an.get("facing", 1),
            "scale": {"mm_per_px": 1000 * an["m_per_px"], "from": an.get("scale_source") or "plate",
                      "stature_m": an.get("stature_m"), "stature_from": an.get("stature_source")},
            "files": [n for n in FILES if (run / n).is_file()],
            "tracks": (run / "tracks.npz").is_file(), "body": entry["body"], "cloud": (run / SCENE).is_file() or (run / CLOUD).is_file(),
            "video": self.video(run_id) is not None, "videos_folder": self.videos is not None,
            "review": _review(run),
        }


def _heading(path: Path) -> str:
    try:
        with path.open(encoding="utf-8") as f:
            line = f.readline()
    except (OSError, UnicodeDecodeError):
        return ""
    return line[2:].strip() if line.startswith("# ") else ""
