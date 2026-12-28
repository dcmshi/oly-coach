"""The runs under a folder: what the overview and the clip page say about them, and where their videos are."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..meta import ClipMeta, parse_name
from . import details

SOURCE = "source.json"  # written by `analyze`: where the run's video is
ANALYSIS = "analysis.json"
PREVIEW = "web_preview.mp4"  # a copy the browser can play, made on request by media.py
TIMES = "web_times.json"  # when each video was recorded, so that a slow disk is asked only once
UPLOADS = "uploads"  # folder under the root for videos dropped on the page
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
API = 4  # goes up when the page needs a newer server than the one that is running
READABLE = (".mp4", ".mov", ".webm", ".mkv", ".avi")  # what `batch` looks for, and so what can be analysed from the page
SPEEDS = ("peak_velocity_mps", "peak_concentric_velocity_mps", "jerk_peak_velocity_mps")  # as in batch's index.md
_NOT_A_NAME = re.compile(r'[\\:\x00-\x1f<>"|?*]' if os.name == "nt" else r"\x00")  # what no file or folder can be called here
SEVERITY = {"good": 0, "info": 0, "warn": 1, "fault": 2}


class NotFound(LookupError):
    """There is no such run or file, or the request may not have it."""


def is_plain_path(rel: str) -> bool:
    """Whether `rel` is a relative path of ordinary names with forward slashes. Checked as text, before it
    touches the file system: on Windows even looking at a path such as //host/share goes out on the network."""
    return all(p not in ("", ".", "..") and not _NOT_A_NAME.search(p) for p in rel.split("/"))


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


def _older(run: Path, name: str) -> bool:
    """Whether one of a run's files was made before its latest analysis, and so shows an earlier one."""
    try:
        return (run / name).stat().st_mtime < (run / ANALYSIS).stat().st_mtime - 5
    except OSError:
        return False


def _review(run: Path) -> dict[str, Any] | None:
    from ..review import problems

    got = _read_json(run / "review.json")
    try:
        return {"model": str(got.get("model", "")), "problems": problems(got["review"]), "verdict": got["review"], "old": _older(run, "review.json")}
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


def _forward(an: dict[str, Any]) -> dict[str, Any]:
    """How far the analysis stands behind its forward and backward distances, as in `horizontal` of analysis.json.
    Runs from before it was written down only have a note, and that only when they were filmed too far off side-on."""
    said = an.get("horizontal")
    if isinstance(said, dict) and said.get("quality"):
        return said
    noted = any(n.startswith("Camera is about") for n in an.get("notes") or [])
    return {"quality": "left_out" if noted else "measured", "why": "it was filmed too far off side-on" if noted else "", "old": True}


class Library:
    """The runs under `root`, and optionally the folder their videos came from."""

    def __init__(self, root: str | Path, videos: str | Path | None = None):
        self.root = Path(root).resolve()
        self.videos = Path(videos).resolve() if videos else None
        self.naming = threading.Lock()  # held while a new file or folder is being named
        self._lock = threading.Lock()
        self._changing = threading.Lock()  # held while details are changed, so that the steps below are in the order they were made
        self._steps: deque[tuple[str, list[tuple[Path, dict[str, Any]]]]] = deque(maxlen=details.MOST_STEPS)  # (what was done, [(run, fields before)])
        self._entries: dict[Path, tuple[tuple, dict[str, Any]]] = {}
        self._times: dict[str, tuple[tuple[int, int], tuple[float, str]]] = {}
        self._new_times = False
        self._resolved: dict[Path, Path] = {}
        got = _read_json(self.root / TIMES)
        with contextlib.suppress(AttributeError, TypeError, ValueError):  # not a file of ours, or an old one: read them again
            self._times = {str(k): ((int(m), int(n)), (float(when), str(how))) for k, (m, n, when, how) in got.items()}
        self._by_name: dict[str, list[Path]] | None = None
        self.depth: tuple[str, ...] = ()  # how much deeper the runs sit than the videos, learnt from the runs that are there

    def can_add(self) -> None:
        """Refuse to add clips to a single run: its folder is not a place for others."""
        if (self.root / ANALYSIS).is_file():
            raise NotFound("this server shows a single run. To analyse more, start it with the folder the runs are in")

    # ---------------------------------------------------------------- runs and files

    def run_dir(self, run_id: str) -> Path:
        """The folder of a run named by its path relative to the root. Anything else is refused."""
        run = self.root
        if run_id != ".":
            if not is_plain_path(run_id):
                raise NotFound(f"no such run: {run_id}")
            run = self.root.joinpath(*run_id.split("/"))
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

    def _settled(self, path: Path) -> Path:
        """`path.resolve()`, asked of the disk once: listing a few hundred clips asks for the same ones each time.
        Only for listing. What serves a file resolves it afresh."""
        if path not in self._resolved:
            self._resolved[path] = path.resolve()
        return self._resolved[path]

    def _under_videos(self, parts: list[str], suffixes: Iterable[str] = VIDEO_TYPES, resolve: Callable[[Path], Path] = Path.resolve) -> Path | None:
        """The video at this relative path, given without its extension, or at the end of it: the runs may sit deeper
        than the videos, as in runs/block/day/clip and videos/day/clip.mp4."""
        if self.videos is None:
            return None
        for i in range(len(parts)):
            for suffix in suffixes:
                path = self.videos.joinpath(*parts[i:-1], parts[-1] + suffix)
                if path.is_file() and resolve(path).is_relative_to(self.videos):
                    return path
        return None

    def _index_videos(self) -> dict[str, list[Path]]:
        """Every video under the videos folder, by file name. What the program itself writes is not one."""
        found: dict[str, list[Path]] = {}
        if self.videos is not None:
            for folder, below, names in os.walk(self.videos):
                here = Path(folder)
                below[:] = [b for b in below if here / b != self.root and not (here / b / ANALYSIS).is_file()]
                for name in names:
                    if Path(name).suffix.lower() in VIDEO_TYPES:
                        found.setdefault(name, []).append(here / name)
        return found

    def video(self, run_id: str) -> Path | None:
        """The run's video: where `analyze` said it was, else at the same relative path under the videos
        folder, else the only file there with the name the report gives."""
        return self._video_of(run_id, self.run_dir(run_id), Path.resolve)

    def _video_of(self, run_id: str, run: Path, resolve: Callable[[Path], Path]) -> Path | None:
        said = _read_json(run / SOURCE)
        if isinstance(said, dict) and isinstance(said.get("video"), str):
            path = Path(said["video"])
            if path.suffix.lower() in VIDEO_TYPES and path.is_file():
                return path
        path = self._under_videos(run_id.split("/") if run_id != "." else [self.root.name], resolve=resolve)
        if path is not None or self.videos is None:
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
        name, _ = self._meta(run)
        notes = an.get("notes") or []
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
            "analysed_as": an.get("lift", ""), "lift_from": _lift_from(notes), "reps": reps,
            "unreliable": any(n.startswith("UNRELIABLE") for n in notes),
            "scale_doubt": any(n.startswith("Scale check") for n in notes),
            "forward": _forward(an), "consistency": an.get("consistency") or {},
            "body": (run / "body3d.npz").is_file(), "review": review["problems"] if review else None,
        }
        with self._lock:
            self._entries[run] = (stamp, entry)
        return entry

    def _recorded(self, video: Path) -> tuple[float, str]:
        stat = video.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            have = self._times.get(str(video))
        if not have or have[0] != stamp:
            have = (stamp, details.recorded(video))
            with self._lock:
                self._times[str(video)] = have
                self._new_times = True
        return have[1]

    def _keep_times(self) -> None:
        with self._lock:
            if not self._new_times or (self.root / ANALYSIS).is_file():
                return
            self._new_times = False
            text = json.dumps({k: [*stamp, *when] for k, (stamp, when) in self._times.items()}, ensure_ascii=False)
        with contextlib.suppress(OSError):  # a convenience: without it the next start is slower
            part = self.root / (TIMES + ".part")
            part.write_text(text, encoding="utf-8")
            part.replace(self.root / TIMES)

    def _about(self, run: Path, named: ClipMeta, video: Path | None, analysed_as: str) -> dict[str, Any]:
        """What a clip is called and where it belongs: what was typed on the page, else what its names say, else
        what the video and the analysis say. `names` is what it would be with nothing typed, to go back to."""
        said = details.said(run)
        when, how = None, ""
        with contextlib.suppress(OSError):  # the video went away a moment ago
            when, how = self._recorded(video) if video is not None else (None, "")
        moment = datetime.fromtimestamp(when) if when is not None else None
        names = {"exercise": named.exercise if named.recognised else "", "lift": analysed_as, "load": named.load_text, "set": named.set_number,
                 "date": moment.date().isoformat() if moment else None, "date_from": how}
        typed = parse_name(said["exercise"] + ".mp4") if said.get("exercise") else None
        load = said.get("load")
        out = {
            "exercise": said.get("exercise") or names["exercise"], "labelled": bool(said.get("exercise")) or named.recognised,
            "lift": said.get("lift") or (typed.lift if typed and typed.lift and analysed_as else "") or analysed_as,
            "load": details.load_text(load) if "load" in said else named.load_text, "load_kg": details.load_kg(load) if "load" in said else named.load_kg,
            "set": said.get("set", named.set_number),
            "session": said.get("session") or "", "no_session": "session" in said and said["session"] is None,
            "date": said.get("date") or names["date"], "date_from": "given" if "date" in said else how, "time": "", "when": when,
            "tags": said.get("tags", []), "notes_typed": said.get("notes", ""), "said": said, "names": names,
        }
        if moment and out["date"] == names["date"]:
            out["time"] = moment.strftime("%H:%M")
        elif out["date"]:  # another day than the video's own: the time of day is not known
            out["when"] = datetime.fromisoformat(out["date"] + "T12:00").timestamp()
        return out

    def change(self, wanted: Any, note: Any = None) -> list[dict[str, Any]]:
        """Change what is said about clips, given as [{"id": ..., "change": {...}}]. Returns each as the overview has it,
        with its fields `before`. The change is one step for `undo`, and `note` is what the page calls it."""
        if not isinstance(wanted, list) or not 0 < len(wanted) <= details.MOST_CLIPS or not all(isinstance(w, dict) for w in wanted):
            raise details.Unusable(f"between 1 and {details.MOST_CLIPS} clips can be changed at once")
        ids = [w.get("id") for w in wanted]
        if not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
            raise details.Unusable("the change is not in the form this server expects")
        runs = [self.run_dir(i) for i in ids]
        with self._changing:
            done = details.change_all((run, w.get("change")) for run, w in zip(runs, wanted))
            self._remember(note, [(run, before) for run, (before, after) in zip(runs, done) if after != before])
        return [{**self._shown(run), "before": before} for run, (before, _) in zip(runs, done)]

    def rename_tag(self, old: Any, new: Any, note: Any = None) -> tuple[int, list[dict[str, Any]]]:
        """Give a tag another name on every clip that has it, analysed or not. A clip that has both keeps one. Returns
        how many clips were changed and those the overview has, as `change` does. All of it is one step for `undo`."""
        change = {"rename_tag": {"from": old, "to": new}}
        details.changed({}, change)  # names that will not do are refused even if no clip has the tag
        runs = sorted(Path(folder) for folder, _, names in os.walk(self.root) if details.META in names)
        with self._changing:
            done = details.change_all((run, change) for run in runs)
            touched = [(run, before) for run, (before, after) in zip(runs, done) if after != before]
            self._remember(note, touched)
        return len(touched), self._told(touched)

    def undo(self) -> tuple[str, list[dict[str, Any]]]:
        """Take back the last change that has not been taken back yet: (what the page called it, its clips as they
        are again). A run folder that has gone since is left out."""
        with self._changing:
            if not self._steps:
                raise details.Unusable("there is nothing left to undo")
            note, was = self._steps[-1]
            was = [(run, before) for run, before in was if run.is_dir()]
            done = details.change_all((run, {"replace": before}) for run, before in was)
            self._steps.pop()
        return note, self._told([(run, before) for (run, _), (before, _) in zip(was, done)])

    def steps(self) -> int:
        """How many changes `undo` can still take back."""
        return len(self._steps)

    def _remember(self, note: Any, was: list[tuple[Path, dict[str, Any]]]) -> None:
        if was:
            self._steps.append((" ".join(note.split())[:200] if isinstance(note, str) else "", was))

    def _told(self, was: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Runs with their fields before, as `change` returns them. Those without results are not on the page."""
        out = []
        for run, before in was:
            with contextlib.suppress(NotFound):
                out.append({**self._shown(run), "before": before})
        return out

    def _shown(self, run: Path) -> dict[str, Any]:
        """One clip as the overview has it: its results, what is said about it, and whether its video is there."""
        entry = self._entry(run)
        if entry is None:
            raise NotFound(f"{ANALYSIS} of this run could not be read; analyse the clip again")
        video = self.video(entry["id"])
        return {**entry, **self._about(run, self._meta(run)[1], video, entry["analysed_as"]), "video": video is not None}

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
            out.append(self._without((base / cells[0]).with_suffix(""), kind, why))
        return out

    def _without(self, run: Path, kind: str, why: str, video: Path | None = None) -> dict[str, Any]:
        """A clip with no results: where its run would be (relative to the root), why it has none, and how to
        name its video to have it analysed, if the video can be found."""
        named = parse_name(run.name + ".mp4")
        video = video or self._under_videos(list(run.parts), READABLE, self._settled)
        given = None
        if video is not None:
            base = (UPLOADS, self.root / UPLOADS) if video.is_relative_to(self.root / UPLOADS) else ("videos", self.videos)
            given = {"where": base[0], "path": video.relative_to(base[1] or video.parent).as_posix()}
        about = self._about(self.root / run, named, video, "")
        return {"run": run.as_posix(), "folder": run.parent.as_posix(), "name": run.name, "kind": kind, "why": why, "video": given,
                **{k: about[k] for k in ("exercise", "load", "set", "session", "no_session", "date", "date_from", "time", "when", "tags")}}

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
                missing.append(self._without(here.relative_to(self.root), "unfinished", "the analysis did not finish"))
            if "index.md" in names:
                missing += self._not_analysed(here / "index.md")
                if here == self.root:
                    title = _heading(here / "index.md")
        self._by_name = self._index_videos()
        has_video: set[Path] = set()
        depths: Counter[tuple[str, ...]] = Counter()
        for run in found:
            rel = run.relative_to(self.root)
            entry = self._entry(run)
            if entry is None:
                missing.append({**self._without(rel, "unreadable", f"{ANALYSIS} could not be read; analyse the clip again"), "video": None})
                continue
            video = self._video_of(entry["id"], run, self._settled)
            if video is not None:
                has_video.add(self._settled(video))
                if self.videos is not None and video.is_relative_to(self.videos):
                    same = video.relative_to(self.videos).with_suffix("").parts
                    if rel.parts[-len(same):] == same:
                        depths[rel.parts[:-len(same)]] += 1
            clips.append({**entry, **self._about(run, self._meta(run)[1], video, entry["analysed_as"]), "video": video is not None})
        self.depth = depths.most_common(1)[0][0] if depths else ()
        clips.sort(key=lambda c: (natural(c["folder"]), natural(c["name"])))

        here_already = {(m["folder"], m["name"]) for m in missing} | {(c["folder"], c["id"].rsplit("/", 1)[-1]) for c in clips}
        waiting = [(self.run_for("videos", path.relative_to(self.videos).as_posix()), path) for same_name in self._by_name.values()
                   for path in same_name if self.videos is not None]
        waiting += [(self.run_for(UPLOADS, path.name), path) for path in (self.root / UPLOADS).glob("*")]
        for run, path in waiting:
            if path.suffix.lower() in READABLE and self._settled(path) not in has_video and (run.parent.as_posix(), run.name) not in here_already:
                missing.append(self._without(run, "new", "not analysed yet", path))
        missing.sort(key=lambda m: (natural(m["folder"]), natural(m["name"])))
        self._keep_times()
        return {"api": API, "title": title or self.root.name.replace("_", " "), "clips": clips, "missing": missing,
                "videos_folder": self.videos is not None}

    def run_for(self, where: str, path: str) -> Path:
        """Where the results of a video go, relative to the root: laid out as `batch` does for the videos folder, next
        to the runs that are there already, and at the top for an upload."""
        rel = Path(path).with_suffix("")
        return rel if where == UPLOADS else Path(*self.depth, rel)

    # -------------------------------------------------------------------------- clip

    def clip(self, run_id: str) -> dict[str, Any]:
        """Everything the clip page shows except the per-frame data."""
        run = self.run_dir(run_id)
        shown, an = self._shown(run), _read_json(run / ANALYSIS)
        for r in an["reps"]:
            r["failed"] = bool(r.get("failed"))
        notes = an.get("notes") or []
        return {
            **{k: v for k, v in shown.items() if k not in ("reps", "review", "unreliable", "scale_doubt")},
            "fps": an["fps"], "reps": an["reps"], "notes": notes, "facing": an.get("facing", 1),
            "scale": {"mm_per_px": 1000 * an["m_per_px"], "from": an.get("scale_source") or "plate",
                      "plate_mm_per_px": 1000 * an["plate_m_per_px"] if an.get("plate_m_per_px") else None,
                      "standing_mm_per_px": 1000 * an["height_m_per_px"] if an.get("height_m_per_px") else None, "why": an.get("scale_why") or "",
                      "stature_m": an.get("stature_m"), "stature_from": an.get("stature_source")},
            "files": [n for n in FILES if (run / n).is_file()], "old_files": [n for n in FILES if _older(run, n)],
            "tracks": (run / "tracks.npz").is_file(), "cloud": (run / SCENE).is_file() or (run / CLOUD).is_file(),
            "videos_folder": self.videos is not None, "review": _review(run),
            "options": {  # as this analysis was made, for making it again
                "lift": shown["lift"], "height_cm": round(100 * an["stature_m"], 1) if an.get("stature_source") == "given" and an.get("stature_m") else None,
                "body3d": any(n.startswith("Knee, hip, ankle, trunk") for n in notes), "fill_gaps": any(n.startswith("Plate gap filling") for n in notes)},
        }


def _heading(path: Path) -> str:
    try:
        with path.open(encoding="utf-8") as f:
            line = f.readline()
    except (OSError, UnicodeDecodeError):
        return ""
    return line[2:].strip() if line.startswith("# ") else ""
