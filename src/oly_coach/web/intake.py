"""Which video an analysis started from the page may read, and where its results go.

A video is named as (where, path): `videos` is the folder given with --videos, `uploads` the folder
inside the runs folder where files dropped on the page are kept. Nothing else can be named.
"""

from __future__ import annotations

import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Protocol

from . import details
from .jobs import BadRequest
from .library import ANALYSIS, READABLE, UPLOADS, Library, NotFound, is_plain_path

MOST_BYTES = 4 * 1024**3  # an hour of phone video; anything larger is not a clip of a lift
CHUNK = 1024 * 1024
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)  # device names on Windows, whatever follows the dot


class Body(Protocol):
    def read(self, size: int, /) -> bytes: ...


class Refused(BadRequest):
    """An upload that will not be taken, with the HTTP status that says why."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def safe_name(given: str) -> str:
    """A file name for an upload: the last part of what the browser sent, without anything a file system minds.

    The name is kept readable, because the lift, set and load are read from it.
    """
    name = unicodedata.normalize("NFC", given).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*')
    stem, dot, suffix = name.rpartition(".")
    suffix = f".{suffix.strip().lower()}" if dot else ""
    if suffix not in READABLE:
        raise Refused(415, f"{given[:80] or 'this file'} is not a video this can read. It takes {', '.join(READABLE)}.")
    stem = re.sub(r"\s+", " ", stem).strip(" .-~")[:120].strip(" .") or "clip"
    if _RESERVED.fullmatch(stem):
        stem = f"_{stem}"
    return stem + suffix


def free_name(root: Path, name: str) -> str:
    """`name`, or `name (2)` and so on: one that neither an upload nor a run folder has yet, whatever the letter case."""
    path = Path(name)
    taken = {p.stem.lower() for p in (root / UPLOADS).glob("*")} | {p.name.lower() for p in root.glob("*") if p.is_dir()} | {UPLOADS}
    stem, n = path.stem, 1
    while stem.lower() in taken:
        n += 1
        stem = f"{path.stem} ({n})"
    return stem + path.suffix


def receive(library: Library, given: str, length: int | None, body: Body, most: int = MOST_BYTES, modified: str = "") -> dict[str, Any]:
    """Write an upload to disk as it arrives. Returns how to name it when starting the analysis.
    `modified` is the date the file had where it came from, in milliseconds."""
    library.can_add()
    name = safe_name(given)
    if length is None:
        raise Refused(411, "the upload does not say how large it is")
    if length > most:
        raise Refused(413, f"{name} is {length / 1024**3:.1f} GB. The most this takes is {most / 1024**3:.0f} GB; trim it to the set first.")
    if length <= 0:
        raise Refused(400, f"{name} is empty")
    folder = library.root / UPLOADS
    folder.mkdir(exist_ok=True)
    if shutil.disk_usage(folder).free < length + 512 * 1024**2:
        raise Refused(507, "there is not enough room on the disk for this file")
    with library.naming:  # two uploads of the same name at once must not both find it free
        name = free_name(library.root, name)
        part = folder / (name + ".part")
        out = part.open("xb")
    try:
        with out:
            left = length
            while left > 0:
                data = body.read(min(CHUNK, left))
                if not data:
                    raise Refused(400, "the upload stopped before the end")
                out.write(data)
                left -= len(data)
        details.upload_time(modified, part)
        part.replace(folder / name)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {"where": UPLOADS, "path": name}


def locate(library: Library, clip: Any) -> tuple[Path, Path, str]:
    """(video, output folder, run id) for a clip named by the page, checked against what it may name.
    `where` can also be "run", with a run's id as the path: to analyse that clip again."""
    where, rel = (clip.get("where"), clip.get("path")) if isinstance(clip, dict) else (None, None)
    if not isinstance(where, str) or not isinstance(rel, str):
        raise NotFound("no such video")
    if where == "run":
        run, found = library.run_dir(rel), library.video(rel)
        if found is None:
            raise BadRequest("the video of this clip was not found, so it cannot be analysed again")
        return found.resolve(), run, rel
    library.can_add()
    base = {"videos": library.videos, UPLOADS: library.root / UPLOADS}.get(where)
    if base is None or not is_plain_path(rel) or Path(rel).suffix.lower() not in READABLE:
        raise NotFound("no such video")
    video = base.joinpath(*rel.split("/"))
    if not video.resolve().is_relative_to(base.resolve()) or not video.is_file():
        raise NotFound("no such video")
    out = library.root / library.run_for(where, rel)
    if out.exists() and not out.resolve().is_relative_to(library.root):
        raise NotFound("no such video")
    if (out / ANALYSIS).is_file():
        raise BadRequest("this clip has been analysed already")
    return video.resolve(), out, out.relative_to(library.root).as_posix()
