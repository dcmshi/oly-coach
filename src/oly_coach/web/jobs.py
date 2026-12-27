"""Analyses started from the page: a queue that runs `oly-coach analyze`, one clip at a time.

Each runs in a process of its own. A fault in a native library ends that process and not the server, and
a running analysis can be cancelled by ending it. How far it is gets read from what it prints.
The queue lives as long as the server does; finished analyses are in their run folders regardless.
"""

from __future__ import annotations

import itertools
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import LIFTS
from .library import ANALYSIS

WAITING, RUNNING, DONE, FAILED, CANCELLED = "waiting", "running", "done", "failed", "cancelled"
_PROGRESS = re.compile(r"\s*(pose|bar|gapfill|body3d)\s*:\s*(\d+)/(\d+)(?: frames \(([\d.]+) fps\))?")
_SKIPPED = re.compile(r"(plate gap filling|3D body pass) skipped: (.+)")
HEIGHTS_CM = (100.0, 230.0)
TRIES = 2  # crashes in native code have been intermittent, as in batch


class BadRequest(ValueError):
    """The options make no sense, or the clip cannot be analysed now. The message is for the reader of the page."""


@dataclass(frozen=True)
class Options:
    """What the page lets one choose, checked. Everything else is as `analyze` has it by default."""

    lift: str | None = None
    height_cm: float | None = None
    body3d: bool = False
    fill_gaps: bool = False

    @classmethod
    def read(cls, given: Any) -> Options:
        given = {} if given is None else given
        if not isinstance(given, dict):
            raise BadRequest("the options are not in the form this server expects")
        lift, height = given.get("lift") or None, given.get("height_cm")
        if lift is not None and lift not in LIFTS:
            raise BadRequest("there is no analysis for that lift")
        if height is not None and (isinstance(height, bool) or not isinstance(height, int | float) or not HEIGHTS_CM[0] <= height <= HEIGHTS_CM[1]):
            raise BadRequest(f"the height must be between {HEIGHTS_CM[0]:.0f} and {HEIGHTS_CM[1]:.0f} cm")
        return cls(lift, float(height) if height is not None else None, given.get("body3d") is True, given.get("fill_gaps") is True)

    def flags(self) -> list[str]:
        return [*(["--lift", self.lift] if self.lift else []), *(["--height-cm", f"{self.height_cm:g}"] if self.height_cm else []),
                *(["--body3d"] if self.body3d else []), *(["--fill-gaps"] if self.fill_gaps else [])]

    def stages(self) -> list[str]:
        return ["pose", "bar", *(["gapfill"] if self.fill_gaps else []), *(["body3d"] if self.body3d else []), "report"]


def analyze_command(video: Path, out: Path, options: Options) -> list[str]:
    """An argument list, never a shell line. The paths are absolute, so none can pass for an option."""
    return [sys.executable, "-m", "oly_coach.cli", "analyze", str(video), "--out", str(out), "--no-video", *options.flags()]


@dataclass
class Job:
    id: int
    video: Path
    out: Path
    run: str  # the run's id once it is there
    options: Options
    clip: dict[str, str] = field(default_factory=dict)  # how the page named the video, to ask for it again
    state: str = WAITING
    stage: int = 0  # index into options.stages()
    done: int = 0  # frames, in this stage
    total: int = 0
    rate: float = 0.0  # frames a second
    why: str = ""  # in what way it failed
    skipped: list[str] = field(default_factory=list)  # optional passes that did not run, and why
    log: deque[str] = field(default_factory=lambda: deque(maxlen=60))
    added: float = field(default_factory=time.time)
    started: float | None = None
    ended: float | None = None
    process: subprocess.Popen | None = field(default=None, repr=False)

    def hear(self, line: str) -> None:
        """Take in one line of the analysis's output."""
        line = line.strip()
        stages = self.options.stages()
        m = _PROGRESS.match(line)
        if m and m.group(1) in stages:
            self.stage = stages.index(m.group(1))
            self.done, self.total, self.rate = int(m.group(2)), int(m.group(3)), float(m.group(4) or 0)
            if self.total and self.done >= self.total:  # what comes next prints nothing until it is under way
                self.stage, self.done, self.total, self.rate = min(self.stage + 1, len(stages) - 1), 0, 0, 0.0
            return
        if not line:
            return
        self.log.append(line)
        if m := _SKIPPED.match(line):
            self.skipped.append(line)
        if line.startswith(("lift:", "using cached tracks")):
            self.stage, self.done, self.total = (len(stages) - 1 if line.startswith("lift:") else stages.index("bar") + 1), 0, 0

    def view(self) -> dict[str, Any]:
        """The job as the page shows it. No paths of this machine beyond the run's own name."""
        o = self.options
        return {"id": self.id, "name": self.video.stem, "run": self.run, "clip": self.clip, "state": self.state, "stages": o.stages(), "stage": self.stage,
                "done": self.done, "total": self.total, "rate": self.rate, "why": self.why, "skipped": self.skipped,
                "log": list(self.log)[-14:] if self.state == FAILED else [], "added": self.added, "started": self.started, "ended": self.ended,
                "options": {"lift": o.lift, "height_cm": o.height_cm, "body3d": o.body3d, "fill_gaps": o.fill_gaps}}


def end_tree(process: subprocess.Popen) -> None:
    """End a process and all it started: the optional passes run in processes of their own, and on Windows the
    interpreter in a virtual environment is itself only a launcher."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()


class Queue:
    def __init__(self, command: Callable[[Path, Path, Options], Sequence[str]] = analyze_command):
        self._command = command
        self._jobs: dict[int, Job] = {}
        self._numbers = itertools.count(1)
        self._changed = threading.Condition()
        self._worker: threading.Thread | None = None
        self._closed = False

    def add(self, video: Path, out: Path, run: str, options: Options, clip: dict[str, str] | None = None,
            before: Callable[[], None] | None = None) -> Job:
        """Put a clip at the end of the queue. `before` is called first, once it is sure to be taken."""
        with self._changed:
            if self._closed:
                raise BadRequest("the server is stopping")
            if any(j.out == out for j in self._jobs.values() if j.state in (WAITING, RUNNING)):
                raise BadRequest("this clip is already waiting or being analysed")
            for old in [j.id for j in self._jobs.values() if j.out == out]:  # a new try replaces the record of the last
                del self._jobs[old]
            if before is not None:
                before()
            job = Job(next(self._numbers), video, out, run, options, clip or {})
            self._jobs[job.id] = job
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, daemon=True)
                self._worker.start()
            self._changed.notify_all()
        return job

    def get(self, job_id: int) -> Job | None:
        with self._changed:
            return self._jobs.get(job_id)

    def jobs(self) -> list[Job]:
        with self._changed:
            return list(self._jobs.values())

    def active(self) -> list[Job]:
        return [j for j in self.jobs() if j.state in (WAITING, RUNNING)]

    def cancel(self, job: Job) -> None:
        with self._changed:
            if job.state not in (WAITING, RUNNING):
                return
            job.state, job.ended = CANCELLED, time.time()
            process = job.process
        if process is not None:
            end_tree(process)

    def dismiss(self, job: Job) -> None:
        """Forget a job that is over. Its run folder, if it made one, stays."""
        with self._changed:
            if job.state not in (WAITING, RUNNING):
                self._jobs.pop(job.id, None)

    def close(self) -> None:
        """Cancel everything. For when the server stops: nothing it started should outlive it."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        for job in self.active():
            self.cancel(job)

    # ------------------------------------------------------------------------ the worker

    def _next(self) -> Job | None:
        with self._changed:
            while not self._closed:
                job = next((j for j in self._jobs.values() if j.state == WAITING), None)
                if job is not None:
                    job.state, job.started = RUNNING, time.time()
                    return job
                self._changed.wait()
        return None

    def _work(self) -> None:
        while (job := self._next()) is not None:
            why = ""
            try:
                for left in reversed(range(TRIES)):
                    code = self._run(job)
                    why = self._verdict(job, code)
                    if not why or job.state == CANCELLED or not self._crashed(code) or not left:
                        break
                    job.log.append(f"{why}; trying once more")
            except Exception as e:  # noqa: BLE001 - whatever went wrong with this one, the queue goes on
                why = f"it could not be started: {type(e).__name__}: {e}"
            with self._changed:
                if job.state == RUNNING:
                    job.state, job.why, job.ended = FAILED if why else DONE, why, time.time()

    def _run(self, job: Job) -> int:
        job.stage, job.done, job.total = 0, 0, 0
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONFAULTHANDLER": "1"}
        # In a group of its own, so that Ctrl+C in the server's window reaches the server, which then ends it properly.
        apart: dict[str, Any] = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True})
        process = subprocess.Popen(list(self._command(job.video, job.out, job.options)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, **apart)
        with self._changed:
            job.process = process
            gone = job.state != RUNNING
        if gone:  # cancelled in the moment it was being started
            end_tree(process)
        assert process.stdout is not None  # always a pipe
        for line in process.stdout:  # in text mode a carriage return ends a line too, and that is how progress is printed
            job.hear(line)
        return process.wait()

    @staticmethod
    def _crashed(code: int) -> bool:
        from ..cli import _EXIT_NAMES

        return code in _EXIT_NAMES or code < 0

    def _verdict(self, job: Job, code: int) -> str:
        """Why the analysis cannot be called done; empty if it can."""
        from ..cli import _EXIT_NAMES

        if self._crashed(code):
            return f"it crashed ({_EXIT_NAMES.get(code, f'signal {-code}')})"
        if code != 0:
            said = job.log[-1] if job.log else ""
            return said.removeprefix("error: ") or f"it stopped with code {code}"
        made = job.out / ANALYSIS
        fresh = made.is_file() and (job.started is None or made.stat().st_mtime >= job.started - 2)  # an earlier analysis may be there still
        return "" if fresh else "it finished without writing any results"
