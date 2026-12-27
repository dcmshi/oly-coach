"""The web server behind `oly-coach serve`. Standard library only, and only reachable from this machine.

What a request may reach is decided here and in `library.py`: the page's own files, a fixed list of
files inside run folders under the root, and the one video that belongs to a run. Requests name runs,
never paths. The page is served with a policy that forbids it to load anything from elsewhere.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
import webbrowser
from collections import OrderedDict
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar
from urllib.parse import parse_qs, unquote, urlsplit

from . import cloud, media, tracks
from .library import ANALYSIS, PREVIEW, VIDEO_TYPES, Library, NotFound

HOST, PORT = "127.0.0.1", 8421
STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".svg": "image/svg+xml"}
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; media-src 'self'; connect-src 'self'; "
          "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
CHUNK = 256 * 1024


class BadRange(ValueError):
    pass


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """(first, last) byte asked for by a Range header, or None for the whole file.

    One range is enough for video players. Several ranges, or a header that makes no sense, get the
    whole file, which the standard allows; a range outside the file is an error.
    """
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or m.group(1) == m.group(2) == "":
        return None
    if m.group(1) == "":  # the last so many bytes
        length = int(m.group(2))
        if length == 0 or size == 0:
            raise BadRange
        return max(0, size - length), size - 1
    first = int(m.group(1))
    last = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    if first >= size:
        raise BadRange
    return (first, last) if last >= first else None


class App:
    """The state shared by all requests."""

    def __init__(self, library: Library):
        self.library = library
        self.previews = media.Previews()
        self._lock = Lock()
        self._one_cloud = Lock()
        self._kept: OrderedDict[tuple, Any] = OrderedDict()

    def kept(self, key: tuple, make: Callable[[], Any]) -> Any:
        """`make()`, or its earlier result for the same key. The key holds the files' times, so a new analysis shows."""
        with self._lock:
            if key in self._kept:
                self._kept.move_to_end(key)
                return self._kept[key]
        value = make()
        with self._lock:
            self._kept[key] = value
            while len(self._kept) > 24:
                self._kept.popitem(last=False)
        return value

    def tracks(self, run_id: str) -> bytes:
        run = self.library.run_dir(run_id)
        times = [(run / n).stat().st_mtime_ns if (run / n).exists() else 0 for n in ("tracks.npz", ANALYSIS, "body3d.npz", "gapfill.npz")]
        return self.kept(("tracks", run, *times), lambda: tracks.message(run))

    def video_info(self, run_id: str) -> dict[str, Any]:
        run, video = self.library.run_dir(run_id), self.video(run_id)

        def make() -> dict[str, Any]:
            try:
                header, _ = tracks.unpack(self.tracks(run_id))
                n, fps = header["n"], header["fps"]
            except NotFound:  # no usable tracks: the video still plays, with nothing to line up
                n, fps = 0, 30.0
            return media.info(video, n, fps)

        return {**self.kept(("video", video, video.stat().st_mtime_ns), make), "preview": self.previews.status(run, video)["state"]}

    def cloud(self, run_id: str) -> Path:
        run = self.library.run_dir(run_id)
        with self._one_cloud:  # reading a recording takes seconds and a few hundred megabytes: one at a time
            return cloud.ensure(run)

    def video(self, run_id: str) -> Path:
        video = self.library.video(run_id)
        if video is None:
            raise NotFound("the video of this run was not found")
        return video


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "oly-coach", ""
    timeout = 120  # a paused player stops reading; it asks again from where it was
    app: ClassVar[App]

    # ------------------------------------------------------------------------ plumbing

    def log_message(self, format: str, *args: Any) -> None:
        pass  # a request per video chunk is noise; failures are printed by `_answer`

    def _head(self, status: int, kind: str, length: int, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        headers = {"Content-Type": kind, "Content-Length": str(length), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin", "Content-Security-Policy": POLICY}
        for name, value in (headers | (extra or {})).items():
            self.send_header(name, value)
        self.end_headers()

    def _bytes(self, data: bytes, kind: str, status: int = 200, extra: dict[str, str] | None = None) -> None:
        self._head(status, kind, len(data), extra)
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, value: Any, status: int = 200) -> None:
        self._bytes(json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8", status)

    def _file(self, path: Path, kind: str) -> None:
        stat = path.stat()
        tag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        extra = {"Accept-Ranges": "bytes", "ETag": tag, "Cache-Control": "no-cache"}
        if self.headers.get("If-None-Match") == tag and not self.headers.get("Range"):
            self._head(HTTPStatus.NOT_MODIFIED, kind, 0, extra)
            return
        wanted = self.headers.get("Range") if self.headers.get("If-Range") in (None, tag) else None
        try:
            span = byte_range(wanted, stat.st_size)
        except BadRange:
            self._head(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, kind, 0, {**extra, "Content-Range": f"bytes */{stat.st_size}"})
            return
        first, last = span or (0, stat.st_size - 1)
        if span:
            extra["Content-Range"] = f"bytes {first}-{last}/{stat.st_size}"
        with path.open("rb") as f:
            self._head(HTTPStatus.PARTIAL_CONTENT if span else HTTPStatus.OK, kind, last - first + 1, extra)
            if self.command == "HEAD":
                return
            f.seek(first)
            left = last - first + 1
            while left > 0:
                data = f.read(min(CHUNK, left))
                if not data:  # the file shrank under us: the promised length cannot be kept
                    self.close_connection = True
                    return
                self.wfile.write(data)
                left -= len(data)

    # -------------------------------------------------------------------------- routes

    def _from_here(self) -> bool:
        """Whether the request is for this server by its own name. Another site can point a host name at
        127.0.0.1 to read local servers through the browser; its Host header gives it away."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (origin is None or urlsplit(origin).netloc == self.headers.get("Host"))

    def _answer(self, routes: dict[str, Callable[[dict[str, str]], None]]) -> None:
        url = urlsplit(self.path)
        try:
            if not self._from_here():
                self._json({"error": "this server only answers to 127.0.0.1"}, HTTPStatus.FORBIDDEN)
                return
            query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            route = routes.get(url.path)
            if route is not None:
                route(query)
            elif self.command != "POST" and url.path.startswith("/static/"):
                self._static(unquote(url.path[len("/static/"):]))
            else:
                raise NotFound(f"no such page: {url.path}")
        except NotFound as e:
            self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)
        except (ConnectionError, TimeoutError):  # the browser moved on, as it does whenever a video is scrubbed
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - one bad run must not take the page down; it is told, and so is the console
            print(f"{self.path}: {type(e).__name__}: {e}", file=sys.stderr)
            self.close_connection = True
            with contextlib.suppress(OSError):
                self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_GET(self) -> None:
        self._answer({
            "/": lambda _q: self._static("index.html"),
            "/api/overview": lambda _q: self._json(self.app.library.overview()),
            "/api/clip": lambda q: self._json(self.app.library.clip(q.get("id", ""))),
            "/api/tracks": lambda q: self._bytes(self.app.tracks(q.get("id", "")), "application/octet-stream"),
            "/api/video": lambda q: self._json(self.app.video_info(q.get("id", ""))),
            "/api/preview": self._preview,
            "/media/video": self._video,
            "/media/preview": self._copy,
            "/media/cloud": lambda q: self._file(self.app.cloud(q.get("id", "")), "application/octet-stream"),
            "/media/file": lambda q: self._file(*self.app.library.file(q.get("id", ""), q.get("name", ""))),
        })

    do_HEAD = do_GET

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "0")  # nothing here takes a body; read a small one so the connection stays usable
        if length.isdigit() and int(length) <= CHUNK:
            self.rfile.read(int(length))
        else:
            self.close_connection = True
        self._answer({"/api/preview": self._start_preview})

    def _static(self, name: str) -> None:
        path = (STATIC / name).resolve() if re.fullmatch(r"[\w./-]+", name) else STATIC
        if not path.is_relative_to(STATIC.resolve()) or path.suffix not in STATIC_TYPES or not path.is_file():
            raise NotFound(f"no such file: {name}")
        self._file(path, STATIC_TYPES[path.suffix])

    def _video(self, q: dict[str, str]) -> None:
        video = self.app.video(q.get("id", ""))
        self._file(video, VIDEO_TYPES[video.suffix.lower()])

    def _copy(self, q: dict[str, str]) -> None:
        path = self.app.library.run_dir(q.get("id", "")) / PREVIEW
        if not path.is_file():
            raise NotFound("no playable copy of this video has been made")
        self._file(path, "video/mp4")

    def _preview(self, q: dict[str, str]) -> None:
        run_id = q.get("id", "")
        self._json(self.app.previews.status(self.app.library.run_dir(run_id), self.app.library.video(run_id)))

    def _start_preview(self, q: dict[str, str]) -> None:
        run_id = q.get("id", "")
        self._json(self.app.previews.start(self.app.library.run_dir(run_id), self.app.video(run_id)))


class Server(ThreadingHTTPServer):
    app: App
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"  # on Windows it would let two servers share the port


def make_server(root: str | Path, videos: str | Path | None = None, port: int = 0) -> Server:
    """A server on 127.0.0.1, not yet running. Port 0 takes any free one."""
    app = App(Library(root, videos))
    server = Server((HOST, port), type("BoundHandler", (Handler,), {"app": app}))
    server.app = app
    return server


def serve(root: str | Path, videos: str | Path | None = None, port: int | None = None, show: bool = False) -> int:
    """Run until interrupted. Without a port, the first free one from 8421 up is taken."""
    for given, what in ((root, "folder of runs"), (videos, "videos folder")):
        if given is not None and not Path(given).is_dir():
            print(f"{what} {given} does not exist", file=sys.stderr)
            return 1
    server = None
    for p in [port] if port is not None else range(PORT, PORT + 20):
        try:
            server = make_server(root, videos, p)
            break
        except OSError as e:
            why = e
    if server is None:
        print(f"could not start on port {port if port is not None else PORT}: {why}", file=sys.stderr)
        return 1
    n = len(server.app.library.overview()["clips"])
    url = f"http://{HOST}:{server.server_port}/"
    print(f"{n} analysed clip{'' if n == 1 else 's'} at {url}  (Ctrl+C to stop)", flush=True)
    if show:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.app.previews.stop()
        server.server_close()
    return 0
