"""Running an optional pass that lives in its own Python environment, as a separate program."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable, Sequence


class WorkerError(RuntimeError):
    pass


def run(cmd: Sequence[str], tag: str, say: Callable[[str], None] = print) -> tuple[int, str]:
    """Run `cmd`, passing its `<tag>:` progress lines to `say`. Returns (exit code, its last message).

    The message is the last `<tag>:` line on stderr, else the last line of stderr, else "".
    """
    # stderr goes to a file: model libraries are chatty there, and an unread pipe would fill and stall the worker
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        try:
            proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace")
        except OSError as e:
            raise WorkerError(f"could not start it: {e}") from e
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith(tag + ":"):
                say(line.strip())
        code = proc.wait()
        log.seek(0)
        lines = [ln.strip() for ln in log.read().splitlines() if ln.strip()]
    own = [ln.removeprefix(tag + ":").strip() for ln in lines if ln.startswith(tag + ":")]
    return code, own[-1] if own else lines[-1] if lines else ""
