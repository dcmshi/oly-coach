"""Thin timing wrapper around GEM-X's own CLI (gem-infer). Run with experiments/.venv-body3d.

    python run_gem.py [--no-shim] <gem-infer args...>

Installs the ROCm shim (see rocm_shim.py), then prints wall time, peak torch VRAM
and peak process RSS after the command finishes.
"""
import sys
import time

t0 = time.time()
import torch  # noqa: E402

import rocm_shim  # noqa: E402
from gem.inference.cli import main as gem_main  # noqa: E402

argv = sys.argv[1:]
if "--no-shim" in argv:
    argv.remove("--no-shim")
else:
    print("[run_gem] rocm shim installed:", rocm_shim.install(), flush=True)

t1 = time.time()
rc = 1
try:
    rc = gem_main(argv)
finally:
    t2 = time.time()
    print(f"[run_gem] import {t1 - t0:.1f}s  run {t2 - t1:.1f}s")
    if torch.cuda.is_available():
        print(
            f"[run_gem] peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
            f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB"
        )
    try:
        import psutil

        m = psutil.Process().memory_info()
        print(f"[run_gem] peak RSS {getattr(m, 'peak_wset', m.rss) / 2**30:.2f} GiB")
    except ImportError:
        pass
sys.exit(rc or 0)
