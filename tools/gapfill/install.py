"""Set up the optional plate gap-filling environment used by worker.py.

Run with any Python 3.12 (standard library only); `uv` and `git` must be on PATH:

    python tools/gapfill/install.py [--venv DIR] [--home DIR] [--dry-run]

What it does, skipping every step that is already complete:
  1. creates a virtual environment (default tools/gapfill/.venv)
  2. installs PyTorch (AMD ROCm build by default on Windows, plain `torch` elsewhere)
  3. installs the few other packages SAM 2 and the worker import
  4. clones facebookresearch/sam2 at a pinned commit into <home>/third_party/sam2 (used from
     source, not installed, so its optional CUDA extension is never built)
  5. downloads the SAM 2.1 checkpoint into <home>/checkpoints

--venv may point at an existing environment that already has PyTorch (for example the one made
by tools/body3d/install.py) so both optional passes share it; only missing packages are added.

All downloads are anonymous. No account, token or credential is asked for or used.
<home> defaults to $OLY_COACH_GAPFILL_HOME, else tools/gapfill/home.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

SAM2_REPO = "https://github.com/facebookresearch/sam2"
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"

# AMD ROCm PyTorch for Windows (RX 7000-series, gfx1100). Other GPUs: pass --torch-index/--torch-packages.
AMD_TORCH_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
AMD_TORCH_PACKAGES = ["torch[device-gfx1100]==2.15.0+rocm10.2.0", "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"]

# (module the code imports, requirement installed when that module is absent)
DEPENDENCIES = [
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("hydra", "hydra-core>=1.3.2"),
    ("iopath", "iopath>=0.1.10"),
    ("tqdm", "tqdm"),
    ("PIL", "pillow"),
    ("psutil", "psutil"),  # only for the peak-memory figure in the worker's summary line
]

CHECKPOINT_BASE = "https://dl.fbaipublicfiles.com/segment_anything_2/092824"
# model -> (file, size in bytes)
CHECKPOINTS = {
    "tiny": ("sam2.1_hiera_tiny.pt", 156008466),
    "small": ("sam2.1_hiera_small.pt", 184416285),
    "base_plus": ("sam2.1_hiera_base_plus.pt", 323606802),
}


def say(msg: str) -> None:
    print(f"gapfill install: {msg}", flush=True)


def run(cmd: list, cwd: Path | None = None) -> None:
    say("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def missing_modules(python: Path, names: list[str]) -> list[str]:
    """The top-level modules that environment cannot find (nothing heavy is imported)."""
    code = (
        "import sys, importlib.util as u\n"
        "print('\\n'.join(n for n in sys.argv[1:] if u.find_spec(n) is None))\n"
    )  # fmt: skip
    r = subprocess.run([str(python), "-c", code, *names], capture_output=True, text=True)
    return names if r.returncode != 0 else r.stdout.split()


def source_commit(source: Path) -> str | None:
    if not (source / ".git").exists():
        return None
    r = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def clone_source(source: Path) -> None:
    """Fetch exactly the pinned commit (shallow), without touching any other repository."""
    source.mkdir(parents=True, exist_ok=True)
    run(["git", "init", "--quiet"], cwd=source)
    run(["git", "fetch", "--quiet", "--depth", "1", SAM2_REPO, SAM2_COMMIT], cwd=source)
    run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=source)


def download(url: str, dest: Path, size: int) -> None:
    """Anonymous download to a .part file, renamed when the size is right."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "gapfill-install"})  # no auth header, ever
    done, step = 0, max(size // 10, 1)
    with urllib.request.urlopen(request) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
            if (done + len(chunk)) // step > done // step:
                say(f"  {dest.name}: {100 * (done + len(chunk)) // size}%")
            done += len(chunk)
    if done != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: got {done} bytes, expected {size}")
    os.replace(part, dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_home = os.environ.get("OLY_COACH_GAPFILL_HOME") or str(HERE / "home")
    ap.add_argument("--venv", default=str(HERE / ".venv"),
                    help="environment directory (default tools/gapfill/.venv); may be an existing one with PyTorch")  # fmt: skip
    ap.add_argument("--home", default=default_home, help="where the SAM 2 checkout and checkpoint live")
    ap.add_argument("--python", default="3.12", help="Python version for a new environment")
    windows = os.name == "nt"
    ap.add_argument("--torch-index", default=AMD_TORCH_INDEX if windows else None,
                    help="package index for PyTorch (default: AMD ROCm index on Windows, PyPI elsewhere)")  # fmt: skip
    ap.add_argument("--torch-packages", nargs="+", default=AMD_TORCH_PACKAGES if windows else ["torch", "torchvision"],
                    help="PyTorch requirement strings")  # fmt: skip
    ap.add_argument("--model", choices=tuple(CHECKPOINTS), default="tiny", help="which SAM 2.1 checkpoint to download")
    ap.add_argument("--dry-run", action="store_true", help="report what is present and what would be done; change nothing")
    args = ap.parse_args()

    venv, home = Path(args.venv).resolve(), Path(args.home).expanduser().resolve()
    python, source = venv_python(venv), home / "third_party" / "sam2"
    dry = args.dry_run
    for tool in ("uv", "git"):
        if shutil.which(tool) is None:
            say(f"`{tool}` was not found on PATH; install it first")
            return 1
    say(f"environment: {venv}")
    say(f"home:        {home}")

    # 1. environment
    if python.is_file():
        say("[1/5] environment exists - skipping")
    else:
        say("[1/5] creating environment")
        if not dry:
            run(["uv", "venv", "--no-config", venv, "--python", args.python])

    # 2. PyTorch. --no-config throughout: settings in an enclosing project's pyproject.toml
    # (such as a dependency override) must not apply to this environment.
    if python.is_file() and not missing_modules(python, ["torch", "torchvision"]):
        say("[2/5] PyTorch installed - skipping")
    else:
        say(f"[2/5] installing PyTorch: {' '.join(args.torch_packages)}" + (f" from {args.torch_index}" if args.torch_index else ""))
        if not dry:
            index = ["--index-url", args.torch_index] if args.torch_index else []
            run(["uv", "pip", "install", "--no-config", "--python", python, *index, *args.torch_packages])

    # 3. the other packages; only the ones whose module is absent, so a shared environment is not disturbed
    absent = missing_modules(python, [m for m, _ in DEPENDENCIES]) if python.is_file() else [m for m, _ in DEPENDENCIES]
    needed = [req for m, req in DEPENDENCIES if m in absent]
    if not needed:
        say("[3/5] other packages installed - skipping")
    else:
        say(f"[3/5] installing {' '.join(needed)}")
        if not dry:
            run(["uv", "pip", "install", "--no-config", "--python", python, *needed])

    # 4. SAM 2 source at the pinned commit
    have = source_commit(source)
    if have == SAM2_COMMIT:
        say(f"[4/5] SAM 2 checkout at {SAM2_COMMIT[:7]} - skipping")
    elif have is not None or (source.exists() and any(source.iterdir())):
        say(f"[4/5] {source} exists but is not SAM 2 at {SAM2_COMMIT[:7]} (found {have}); move it away and re-run")
        return 1
    else:
        say(f"[4/5] cloning {SAM2_REPO} at {SAM2_COMMIT[:7]} (about 120 MB)")
        if not dry:
            clone_source(source)

    # 5. checkpoint
    name, size = CHECKPOINTS[args.model]
    dest, url = home / "checkpoints" / name, f"{CHECKPOINT_BASE}/{name}"
    if dest.is_file() and dest.stat().st_size == size:
        say(f"[5/5] {name} present ({size / 1e6:.0f} MB) - skipping")
    else:
        say(f"[5/5] downloading {name}  {size / 1e6:.0f} MB  <- {url}")
        if not dry:
            download(url, dest, size)

    if dry:
        say("dry run: nothing was changed")
    else:
        say("done. Use this python to run worker.py:")
        say(f"  {python}")
        if home != (HERE / "home").resolve():
            say(f"and set OLY_COACH_GAPFILL_HOME={home}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        say(f"command failed with exit code {exc.returncode}")
        sys.exit(1)
    except (OSError, RuntimeError) as exc:
        say(f"failed: {exc}")
        sys.exit(1)
