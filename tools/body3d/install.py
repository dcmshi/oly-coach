"""Set up the optional 3D body-pose environment used by worker.py.

Run with any Python 3.12 (standard library only); `uv` and `git` must be on PATH:

    python tools/body3d/install.py [--venv DIR] [--home DIR] [--dry-run]

What it does, skipping every step that is already complete:
  1. creates a virtual environment (default tools/body3d/.venv)
  2. installs PyTorch (AMD ROCm build by default on Windows, plain `torch` elsewhere)
  3. clones NVIDIA GEM-X at a pinned commit into <home>/vendor/GEM-X
  4. installs GEM-X and CPU onnxruntime into the environment
  5. downloads the Body Pose checkpoint and the SOMA body-model assets into <home>/checkpoints

All downloads are anonymous. No account, token or credential is asked for or used.
<home> defaults to $OLY_COACH_BODY3D_HOME, else tools/body3d/home.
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

GEMX_REPO = "https://github.com/NVlabs/GEM-X"
GEMX_COMMIT = "4aef1452e5df171deff4f293c08e643eb450981e"

# AMD ROCm PyTorch for Windows (RX 7000-series, gfx1100). Other GPUs: pass --torch-index/--torch-packages.
AMD_TORCH_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
AMD_TORCH_PACKAGES = ["torch[device-gfx1100]==2.15.0+rocm10.2.0", "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"]

HF = "https://huggingface.co"
GEMX_WEIGHTS_REV = "b111f2dcf3ebcf57965fd53499cb645dfa5ba25c"
SOMA_ASSETS_REV = "v0.3.3"
# (url, path under <home>, size in bytes)
DOWNLOADS = [
    (f"{HF}/nvidia/GEM-X/resolve/{GEMX_WEIGHTS_REV}/body_s240000.ckpt", "checkpoints/gemx/body_s240000.ckpt", 3538753341),
    (f"{HF}/nvidia/GEM-X/resolve/{GEMX_WEIGHTS_REV}/LICENSE", "checkpoints/gemx/LICENSE", 11387),
    (f"{HF}/nvidia/SOMA-X/resolve/{SOMA_ASSETS_REV}/SOMA_neutral.npz", "checkpoints/soma/SOMA_neutral.npz", 26608121),
    (f"{HF}/nvidia/SOMA-X/resolve/{SOMA_ASSETS_REV}/SOMA_template_rig.usda", "checkpoints/soma/SOMA_template_rig.usda", 28306038),
    (
        f"{HF}/nvidia/SOMA-X/resolve/{SOMA_ASSETS_REV}/SOMA_procedural_transforms.json",
        "checkpoints/soma/SOMA_procedural_transforms.json",
        20045,
    ),
    (f"{HF}/nvidia/SOMA-X/resolve/{SOMA_ASSETS_REV}/correctives_model.pt", "checkpoints/soma/correctives_model.pt", 70549157),
    (f"{HF}/nvidia/SOMA-X/resolve/{SOMA_ASSETS_REV}/LICENSE", "checkpoints/soma/LICENSE", 11387),
]


def say(msg: str) -> None:
    print(f"body3d install: {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    say("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has_packages(python: Path, names: list[str]) -> bool:
    """True if every distribution is installed in that environment (no heavy imports)."""
    code = (
        "import sys, importlib.metadata as m\n"
        "for n in sys.argv[1:]:\n"
        "    try: m.version(n)\n"
        "    except m.PackageNotFoundError: sys.exit(1)\n"
    )
    return subprocess.run([str(python), "-c", code, *names], capture_output=True).returncode == 0


def vendor_commit(vendor: Path) -> str | None:
    if not (vendor / ".git").exists():
        return None
    r = subprocess.run(["git", "-C", str(vendor), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def clone_vendor(vendor: Path) -> None:
    """Fetch exactly the pinned commit (shallow), without touching any other repository."""
    vendor.mkdir(parents=True, exist_ok=True)
    run(["git", "init", "--quiet"], cwd=vendor)
    run(["git", "fetch", "--quiet", "--depth", "1", GEMX_REPO, GEMX_COMMIT], cwd=vendor)
    run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=vendor)


def download(url: str, dest: Path, size: int) -> None:
    """Anonymous download to a .part file, renamed when the size is right."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "body3d-install"})  # no auth header, ever
    done, step = 0, max(size // 20, 1)
    with urllib.request.urlopen(request) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
            if (done + len(chunk)) // step > done // step and size > (50 << 20):
                say(f"  {dest.name}: {100 * (done + len(chunk)) // size}%")
            done += len(chunk)
    if done != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: got {done} bytes, expected {size}")
    os.replace(part, dest)


def gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_home = os.environ.get("OLY_COACH_BODY3D_HOME") or str(HERE / "home")
    ap.add_argument("--venv", default=str(HERE / ".venv"), help="environment directory (default tools/body3d/.venv)")
    ap.add_argument("--home", default=default_home, help="where the GEM-X checkout and weights live")
    ap.add_argument("--python", default="3.12", help="Python version for a new environment")
    windows = os.name == "nt"
    ap.add_argument("--torch-index", default=AMD_TORCH_INDEX if windows else None,
                    help="package index for PyTorch (default: AMD ROCm index on Windows, PyPI elsewhere)")  # fmt: skip
    ap.add_argument("--torch-packages", nargs="+", default=AMD_TORCH_PACKAGES if windows else ["torch", "torchvision"],
                    help="PyTorch requirement strings")  # fmt: skip
    ap.add_argument("--dry-run", action="store_true", help="report what is present and what would be done; change nothing")
    args = ap.parse_args()

    venv, home = Path(args.venv).resolve(), Path(args.home).expanduser().resolve()
    python, vendor = venv_python(venv), home / "vendor" / "GEM-X"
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

    # 2. PyTorch
    if python.is_file() and has_packages(python, ["torch", "torchvision"]):
        say("[2/5] PyTorch installed - skipping")
    else:
        say(f"[2/5] installing PyTorch: {' '.join(args.torch_packages)}" + (f" from {args.torch_index}" if args.torch_index else ""))
        if not dry:
            index = ["--index-url", args.torch_index] if args.torch_index else []
            run(["uv", "pip", "install", "--no-config", "--python", python, *index, *args.torch_packages])

    # 3. GEM-X source at the pinned commit
    have = vendor_commit(vendor)
    if have == GEMX_COMMIT:
        say(f"[3/5] GEM-X checkout at {GEMX_COMMIT[:7]} - skipping")
    elif have is not None or (vendor.exists() and any(vendor.iterdir())):
        say(f"[3/5] {vendor} exists but is not GEM-X at {GEMX_COMMIT[:7]} (found {have}); move it away and re-run")
        return 1
    else:
        say(f"[3/5] cloning {GEMX_REPO} at {GEMX_COMMIT[:7]} (about 140 MB)")
        if not dry:
            clone_vendor(vendor)

    # 4. GEM-X + onnxruntime. --no-config: a `uv` override in an enclosing project's pyproject.toml
    # (such as one that drops plain onnxruntime on Windows) must not apply to this environment.
    if python.is_file() and has_packages(python, ["gem", "py-soma-x", "onnxruntime"]):
        say("[4/5] GEM-X and dependencies installed - skipping")
    else:
        say("[4/5] installing GEM-X and dependencies")
        if not dry:
            run(["uv", "pip", "install", "--no-config", "--python", python, "-e", vendor, "onnxruntime>=1.20,<2"])

    # 5. weights and body-model assets
    todo = [(u, home / p, s) for u, p, s in DOWNLOADS if not ((home / p).is_file() and (home / p).stat().st_size == s)]
    present = len(DOWNLOADS) - len(todo)
    if not todo:
        say(f"[5/5] all {len(DOWNLOADS)} weight/asset files present ({gb(sum(s for *_, s in DOWNLOADS))}) - skipping")
    else:
        say(f"[5/5] {present}/{len(DOWNLOADS)} files present; downloading {len(todo)} files, {gb(sum(s for *_, s in todo))} in total:")
        for url, dest, size in todo:
            say(f"  {dest.relative_to(home)}  {size / 1e6:.1f} MB  <- {url}")
        if not dry:
            for url, dest, size in todo:
                download(url, dest, size)

    if dry:
        say("dry run: nothing was changed")
    else:
        say("done. Use this python to run worker.py:")
        say(f"  {python}")
        if home != (HERE / "home").resolve():
            say(f"and set OLY_COACH_BODY3D_HOME={home}")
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
