#!/usr/bin/env python3
"""
Set up everything DarkNexus needs that is not part of the git repository.

Steps (run in this order; by default all of them):
  venv       create .venv and install the Python packages from requirements.txt
  blackhawk  download BlackHawk, compile BlackHawk_inst.x / BlackHawk_tot.x and write
             the parameter file used by source/blackhawk_interface.py
  relext     copy the example inputs RelExt/examples/*.dat to RelExt/dataInput/examples/
             (existing files are kept), configure RelExt with CMake and compile the model
             executable(s) (default: cxsm)
  check      run paths.checkPaths() inside the venv and look for the RelExt executables

Every step can be re-run safely: existing downloads, builds and the venv are reused, and
an existing BlackHawk parameter file is only replaced with --reset-params.

Examples:
  python3 build.py                     # full setup
  python3 build.py relext -j 8         # only (re)build RelExt
  python3 build.py blackhawk --reset-params
  python3 build.py --blackhawk-archive ~/Downloads/blackhawk_v3.0.tar.bz2   # offline

Only the standard library is used here, because this script runs before the venv exists.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Directory and file names come from source/paths.py so they are defined in one place.
# paths.py only imports os/pathlib, so this works before the venv exists. Only the names
# are taken from it; locations are built from ROOT, the folder of this script.
sys.path.insert(0, str(ROOT))
from source import paths as project_paths  # noqa: E402

VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"

BLACKHAWK_VERSION = "v3.0"
BLACKHAWK_DIR = ROOT / project_paths.BLACKHAWKDIR.name
BLACKHAWK_PARAMFILE = BLACKHAWK_DIR / project_paths.BLACKHAWKFILE.name
BLACKHAWK_URL = (
    f"https://blackhawk.hepforge.org/downloads?f=blackhawk_{BLACKHAWK_VERSION}.tar.bz2"
)
# SHA-256 of the official archive, checked so that a truncated download or a silently
# re-released archive does not go unnoticed. Update it together with BLACKHAWK_VERSION.
BLACKHAWK_SHA256 = "c8bf4cccac28e8adf598f793d093d8b8afece7fe23ec4ddc8fcf770776f9f1b3"
BLACKHAWK_EXECUTABLES = ("BlackHawk_inst", "BlackHawk_tot")

# Changes to BlackHawk's parameters.txt that give the DarkNexus parameter file.
# Values are written verbatim; the comments in the file are kept.
BLACKHAWK_SETTINGS = {
    # --- physics setup: Hayward PBHs emitting one scalar DM particle, primary spectra only
    "metric": "5",  # 5 = Hayward
    "grav": "1.",  # emit gravitons
    "add_DM": "1.",  # add one DM particle ...
    "spin_DM": "0.",  # ... with spin 0
    "dof_DM": "1.",  # ... and 1 degree of freedom
    "primary_only": "1",  # no secondary spectra
    "hadronization_choice": "1",  # HERWIG (not used while primary_only = 1)
    "limit": "6000",  # iteration limit of the time evolution
    # --- not used by the Hayward metric; set to the values of the original setup
    "amax": "0.5",
    "Qmax": "0.7",
    "epsilon_LQG": "0.0",
    # --- placeholders: overwritten before every run by source/evaporation.py and
    #     source/blackhawk_interface.py (destination_folder, masses, l, m_DM, energy range)
    "destination_folder": "darknexus",
    "Mmin": "1e13",
    "Mmax": "1e13",
    "l_hayward": "0.95",
    "m_DM": "10.",
    "Emax": "1e18",
}

RELEXT_DIR = ROOT / project_paths.RELEXTDIR.name
RELEXT_BUILD_DIR = RELEXT_DIR / project_paths.RELEXT_BUILDDIR.name
RELEXT_INPUT_DIR = RELEXT_DIR / project_paths.RELEXT_INPUTDIR.name
RELEXT_OUTPUT_DIR = RELEXT_DIR / project_paths.RELEXT_OUTPUTDIR.name
# Tracked example inputs; copied to dataInput/examples/, which is not tracked because the
# code edits its input files (e.g. main.py sets MA1 in cxsm_example.dat).
RELEXT_EXAMPLES_DIR = RELEXT_DIR / "examples"
RELEXT_DEFAULT_MODELS = ("cxsm",)

STEPS = ("venv", "blackhawk", "relext", "check")


class BuildError(Exception):
    pass


# ----------------------------------------------------------------------------- helpers


def info(msg):
    print(f"==> {msg}", flush=True)


def run(cmd, cwd=ROOT, env=None):
    print("    $ " + " ".join(str(c) for c in cmd), flush=True)
    try:
        subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)
    except FileNotFoundError as e:
        raise BuildError(f"command not found: {cmd[0]}") from e
    except subprocess.CalledProcessError as e:
        raise BuildError(f"command failed with exit code {e.returncode}: {cmd[0]} ...") from e


def require(*programs, hint=""):
    missing = [p for p in programs if shutil.which(p) is None]
    if missing:
        raise BuildError(f"required program(s) not found: {', '.join(missing)}. {hint}")


def venv_python():
    sub = "Scripts" if os.name == "nt" else "bin"
    exe = "python.exe" if os.name == "nt" else "python"
    return VENV_DIR / sub / exe


# -------------------------------------------------------------------------------- venv


def step_venv(args):
    py = venv_python()
    if py.is_file():
        info(f"Using existing virtual environment {VENV_DIR}")
    else:
        info(f"Creating virtual environment {VENV_DIR}")
        run([sys.executable, "-m", "venv", VENV_DIR])
        if not py.is_file():
            raise BuildError(
                f"venv creation did not produce {py}. On Debian/Ubuntu install the "
                "'python3-venv' package and delete the incomplete .venv folder."
            )
    info("Installing Python packages")
    run([py, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQUIREMENTS])


# --------------------------------------------------------------------------- blackhawk


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "DarkNexus-build"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last_pct = 0, -10
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done // total
                if pct >= last_pct + 10:
                    print(f"    {pct:3d}% of {total / 1e6:.0f} MB", flush=True)
                    last_pct = pct


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(archive, dest, top):
    """Extract `archive` into `dest`, refusing members outside the `top` folder."""
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            name = Path(m.name)
            if name.is_absolute() or ".." in name.parts or name.parts[0] != top:
                raise BuildError(f"unexpected path in BlackHawk archive: {m.name}")
            if m.issym() or m.islnk():
                raise BuildError(f"unexpected link in BlackHawk archive: {m.name}")
        if hasattr(tarfile, "data_filter"):  # Python >= 3.12 and recent patch releases
            tar.extractall(dest, members=members, filter="data")
        else:
            tar.extractall(dest, members=members)


def _fetch_blackhawk(archive):
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".blackhawk-download-") as tmp:
        tmp = Path(tmp)
        if archive is None:
            info(f"Downloading BlackHawk {BLACKHAWK_VERSION} from {BLACKHAWK_URL}")
            archive = tmp / f"blackhawk_{BLACKHAWK_VERSION}.tar.bz2"
            try:
                _download(BLACKHAWK_URL, archive)
            except OSError as e:
                raise BuildError(
                    f"download failed ({e}). Download the archive by hand from "
                    "https://blackhawk.hepforge.org/ and pass it with --blackhawk-archive."
                ) from e
        else:
            archive = Path(archive).expanduser().resolve()
            info(f"Using BlackHawk archive {archive}")

        digest = _sha256(archive)
        if digest != BLACKHAWK_SHA256:
            raise BuildError(
                f"SHA-256 mismatch for {archive.name}:\n    expected {BLACKHAWK_SHA256}\n"
                f"    got      {digest}\nThe download may be incomplete, or HEPForge "
                "released a different archive (then update BLACKHAWK_SHA256 in build.py)."
            )

        info("Extracting")
        extract_dir = tmp / "extract"
        _safe_extract(archive, extract_dir, BLACKHAWK_DIR.name)
        # move into place only once complete, so an aborted run leaves no half folder
        os.replace(extract_dir / BLACKHAWK_DIR.name, BLACKHAWK_DIR)


def _compile_blackhawk():
    require("make", hint="Install make and a C compiler (e.g. gcc).")
    # No -j: src/Makefile adds every object to libblackhawk.a with its own `ar` call, and
    # parallel `ar` runs on the same archive drop members (-> undefined references).
    make = ["make"]
    if os.environ.get("CC"):  # e.g. CC=clang python3 build.py
        make.append(f"CC={os.environ['CC']}")
    else:
        require("gcc", hint="Install gcc, or set CC to another C compiler.")
    info("Compiling BlackHawk")
    run(make, cwd=BLACKHAWK_DIR)  # builds src/libblackhawk.a
    run(make + list(BLACKHAWK_EXECUTABLES), cwd=BLACKHAWK_DIR)
    for exe in BLACKHAWK_EXECUTABLES:
        if not (BLACKHAWK_DIR / f"{exe}.x").is_file():
            raise BuildError(f"BlackHawk build did not produce {exe}.x")


def _param_regex(name):
    # same pattern as source/blackhawk_interface.py
    return rf"^([ \t]*{re.escape(name)}[ \t]*=[ \t]*)([^\s#]+)"


def _write_blackhawk_parameters(reset):
    if BLACKHAWK_PARAMFILE.exists() and not reset:
        info(f"Keeping existing parameter file {BLACKHAWK_PARAMFILE.name} (--reset-params to regenerate)")
        return
    template = BLACKHAWK_DIR / "parameters.txt"
    if not template.is_file():
        raise BuildError(f"BlackHawk template {template} not found")

    # upstream uses CRLF line endings; write plain LF
    text = template.read_text(encoding="utf-8").replace("\r\n", "\n")
    for name, value in BLACKHAWK_SETTINGS.items():
        text, n = re.subn(
            _param_regex(name),
            lambda m: m.group(1) + value,
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if n == 0:
            raise BuildError(f"parameter '{name}' not found in {template}")
    BLACKHAWK_PARAMFILE.write_text(text, encoding="utf-8")
    info(f"Wrote parameter file {BLACKHAWK_PARAMFILE}")


def step_blackhawk(args):
    if BLACKHAWK_DIR.is_dir():
        info(f"Using existing {BLACKHAWK_DIR.name}/ (delete it to download again)")
    else:
        _fetch_blackhawk(args.blackhawk_archive)
    (BLACKHAWK_DIR / "results").mkdir(exist_ok=True)
    _compile_blackhawk()
    _write_blackhawk_parameters(args.reset_params)


# ------------------------------------------------------------------------------ relext


def _prepare_relext_data():
    """RelExt reads ../dataInput and writes ../dataOutput (relative to build/)."""
    RELEXT_OUTPUT_DIR.mkdir(exist_ok=True)
    target = RELEXT_INPUT_DIR / "examples"
    target.mkdir(parents=True, exist_ok=True)
    for src in sorted(RELEXT_EXAMPLES_DIR.glob("*.dat")):
        dest = target / src.name
        if dest.exists():
            continue  # never overwrite inputs the user (or the code) has edited
        shutil.copy2(src, dest)
        info(f"Copied example input {dest.relative_to(ROOT)}")


def step_relext(args):
    _prepare_relext_data()
    require("cmake", hint="Install CMake >= 3.22 and a C++17 compiler.")
    info("Configuring RelExt")
    run(["cmake", "-S", RELEXT_DIR, "-B", RELEXT_BUILD_DIR])
    info(f"Compiling RelExt model(s): {', '.join(args.relext_models)}")
    run(
        ["cmake", "--build", RELEXT_BUILD_DIR, "--parallel", args.jobs, "--target"]
        + list(args.relext_models)
    )
    for model in args.relext_models:
        if not (RELEXT_BUILD_DIR / model).is_file():
            raise BuildError(f"RelExt build did not produce {RELEXT_BUILD_DIR / model}")


# ------------------------------------------------------------------------------- check


def step_check(args):
    info("Checking the installation")
    problems = []
    py = venv_python()
    if not py.is_file():
        problems.append(f"virtual environment missing: {VENV_DIR}")
    else:
        # the project's own check (BlackHawk folder, parameter file, executable, geff table)
        result = subprocess.run(
            [py, "-c", "from source import paths; paths.checkPaths()"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            problems.append(result.stderr.strip().splitlines()[-1])
        result = subprocess.run(
            [py, "-c", "import numpy, scipy, pandas, matplotlib"], cwd=ROOT,
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            problems.append("Python packages missing in .venv: " + result.stderr.strip().splitlines()[-1])
    for model in args.relext_models:
        exe = RELEXT_BUILD_DIR / model
        if not (exe.is_file() and os.access(exe, os.X_OK)):
            problems.append(f"RelExt executable missing: {exe}")
    if not any((RELEXT_INPUT_DIR / "examples").glob("*.dat")):
        problems.append(f"RelExt input files missing in {RELEXT_INPUT_DIR / 'examples'}")
    if problems:
        raise BuildError("installation incomplete:\n    " + "\n    ".join(problems))
    info("Everything is in place. Run the code with:  .venv/bin/python main.py")


# -------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "steps", nargs="*", metavar="step",
        help=f"steps to run, any of {', '.join(STEPS)} (default: all)",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, default=os.cpu_count() or 1,
        help="parallel compile jobs for RelExt (default: number of CPUs)",
    )
    parser.add_argument(
        "--reset-params", action="store_true",
        help=f"overwrite an existing {BLACKHAWK_PARAMFILE.name} with the default settings",
    )
    parser.add_argument(
        "--blackhawk-archive", metavar="FILE",
        help="use an already downloaded BlackHawk archive instead of downloading it",
    )
    parser.add_argument(
        "--relext-models", nargs="+", default=list(RELEXT_DEFAULT_MODELS), metavar="MODEL",
        help="RelExt models to compile (default: %(default)s)",
    )
    args = parser.parse_args()
    unknown = [s for s in args.steps if s not in STEPS]
    if unknown:
        parser.error(f"unknown step(s) {', '.join(unknown)}; choose from {', '.join(STEPS)}")
    steps = [s for s in STEPS if s in args.steps] if args.steps else list(STEPS)

    for step in steps:
        try:
            globals()[f"step_{step}"](args)
        except BuildError as e:
            print(f"\nERROR in step '{step}': {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
