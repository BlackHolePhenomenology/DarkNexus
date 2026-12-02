"""
Project paths: the single place where directories and files are defined.
Import from here (`from paths import ...`) and never build paths with os.getcwd()/os.chdir
or relative strings elsewhere, so that every module sees the same locations no matter
where the script is started from.
"""

import os
from pathlib import Path


def _findRoot():
    """Project root = nearest parent directory (starting at this file's folder) that
    contains the RelExt folder. RelExt is part of the repository, so the root is found
    even before build.py has downloaded BlackHawk. Works wherever paths.py is placed in
    the project.
    """
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        if (d / "RelExt").is_dir():
            return d
    # Do not raise on import; checkPaths() reports what is missing. paths.py lives in
    # source/, so its parent is the most likely project root.
    return here.parent


ROOTDIR = _findRoot()
BLACKHAWKDIR = ROOTDIR / "blackhawk_v3.0"
BLACKHAWKFILE = (
    BLACKHAWKDIR / "DarkNexusInput.txt"
)  # parameter file edited before every run
BLACKHAWK_RESULTS = (
    BLACKHAWKDIR / "results"
)  # BlackHawk writes <destination_folder> here
DATA_DIR = ROOTDIR / "data"  # exported spectra (utils.py)
PLOT_DIR = ROOTDIR / "plots"  # figures (utils.py)
RELEXTDIR = ROOTDIR / "RelExt"
RELEXT_INPUTDIR = RELEXTDIR / "dataInput"
RELEXT_OUTPUTDIR = RELEXTDIR / "dataOutput"
RELEXT_BUILDDIR = RELEXTDIR / "build"
GEFF_FILE = ROOTDIR / "RelExt/numdata/T_heff_geff.dat"  # file name of the d.o.f. table


def checkPaths(executables=("BlackHawk_inst.x",), need_geff=True):
    """Call once at program start: raises FileNotFoundError listing everything that is missing,
    instead of failing later with a confusing error in the middle of a run."""
    missing = []
    if not BLACKHAWKDIR.is_dir():
        missing.append(f"BlackHawk directory: {BLACKHAWKDIR} (run: python3 build.py)")
    else:
        if not BLACKHAWKFILE.is_file():
            missing.append(f"parameter file: {BLACKHAWKFILE}")
        for exe in executables:
            p = BLACKHAWKDIR / exe
            if not p.is_file():
                missing.append(f"executable: {p} (compile BlackHawk first)")
            elif not os.access(p, os.X_OK):
                missing.append(
                    f"executable: {p} exists but is not executable (chmod +x)"
                )
    if need_geff and not GEFF_FILE.is_file():
        missing.append(f"d.o.f. table: {GEFF_FILE}")
    if missing:
        raise FileNotFoundError(
            f"Project root detected as {ROOTDIR}. Missing:\n  " + "\n  ".join(missing)
        )
