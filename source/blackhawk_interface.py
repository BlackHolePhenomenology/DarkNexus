import os
import re
import subprocess
import time
import numpy as np
import pandas as pd
from pathlib import Path

from .paths import BLACKHAWKDIR, BLACKHAWKFILE, BLACKHAWK_RESULTS
import source.utils as utils


def _format_value(value):
    """Text written into the parameter file."""
    if isinstance(value, str):
        return value
    # Integer parameters (BH_number, ...) must stay integers: "1.0e+00" could be
    # misread by the C parser.
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    # Scientific notation with 11 significant digits (enough for masses in g).
    return f"{float(value):.10e}"


def _param_regex(name):
    # [ \t] instead of \s: \s also matches newlines, so a line with an empty value
    # could swallow the next line. escape(name) guards against special characters.
    # Requiring '=' right after the name avoids matching e.g. Mmin_fM, and the
    # leading ^[ \t]* skips commented-out lines.
    return rf"^([ \t]*{re.escape(name)}[ \t]*=[ \t]*)([^\s#]+)"


def getBlackHawkParameter(name):
    """Current value (as text) of a parameter in the BlackHawk parameter file."""
    text = BLACKHAWKFILE.read_text()
    m = re.search(_param_regex(name), text, flags=re.MULTILINE)
    if m is None:
        raise ValueError(f"Parameter '{name}' not found in {BLACKHAWKFILE}")
    return m.group(2)


def setBlackHawkParameter(name, value):
    """Replace the value of `name`; alignment and trailing comments are kept."""
    formatted = _format_value(value)
    text = BLACKHAWKFILE.read_text()
    new_text, n = re.subn(
        _param_regex(name),
        lambda m: m.group(1) + formatted,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        raise ValueError(f"Parameter '{name}' not found in {BLACKHAWKFILE}")

    # Atomic write: a crash mid-write cannot leave a half-written parameter file.
    tmp = BLACKHAWKFILE.with_suffix(".tmp")
    tmp.write_text(new_text)
    os.replace(tmp, BLACKHAWKFILE)


def prepareBlackHawkParameterFile(MDM):
    setBlackHawkParameter("m_DM", MDM)
    setBlackHawkParameter("metric", 5)


def runBlackHawk(
    executable="BlackHawk_inst.x",
    expected_files=("instantaneous_primary_spectra.txt",),
    timeout=3600,
):
    """
    Run BlackHawk on the parameter file and make sure it really produced fresh output.

    BlackHawk reports problems as text ("ERROR ...") and may still exit with code 0, so
    the old version could silently go on and read stale files from a previous run.
    """
    folder = BLACKHAWK_RESULTS / getBlackHawkParameter("destination_folder")
    t_start = time.time()

    result = subprocess.run(
        [f"./{executable}", BLACKHAWKFILE.name],
        # With full_output = 1, BlackHawk asks two questions on stdin (checked in
        # BlackHawk_inst.c and src/general.c of v3.0):
        #   1. "Do you want to continue?" after the memory estimate (always asked)
        #   2. "Do you want to overwrite data?" (only if destination_folder exists)
        # Any answer other than y/n makes BlackHawk exit without output, which the
        # fresh-file check below turns into an error.
        input="y\ny\n",
        capture_output=True,
        text=True,
        cwd=BLACKHAWKDIR,  # replaces os.chdir
        timeout=timeout,
    )
    output = result.stdout + result.stderr

    for name in expected_files:
        p = folder / name
        # 1 s tolerance for coarse filesystem timestamps
        if not p.exists() or p.stat().st_mtime < t_start - 1.0:
            raise RuntimeError(
                f"BlackHawk did not write a fresh {p}:\n{output[-2000:]}"
            )
    return result


def getInstantaneousPrimarySpectra(folder=None):
    """
    Primary spectra of the instantaneous run: column 0 = energy [GeV], then one
    column per primary species.
    Units: GeV^-1 s^-1 cm^-3, i.e. the PER-BH rate only if the BH density is 1 cm^-3
    (Dirac distribution). Check the density in BH_spectrum.txt and divide by it
    otherwise.
    """
    if folder is None:
        folder = getBlackHawkParameter("destination_folder")
    path = BLACKHAWK_RESULTS / folder / "instantaneous_primary_spectra.txt"

    spectra = pd.read_csv(path, sep=r"\s+", skiprows=1)

    values = spectra.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path}: NaN/inf entries.")
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"{path}: energies are not strictly increasing.")
    return spectra


def getTotalSpectrumData(folder="M1e10_tot", filename="DM_primary_spectrum.txt"):
    """
    Time-dependent DM primary spectrum from a BlackHawk_tot run.
    Returns energy_steps [GeV], time_steps [s], number_matrix[time, energy].
    Same per-BH caveat as above (check the BH density in BH_spectrum.txt).
    """
    path = BLACKHAWK_RESULTS / folder / filename
    raw = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, low_memory=False)
    MDM = getBlackHawkParameter("m_DM")

    # row 0 holds the energies, column 0 the times (the corner cell is text, hence dtype=float
    # is applied only to the pieces below; a stray string elsewhere raises ValueError)
    energy_steps = raw.iloc[0, 1:].to_numpy(dtype=float)
    body = raw.iloc[1:]
    time_steps = body.iloc[:, 0].to_numpy(dtype=float)
    number_matrix = body.iloc[:, 1:].to_numpy(dtype=float)

    if not (np.all(np.isfinite(number_matrix)) and np.all(np.isfinite(energy_steps))):
        raise ValueError(f"{path}: NaN/inf entries (ragged rows?).")
    if np.any(np.diff(energy_steps) <= 0) or np.any(np.diff(time_steps) <= 0):
        raise ValueError(f"{path}: energies/times must be strictly increasing.")

    energy_steps, time_steps, number_matrix = utils.trimSpectrumData(
        energy_steps, time_steps, number_matrix, MDM
    )
    assert number_matrix.shape == (len(time_steps), len(energy_steps)), (
        number_matrix.shape,
        len(time_steps),
        len(energy_steps),
    )
    return energy_steps, time_steps, number_matrix
