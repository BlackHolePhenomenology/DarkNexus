import subprocess
import os
from pathlib import Path

from .paths import RELEXT_BUILDDIR, RELEXT_INPUTDIR, RELEXT_OUTPUTDIR


def _formatValue(value):
    """Text written into the file: strings as given, numbers with up to 10 significant digits."""
    if isinstance(value, str):
        return value
    return f"{float(value):.10g}"  # 150 -> '150', 2.5e15 -> '2.5e+15'


def _parseLine(line):
    """
    Split 'name | lower, upper, value' into its parts.
    Returns (name, lower, upper, value_text, head) or None for lines that are not parameters.
    head is everything up to and including the last comma, so it can be kept unchanged.
    """
    if "|" not in line:
        return None
    name, rest = line.split("|", 1)
    fields = rest.split(",")
    if len(fields) != 3:
        raise ValueError(f"Expected 'name | lower, upper, value', got: {line.rstrip()}")
    head = line[: line.rindex(",") + 1]
    return name.strip(), float(fields[0]), float(fields[1]), fields[2].strip(), head


def getRelExtParameter(path, name):
    """Initial value (last column) of parameter `name` as a float."""
    for line in (RELEXT_INPUTDIR / Path(path)).read_text().splitlines():
        parsed = _parseLine(line)
        if parsed is not None and parsed[0] == name:
            return float(parsed[3])
    raise KeyError(f"Parameter '{name}' not found in {path}")


def setRelExtParameter(path, name, value, check_bounds=True):
    """
    Set the initial value (last column) of parameter `name`. The name, the boundaries and
    the spacing before the last comma stay exactly as they are.
    check_bounds: raise if the new value lies outside [lower, upper].
    """
    path = RELEXT_INPUTDIR / Path(path)
    lines = path.read_text().splitlines(keepends=True)
    formatted = _formatValue(value)

    found = False
    for i, line in enumerate(lines):
        parsed = _parseLine(line)
        if parsed is None or parsed[0] != name:
            continue
        if found:
            raise ValueError(f"Parameter '{name}' appears more than once in {path}")
        found = True

        _, lower, upper, _, head = parsed
        if check_bounds and not (lower <= float(formatted) <= upper):
            raise ValueError(
                f"{name} = {formatted} is outside its range [{lower:g}, {upper:g}]"
            )
        newline = line[len(line.rstrip("\r\n")) :]  # keep the original line ending
        lines[i] = head + formatted + newline

    if not found:
        raise KeyError(f"Parameter '{name}' not found in {path}")

    # atomic write: a crash cannot leave a half-written file
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(lines))
    os.replace(tmp, path)


def getRelExtParameters(path, with_bounds=False):
    """
    All parameters of a RelExt input file as a dict, in file order.

    with_bounds=False: {name: value}
    with_bounds=True:  {name: (lower, upper, value)}
    """
    params = {}
    for line in (RELEXT_INPUTDIR / Path(path)).read_text().splitlines():
        parsed = _parseLine(line)
        if parsed is None:
            continue
        name, lower, upper, value_text, _ = parsed
        if name in params:
            raise ValueError(f"Parameter '{name}' appears more than once in {path}")
        value = float(value_text)
        params[name] = (lower, upper, value) if with_bounds else value
    return params


def getRelExtOutput(path, row=-1):
    """
    Read a RelExt output file: a header line with the column names, then one or more rows
    of numbers (separated by tabs or spaces).

    row: which data row to return (default -1: the last one), or None for all rows.
    Returns {name: value} for one row, or a list of such dicts for row=None.
    """
    lines = [
        ln.split()
        for ln in (RELEXT_OUTPUTDIR / Path(path)).read_text().splitlines()
        if ln.strip()
    ]
    if len(lines) < 2:
        raise ValueError(f"{path}: expected a header line and at least one data row.")

    header, data = lines[0], lines[1:]
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names in header {header}")

    rows = []
    for i, fields in enumerate(data, start=2):
        if len(fields) != len(header):
            raise ValueError(
                f"{path}, line {i}: {len(fields)} values for {len(header)} columns."
            )
        rows.append({name: float(value) for name, value in zip(header, fields)})

    return rows if row is None else rows[row]


def runRelExt(model, input, output, omegaGoal):
    os.chdir("RelExt/build")
    RelExtRun = subprocess.run(
        [f"./{model}", input, output, omegaGoal],
        capture_output=True,
        text=True,
        check=True,
        cwd=RELEXT_BUILDDIR,
    )
    RelextOutput = RelExtRun.stdout.splitlines()
    RelicDensityFI = float(RelextOutput[1])
    return RelicDensityFI
