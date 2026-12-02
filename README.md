# DarkNexus
DarkNexus interfaces between the codes RelExt, ScannerS, and BlackHawk to determine hybrid black hole-particle dark matter phenomenology.

## Installation

Requirements: Python ≥ 3.9 (with `venv`), a C compiler and `make` (BlackHawk), CMake ≥ 3.22 and a C++17 compiler (RelExt).

```sh
python3 build.py              # set up everything
.venv/bin/python main.py      # run
```

`build.py` creates the virtual environment `.venv` from `requirements.txt`, downloads and compiles
[BlackHawk v3.0](https://blackhawk.hepforge.org/), writes its parameter file `blackhawk_v3.0/DarkNexusInput.txt`,
copies the example inputs from `RelExt/examples/` to `RelExt/dataInput/examples/`, compiles the RelExt
model `cxsm`, and checks the installation. Each step can be run on its own and
re-run safely, see `python3 build.py --help` (e.g. `--reset-params`, `--relext-models`, `--blackhawk-archive` for offline installs).

`RelExt/dataInput/` and `RelExt/dataOutput/` are not tracked by git: the code edits the input files while it runs.
To change the default inputs for new installations, edit `RelExt/examples/`.

## Third-party codes and citation

DarkNexus relies on the following codes. If you use DarkNexus in your work, please cite them as listed below.

### RelExt (included, modified)

The folder [`RelExt/`](RelExt/) contains a **modified version** of
[RelExt](https://github.com/jplotnikov99/RelExt) v1.1, the relic density calculator for extended models by
R. Capucha, K. Elyaouti, M. Mühlleitner, J. Plotnikov and R. Santos.

- Original source: <https://github.com/jplotnikov99/RelExt>
- License: GNU General Public License v3, see [`RelExt/License.md`](RelExt/License.md).
  The modified version in this repository is distributed under the same license.
- Modifications (2026-12-02, for DarkNexus): freeze-in calculation added next to freeze-out (`FOFI`
  instead of `FO1DM`, `calcFreezeIn` option of `Main`); the `cxsm` executable takes the target relic
  density as an additional command-line argument; changes to the root finding and the Boltzmann
  equation solver. The files concerned are in `RelExt/include/` and `RelExt/sources/`
  (`beq_solver`, `maincl`, `relic_ops`, `root_finding`, `tac`) and `RelExt/md_cxsm/main.cpp`.
- Please cite: R. Capucha, K. Elyaouti, M. M. Mühlleitner, J. Plotnikov, R. Santos,
  *RelExt: A New Dark Matter Tool for the Exploration of Dark Matter Models*,
  Comput. Phys. Commun. 320 (2026) 109968, [doi:10.1016/j.cpc.2025.109968](https://doi.org/10.1016/j.cpc.2025.109968),
  [arXiv:2503.13087](https://arxiv.org/abs/2503.13087).

### BlackHawk (not included, downloaded by `build.py`)

[BlackHawk](https://blackhawk.hepforge.org/) v3.0 by A. Arbey, J. Auffinger, M. Calzà, L. Malacher,
D. Pedrotti and Y.F. Perez-Gonzalez is licensed under the GNU General Public License v3. It is not
part of this repository; `build.py` downloads the unmodified official release from HEPForge.

Please cite:
- A. Arbey and J. Auffinger, Eur. Phys. J. C79 (2019) 693, [arXiv:1905.04268](https://arxiv.org/abs/1905.04268)
- A. Arbey and J. Auffinger, Eur. Phys. J. C81 (2021) 910, [arXiv:2108.02737](https://arxiv.org/abs/2108.02737)
- M. Calzà, [arXiv:2606.06339](https://arxiv.org/abs/2606.06339)
- A. Arbey, M. Calzà, L. Malacher, D. Pedrotti, Y.F. Perez-Gonzalez, [arXiv:2606.06355](https://arxiv.org/abs/2606.06355)

