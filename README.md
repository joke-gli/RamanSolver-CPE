# RamanSolver-CPE

[![CI](https://github.com/joke-gli/RamanSolver-CPE/actions/workflows/ci.yml/badge.svg)](https://github.com/joke-gli/RamanSolver-CPE/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

RamanSolver-CPE is a standalone Python solver for steady-state Raman-amplifier
gain with optional amplified spontaneous emission (ASE), double Rayleigh
scattering (DRS), and noise-figure (NF) calculations.

The bundled fiber values and attenuation/Raman-gain tables are sourced from a
VPI parameter file. The runtime tables are included in this package, so VPI
software and a VPI project file are not required to install or run the solver.
The required units and conversion equations are defined in
[Physical parameters and units](docs/PHYSICAL_PARAMETERS.md).

## Capabilities

- Forward, backward, and mixed pumping with the NumPy solver.
- CPU multiprocessing for dataset generation.
- PyTorch batch execution on CPU or CUDA with explicit float64/float32 choice.
- Independently selectable gain, ASE, DRS, and NF outputs.
- Temperature-dependent Stokes/anti-Stokes ASE, bidirectional Rayleigh
  coupling, second-order DRS, and two NF reference planes.
- Bounded shooting, deterministic recovery, continuation, work budgets,
  per-sample timeout status, failed-row isolation, and tensor-block bisection.
- Python API, command line, Streamlit interface, and optional FastAPI service.
- TOML, JSON, and YAML configuration plus per-field command-line overrides.
- Pump tables in CSV, Excel, Parquet, or JSON format.
- Physical profiles in DAT, TXT, CSV, XLSX, XLS, or MAT format.
- Explicit profile-unit conversion and profile-range enforcement.
- Uniform, Latin-hypercube, and Sobol pump sampling in the interface.

## Installation

Python 3.11 or newer is required. Create an isolated environment and install
the core solver:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
```

Install the interface, extended pump-table formats, and REST API:

```bash
python -m pip install -e ".[gui,api]"
```

Install only Excel/Parquet/YAML support with `python -m pip install -e ".[io]"`.
CSV, JSON, DAT, TXT, and MAT support are included in the core installation.
The `.xls` format is accepted as input; write generated tables as CSV, XLSX,
Parquet, or JSON.

For PyTorch/CUDA execution, install the PyTorch build required by the target
driver and CUDA runtime, then install the project:

```bash
python -m pip install -e ".[torch]"
```

Run the packaged operational check after installation:

```bash
python -m raman_solver self-check
```

## Minimal Python API

```python
from raman_solver import RamanSolver


solver = RamanSolver.from_file("configs/default.toml")
result = solver.solve_backward(
    wavelength_nm=[
        1266.8883,
        1358.1908,
        1435.6361,
        1440.1204,
        1455.8704,
        1469.6014,
        1506.7535,
    ],
    power_w=[
        1.3809972,
        0.14294079,
        0.32639858,
        0.28060567,
        0.16425169,
        0.12048778,
        0.05447641,
    ],
    calculations=["gain", "ase", "drs", "nf"],
)

print(result.converged)
print(result.gain_db)
print(result.noise.noise_figure_db)
print(result.noise.double_rayleigh_forward_power_w)
```

A complete single/batch example is available in
[examples/quick_start.py](examples/quick_start.py). Windows multiprocessing
callers must retain an `if __name__ == "__main__"` guard.

## Dataset generation

Solve one configuration:

```bash
python -m raman_solver solve \
  --config configs/default.toml \
  --calculations gain,ase,drs,nf \
  --backward-wavelengths "1266.8883,1358.1908,1435.6361,1440.1204,1455.8704,1469.6014,1506.7535" \
  --backward-powers "1.3809972,0.14294079,0.32639858,0.28060567,0.16425169,0.12048778,0.05447641"
```

Generate a dataset with CPU processes:

```bash
python -m raman_solver batch \
  --input pumps.xlsx --output dataset.csv \
  --backend cpu --workers 16 --calculations gain,ase,drs,nf
```

Generate a tensor batch on CUDA:

```bash
python -m raman_solver batch \
  --input pumps.xlsx --output dataset.csv \
  --backend cuda --batch-size 512 --calculations gain,ase,drs,nf
```

Input columns are `lambda1..lambdaN` and `power1..powerN`. Output includes the
gain spectrum, pump launch estimate, shooting residual, iterations,
convergence state, termination reason, and elapsed time. Selected calculations
add ASE PSD/power, single- and double-Rayleigh power, NF, ASE OSNR, and
DRS-to-signal columns.

Any configuration value can be overridden without editing a file:

```bash
python -m raman_solver solve ... \
  --set fiber.length_m=100000 \
  --set integrator.tolerance=1e-10 \
  --set noise.spatial_step_m=500 \
  --set noise.nf_reference="span_input" \
  --set profiles.raman_gain_file="/path/to/custom_gain.mat"
```

## MAT profiles and physical units

MAT level-5/7.2 files are accepted in either of these forms:

- one numeric `N x 2` or `2 x N` table;
- two numeric vectors selected as the x and y variables.

Automatic selection is permitted only when exactly one numeric two-column
table exists. Otherwise, set the corresponding `*_mat_variable` or paired
`*_mat_x_variable` and `*_mat_y_variable` fields. HDF5-based MAT v7.3 data can
be exported as MAT v7.2 or converted to a two-column CSV before use.

Profile units are mandatory configuration values. The canonical solver file
units are wavelength in nm, attenuation in dB/km, Raman frequency shift in Hz,
and effective Raman gain in 1/(W m). Raw Raman gain in m/W is divided by
`fiber.aeff_m2`.

Convert a MAT or tabular profile into canonical numeric units:

```bash
python -m raman_solver convert-profile \
  --kind attenuation --input attenuation.mat --variable attenuation \
  --x-unit um --y-unit 1/m --output attenuation.csv

python -m raman_solver convert-profile \
  --kind raman --input raman.mat --x-variable shift --y-variable gain \
  --x-unit thz --y-unit m/w --effective-area-m2 1e-10 \
  --output raman.dat
```

The same converter is available as
`raman_solver.convert_profile_file(input_path, output_path, ...)` in Python.

Interpolation outside a physical profile is rejected by default. Enable
`profiles.allow_profile_extrapolation` only when extrapolation is physically
intentional. See [Physical parameters and units](docs/PHYSICAL_PARAMETERS.md)
for every supported unit and conversion.

## Interface and REST API

Launch the Streamlit interface:

```bash
python -m raman_solver gui --port 8501
```

On Windows, `run_gui.ps1` and `run_gui.bat` are equivalent launchers. The
interface exposes solver/runtime settings, profile files and units, MAT
variable selection, single and batch execution, sampling, plots, downloads,
and configuration export.

Launch the optional API:

```bash
python -m raman_solver serve --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.
The service provides `/health`, `/solve`, and `/batch`.

## Noise definitions

- Internal ASE spectral density is single-polarization W/Hz; polarization
  modes and reporting bandwidth are applied when forming reported power.
- The default bandwidth is converted wavelength-by-wavelength from 0.1 nm
  unless a fixed Hz bandwidth is supplied.
- ASE boundary conditions use a direct 2-by-2 transfer solution.
- DRS follows signal to backward SRB to forward DRB/DRS.
- Standard NF is calculated from ASE. Coherent DRS is reported separately
  because combining it with ASE requires a receiver/coherence model.
- `effective_noise_figure_db` uses Raman on/off gain;
  `span_noise_figure_db` uses complete-span net gain; `noise.nf_reference`
  selects `noise_figure_db`.

See [Noise model](docs/NOISE_MODEL.md) for equations, assumptions, checks, and
excluded physical effects.

## Bounded numerical work

Backward-pump shooting begins with finite-difference Newton iterations. A
bounded, scaled, multi-start least-squares stage and staged continuation handle
singularity, line-search failure, stagnation, or reserved-budget exhaustion.

The default CPU limit is 5 seconds and 1,024 endpoint integrations per sample.
Accepted/rejected RKF steps, Newton iterations, line-search steps, restarts,
noise-grid points, and tensor work are bounded. A failed sample retains its
status and reason while numerical spectra are NaN (`null` in strict JSON).
Setting `runtime.max_sample_seconds=0` disables the CPU wall-clock limit.

See [Numerical convergence and safety](docs/NUMERICAL_SAFETY.md) for the exact
budgets and failure contract.

## Development checks

```bash
python -m ruff check .
python -m compileall -q raman_solver tests
python -m unittest discover -s tests -v
python tests/robustness_benchmark.py --samples 64 --workers 4
python tests/noise_benchmark.py --repeat 20
python -m build
python -m twine check dist/*
```

CUDA uses a parallel operation order and can vary across hardware. Select
float64 when scientific precision is required and qualify the intended GPU,
driver, CUDA runtime, and PyTorch build before production use.

## Scientific reproducibility

Record the configuration, input table, profile checksums, package commit,
Python/PyTorch versions, precision, hardware, failure rows, and convergence
settings for each result. The package includes its runnable profile tables; it
does not distribute VPI software or proprietary VPI project files.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and
[CITATION.cff](CITATION.cff) for project participation, vulnerability reports,
and citation metadata.

Project source code and documentation are released under the
[MIT License](LICENSE). Third-party software, trademarks, parameter sources,
and data remain subject to their applicable terms; see [NOTICE](NOTICE).
