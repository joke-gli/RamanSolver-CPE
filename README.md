# RamanSolver-CPE

[![CI](https://github.com/joke-gli/RamanSolver-CPE/actions/workflows/ci.yml/badge.svg)](https://github.com/joke-gli/RamanSolver-CPE/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

RamanSolver-CPE is a high-performance Python solver for steady-state Raman
amplifier gain with optional amplified spontaneous emission (ASE), double
Rayleigh scattering (DRS), and noise-figure (NF) calculations.

> **Parameter provenance:** the bundled default fiber values and the
> attenuation/Raman-gain profiles were transcribed from the VPI parameter file
> used by the original research project. They are not independent measurements
> or a universal standard fiber model. The original VPI file is not included,
> and its exact filename/version was not preserved. See
> [Parameter provenance](docs/PARAMETER_PROVENANCE.md) and [NOTICE](NOTICE).

The deterministic float64 path preserves the locked attenuation/Raman
interpolation, coupling equations, finite-difference Newton updates, and
multiplicative RKF stages used by the reference calculation. The legacy MATLAB
solver is not included and is not a runtime dependency.

## Capabilities

- Forward, backward, and mixed pumping with a low-overhead NumPy solver.
- CPU multiprocessing for large dataset generation.
- PyTorch batch execution on CPU or CUDA, with explicit float64/float32 choice.
- Independently selectable gain, ASE, DRS, and NF outputs.
- Temperature-dependent Stokes/anti-Stokes ASE, bidirectional Rayleigh coupling,
  second-order DRS, and two NF reference planes.
- CSV, Excel, Parquet, and JSON input/output.
- Uniform, Latin-hypercube, and Sobol pump sampling.
- TOML, JSON, and YAML configuration plus per-field CLI overrides.
- Custom .dat, .txt, .csv, .xlsx, and .mat physical-profile import.
- Python API, CLI, Streamlit GUI, and optional FastAPI service.
- Bounded shooting with deterministic fallback, continuation, hard work budgets,
  timeout status, failed-sample isolation, and CUDA bad-block bisection.
- A locked MATLAB reference case and automated numerical regression tests.

## Installation

Create an isolated environment and install only the core solver:

~~~bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
~~~

Install the user interface, extended file formats, and REST API:

~~~bash
python -m pip install -e ".[gui,api]"
~~~

For PyTorch/CUDA execution, first install the PyTorch build appropriate for the
target driver and CUDA runtime, then install this project. The convenience
requirements.txt intentionally does not replace a hardware-specific PyTorch
installation.

## Minimal Python API

~~~python
from raman_solver import RamanSolver


solver = RamanSolver.from_file("configs/default.toml")
wavelengths_nm = [
    1266.8883,
    1358.1908,
    1435.6361,
    1440.1204,
    1455.8704,
    1469.6014,
    1506.7535,
]
powers_w = [
    1.3809972,
    0.14294079,
    0.32639858,
    0.28060567,
    0.16425169,
    0.12048778,
    0.05447641,
]

result = solver.solve_backward(
    wavelength_nm=wavelengths_nm,
    power_w=powers_w,
    calculations=["gain", "ase", "drs", "nf"],
)

print(result.converged)
print(result.gain_db)
print(result.noise.noise_figure_db)
print(result.noise.double_rayleigh_forward_power_w)
~~~

Windows multiprocessing callers must retain an if-name-main guard. A complete
single/batch example is available in
[examples/quick_start.py](examples/quick_start.py).

## Dataset generation

Single configuration:

~~~bash
python -m raman_solver solve \
  --config configs/default.toml \
  --calculations gain,ase,drs,nf \
  --backward-wavelengths "1266.8883,1358.1908,1435.6361,1440.1204,1455.8704,1469.6014,1506.7535" \
  --backward-powers "1.3809972,0.14294079,0.32639858,0.28060567,0.16425169,0.12048778,0.05447641"
~~~

CPU multiprocessing:

~~~bash
python -m raman_solver batch \
  --input pumps.xlsx --output dataset.csv \
  --backend cpu --workers 16 --calculations gain,ase,drs,nf
~~~

CUDA batch execution:

~~~bash
python -m raman_solver batch \
  --input pumps.xlsx --output dataset.csv \
  --backend cuda --batch-size 512 --calculations gain,ase,drs,nf
~~~

Input tables use lambda1..lambdaN and power1..powerN. Output always includes the
gain spectrum, shooting boundary estimate, residual, iterations, convergence
state, termination reason, and elapsed time. Selected calculations add ASE PSD
and power, single/double Rayleigh power, NF, ASE OSNR, and DRS-to-signal columns.

Any setting can be overridden without editing a configuration file:

~~~bash
python -m raman_solver solve ... \
  --set fiber.length_m=100000 \
  --set integrator.tolerance=1e-10 \
  --set noise.spatial_step_m=500 \
  --set noise.nf_reference="span_input" \
  --set profiles.raman_gain_file="/path/to/custom_gain.dat"
~~~

## Interactive interface and REST API

Launch the Streamlit interface:

~~~bash
python -m raman_solver gui --port 8501
~~~

On Windows, run_gui.ps1 and run_gui.bat provide equivalent launchers. The
interface exposes all solver/runtime settings, selectable physical-profile
files, single and batch execution, dataset sampling, regression validation,
plots, downloads, and configuration export.

Launch the optional API:

~~~bash
python -m raman_solver serve --host 127.0.0.1 --port 8000
~~~

Interactive API documentation is then available at http://127.0.0.1:8000/docs.
The service provides /health, /solve, and /batch; request bodies can set
calculations to gain, ase, drs, and nf independently.

## Noise definitions

- Internal ASE spectral density is single-polarization W/Hz; polarization modes
  and the reporting bandwidth are applied only to reported power.
- The default reporting bandwidth is converted wavelength-by-wavelength from
  0.1 nm unless a fixed bandwidth in Hz is supplied.
- ASE boundary conditions use a direct 2-by-2 transfer solution, not an
  unbounded fixed-point loop.
- DRS follows signal to backward SRB to forward DRB/DRS; first-order Rayleigh
  power is not reported as forward DRS.
- Standard NF is calculated from ASE. Coherent DRS is reported separately as
  DRS/signal because combining it with ASE requires a receiver/coherence model.
- effective_noise_figure_db uses Raman on/off gain; span_noise_figure_db uses
  the complete-span net-gain reference. noise.nf_reference selects the generic
  noise_figure_db field.

See [Noise-model audit](docs/NOISE_MODEL_AUDIT.md) for equations, assumptions,
reference planes, convergence evidence, and excluded physical effects.

## Convergence and safety

The solver first runs the locked legacy Newton path. A successful sample keeps
the same operation order and numerical result. Only after singularity,
line-search failure, stagnation, or reserved-budget exhaustion does it use
bounded, scaled, multi-start least squares and staged continuation.

The default CPU sample has a 5-second wall-clock limit and 1,024 total endpoint
integrations. Accepted/rejected RKF steps, Newton iterations, line-search steps,
restarts, noise-grid points, and CUDA work are also bounded. A failed sample
returns a status and reason with NaN numerical arrays (null in strict JSON), so
it cannot silently contaminate a training dataset. Setting
runtime.max_sample_seconds=0 disables the CPU wall-clock guard and is not
recommended for production generation.

See [Stability report](docs/STABILITY_REPORT.md) for stress-test evidence and
the exact safety budgets.

## Locked numerical evidence

For the bundled seven-pump, 87-signal-point reference case, the recorded MATLAB
R2023a comparison is:

| Metric | NumPy float64 result |
|---|---:|
| Maximum backward-boundary difference | 7.29e-17 W |
| Maximum gain difference | 2.95e-13 dB |
| Gain RMSE | 1.78e-13 dB |
| Recorded MATLAB core time | 22.47 s |
| Recorded NumPy median core time | 0.151 s |

These timings are a historical machine-specific snapshot, not a portable
performance guarantee. CUDA follows a different parallel operation order, so
the acceptance target is double-precision tolerance agreement rather than
cross-hardware bitwise identity. Real NVIDIA CUDA throughput has not been
measured in the recorded development environment.

Run the local acceptance suite:

~~~bash
python -m ruff check .
python -m compileall -q raman_solver tests
python -m unittest discover -s tests -v
python tests/stability_benchmark.py --samples 64 --workers 4
python tests/noise_benchmark.py --repeat 20
~~~

Full evidence and limitations are in the
[Validation report](docs/VALIDATION_REPORT.md).

## Reproducibility boundary

The repository contains the Python solver, bundled profiles, configuration,
tests, and a locked reference-output record. It does not contain MATLAB, VPI,
their proprietary source/project files, or an independently measured fiber
dataset. For research claims, preserve the exact configuration, input table,
profile checksums, package commit, Python/PyTorch versions, precision, hardware,
failure rows, and convergence settings.

## Contributing, security, citation, and license

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing numerical behavior or
adding parameter files. Report vulnerabilities according to
[SECURITY.md](SECURITY.md). Citation metadata is provided in
[CITATION.cff](CITATION.cff).

The original code and documentation are released under the [MIT License](LICENSE).
Third-party software, project files, trademarks, and parameter-file rights are
subject to their own terms; see [NOTICE](NOTICE).
