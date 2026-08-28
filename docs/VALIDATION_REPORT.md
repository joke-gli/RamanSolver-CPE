# Validation report

Validation snapshot: 2026-08-23, Asia/Shanghai

## Scope

The validated deterministic chain is:

~~~text
attenuation/Raman interpolation -> coupled power equations ->
backward-pump shooting -> on/off gain
~~~

ASE, DRS, and NF are optional perturbative post-processors. Enabling them does
not change the locked gain/shooting path. The repository contains no MATLAB or
VPI runtime dependency and makes no claim about unaudited experimental branches.

## Recorded environment

- MATLAB R2023a Update 1, version 9.14.0.2239454
- Intel Core i5-10600K, 6 cores / 12 threads
- Python implementation in double precision
- CPU-only PyTorch build in the recorded development environment
- No real NVIDIA CUDA throughput measurement in this snapshot

Environment and timing results are historical evidence, not portable
performance guarantees.

## Locked reference case

The reference contains seven backward pumps and 87 signal wavelengths. The
complete input, boundary estimate, gain spectrum, configuration, and reference
metadata are stored in tests/data/matlab_reference_case.json.

Recorded MATLAB values:

- shooting residual: 4.9325828550171519e-05 W;
- core runtime: 22.4675669 s.

## Numerical agreement

| Backend | Precision | Maximum gain error | Maximum boundary error | Converged |
|---|---|---:|---:|---|
| NumPy | float64 | 2.948752353404416e-13 dB | 7.28583859910259e-17 W | yes |
| PyTorch CPU | float64 | 4.476419235288631e-13 dB | 6.591949208711867e-17 W | yes |

NumPy gain RMSE was 1.7830281099488792e-13 dB. This is agreement at the
floating-point rounding scale for the locked reference path. It does not imply
bitwise identity across different hardware or parallel operation orders.

A historical 12,000-row spreadsheet was not promoted to a strict reference:
three recomputed rows differed by as much as 5.059093e-4 dB and may have used a
different stop path or generation configuration. Automated regression therefore
uses only the explicitly locked reference record.

## Recorded performance

For three NumPy runs of the same reference case:

- median: 0.1506871 s;
- minimum: 0.1468796 s;
- ratio to the recorded MATLAB runtime: 149.10 times.

A PyTorch CPU single-sample run took 0.7164 s; that path exists to validate the
batched tensor implementation and is not recommended for interactive
single-sample use. In a 64-identical-sample CPU check, one process took about
10.51 s and four processes took 8.49 to 8.85 s on the recorded machine.
Multiprocessing scaling depends on process startup, CPU allocation, and workload.

The optional ASE+DRS+NF post-processing median was 0.0101 to 0.0149 s over two
20-run measurements. A legacy MATLAB ASE-only measurement was 5.9616463 s.
Those paths do not compute identical physics, so this runtime ratio is useful
only as implementation evidence, not as an accuracy comparison.

## Automated acceptance

The standardized version-0.3 acceptance suite contains 19 tests covering:

- MATLAB/NumPy and MATLAB/PyTorch-CPU gain regression;
- serial and batched output behavior;
- explicit float32 selection;
- robust fallback and zero-work expired-deadline termination;
- zero-power pumps and non-finite failure isolation;
- strict JSON serialization of failed rows;
- ASE direct boundary solutions and reference-bandwidth invariants;
- DRS second-order analytic limits;
- selectable gain/ASE/DRS/NF dependencies;
- NumPy/PyTorch-CPU noise-spectrum agreement;
- self-contained packaged configurations and reference data.
- locked physical-profile checksums and persistent VPI attribution.

Run:

~~~bash
python -m ruff check .
python -m compileall -q raman_solver tests
python -m unittest discover -s tests -v
python -m build
python -m twine check dist/*
~~~

The Streamlit interface, FastAPI solve endpoints, and example script were also
exercised in the recorded validation. A real CUDA device remains an explicit
hardware-validation gap: CPU tensor tests and static paths cannot establish
NVIDIA throughput, memory limits, or driver compatibility.

## Acceptance boundary

Before publishing a generated dataset, record the Git commit, Python and
PyTorch versions, backend, dtype, hardware, complete configuration, input and
profile checksums, sample count, failure/timeout rows, and numerical tolerance.
Do not treat a successful package build as physical validation, and do not
silently replace failed rows with plausible values.
