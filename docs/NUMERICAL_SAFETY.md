# Numerical convergence and safety

## Solver stages

Backward pumping creates a boundary-value problem. The solver uses two bounded
stages:

1. a finite-difference Newton shooting stage with pump-bound line search;
2. bounded, scaled, deterministic multi-start least squares with optional
   continuation, used only if the primary stage does not converge.

The fallback does not run for a sample that converges in the primary stage.
This keeps the primary operation order and numerical result unchanged while
providing a recovery route for singular, stagnant, or difficult starts.

## Hard termination controls

- A non-finite RKF stage retries with a shorter propagation step and fails
  explicitly if non-finite power persists at the minimum step.
- Every RKF integration bounds accepted and rejected steps.
- Shooting bounds Newton iterations, restarts, line-search attempts, endpoint
  integrations, fallback starts, and continuation stages.
- CPU samples have independent wall-clock deadlines.
- Failed tensor blocks are bisected to isolate difficult rows; unresolved rows
  can use the bounded NumPy fallback.
- Failed results retain status, termination reason, best boundary candidate,
  and residual while spectra remain NaN (`null` in strict JSON).
- ASE uses a direct boundary solution and DRS uses finite scans; neither has an
  open-ended convergence loop.

## Default budgets

| Budget | Default |
|---|---:|
| CPU wall-clock time per sample | 5 s |
| Total endpoint integrations | 1,024 |
| Fraction reserved for primary Newton | 75% |
| Accepted RKF steps | 10,000 |
| Rejected RKF steps | 4,096 |
| Newton iterations per restart | 50 |
| Newton restarts | 24 |
| Line-search attempts per update | 64 |
| Robust fallback starts | 4 |
| Continuation stages | 4 |

All limits are configurable through TOML/JSON/YAML, CLI overrides, or the GUI.
`runtime.max_sample_seconds=0` disables the CPU wall-clock guard and is not
recommended for production dataset generation.

## Self-contained checks

The repository does not require an external output table. Its checks derive
expected behavior from the solver's equations and public contracts:

- the shooting residual must be below the configured tolerance on success;
- on/off gain must equal `10 log10(P_on / P_off)`;
- repeated deterministic paths and serial batch execution must agree;
- float64 NumPy and PyTorch backends must agree within explicit tolerances;
- zero-power pumps must be removed without introducing a singular solve;
- expired deadlines and exhausted work budgets must return explicit failures;
- failed spectra must serialize as strict JSON `null` values;
- analytic ASE and double-Rayleigh zero-gain limits must hold;
- optional noise work must not change deterministic gain or shooting outputs.

Run the installed-package check with

~~~bash
python -m raman_solver self-check
~~~

Run the development checks and deterministic stress generator with

~~~bash
python -m unittest discover -s tests -v
python tests/robustness_benchmark.py --samples 64 --workers 4
~~~

Actual CUDA behavior still depends on the target GPU, driver, and PyTorch
build. CPU tensor checks cannot establish target-hardware throughput.
