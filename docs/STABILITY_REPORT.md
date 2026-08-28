# Shooting and noise stability report

Validation snapshot: 2026-08-23, Asia/Shanghai

## Design goals

1. Preserve the exact numerical path for samples that already converge.
2. Recover more difficult but solvable samples after the locked path fails.
3. Bound all work for unsolvable or numerically pathological samples.

## Implemented safeguards

- The finite-difference Newton, boundary scaling, and line-search path remains
  the first path executed.
- A non-finite RKF stage first retries with a shorter step and fails explicitly
  if the minimum step remains non-finite.
- A bounded, variable-scaled trust-region least-squares fallback is enabled only
  after the locked path fails.
- The fallback uses deterministic multi-start points and optional staged
  continuation to the full boundary target.
- CPU samples have independent wall-clock deadlines.
- CPU and CUDA paths bound endpoint integrations, accepted/rejected RKF steps,
  Newton iterations, line-search work, and restart counts.
- Failed CUDA blocks are bisected to isolate bad rows; unresolved rows can use
  the bounded NumPy fallback.
- Failed results retain status, reason, best boundary candidate, and residual,
  while their spectra remain NaN.
- ASE uses a direct 2-by-2 boundary transfer solution and DRS uses two finite
  spatial scans; neither contains an unbounded convergence loop.
- Noise-grid work is limited by max_spatial_steps and the same sample deadline.

## Default hard budgets

| Budget | Default |
|---|---:|
| CPU wall-clock time per sample | 5 s |
| Total endpoint integrations | 1,024 |
| Fraction reserved for locked Newton path | 75% |
| Accepted RKF steps | 10,000 |
| Rejected RKF steps | 4,096 |
| Newton iterations per restart | 50 |
| Newton restarts | 24 |
| Line-search steps per update | 64 |
| Robust fallback starts | 4 |
| Continuation stages | 4 |

All values are configurable through TOML/JSON/YAML, CLI overrides, or the GUI.
runtime.max_sample_seconds=0 disables the CPU wall-clock limit and is not
recommended for production dataset generation.

## Locked-path preservation

The seven-pump MATLAB reference still converges with shooting_method set to
legacy_newton and does not invoke fallback:

- endpoint integrations: 37;
- shooting residual: 4.932582853883701e-05 W;
- maximum gain difference from MATLAB: 2.948752353404416e-13 dB;
- maximum boundary difference from MATLAB: 7.28583859910259e-17 W.

This demonstrates that the added protections did not alter the locked
successful sample.

## Wide-range stress test

The deterministic comparison used 64 seven-pump samples with powers spanning
0.003 to 2.5 W, including zero-power boundary rows. Its algorithm comparison
disabled only the wall-clock guard and retained all deterministic work limits.

| Metric | Locked Newton only | Two-stage strategy |
|---|---:|---:|
| Converged samples | 50/64 | 62/64 |
| Convergence rate | 78.125% | 96.875% |
| Newly recovered samples | - | 12 |
| Previously successful samples degraded | - | 0 |
| Maximum gain change on mutual successes | - | 0.0 dB |
| Explicit failures | 14 | 2 |

The two remaining rows stopped at the 512-endpoint-integration comparison
budget and returned normally. With the production defaults of 5 s and 1,024
endpoint integrations, the same 64-row snapshot converged 64/64 with no timeout.
Wall-clock convergence counts varied between 57 and 61 under a separate
three-second check because of Windows process startup and machine load; timeout
tests establish termination, not a machine-independent convergence rate.

## Explicit failure cases

A nonphysical stress row with all seven pumps set to 50 W reached non-finite
power at the minimum RKF step and returned in 0.063 s:

- converged: false;
- gain: all NaN;
- reason: Non-finite power persisted at the minimum RKF step.

An artificial 0.001-second budget returns SampleTimeoutError and all-NaN output
without preventing later batch rows from running. A pre-expired deadline test
records zero endpoint integrations.

## Remaining validation boundary

The current evidence demonstrates deterministic termination and CPU/tensor-path
behavior. Real CUDA hardware has not been measured in the recorded environment.
CUDA block bisection, work limits, and CPU fallback must still be benchmarked on
the target GPU/driver/PyTorch combination before production claims are made.
