# ASE, DRS, and noise-figure model audit

Audit snapshot: 2026-08-23, Asia/Shanghai

## Audit boundary

The audit traced the legacy ASE, Rayleigh-scattering, and NF call chain before
the legacy source was excluded from this public repository. The published
implementation was then rebuilt around one explicit unit convention, bounded
boundary conditions, and selectable output components.

The physical topology follows the perturbative backward-pumped Raman-amplifier
model described by J. Hu et al., JOSA B 22, 2083-2090 (2005): deterministic
pump/signal powers are solved first; small ASE and Rayleigh terms are propagated
afterward. NF reference-plane terminology follows ITU-T G.665. The default
0.1-nm OSNR reference bandwidth follows common optical-system reporting practice
and is converted to Hz at each signal wavelength.

## Main findings

The legacy model had a physically useful skeleton:

1. noise was treated as a small perturbation after deterministic power solving;
2. the Stokes spontaneous source included the Bose occupation factor plus one;
3. a single-polarization, 1-Hz ASE interpretation made one on/off NF expression
   dimensionally consistent.

However, different entry points mixed W, W/Hz, bandwidth, and polarization
conventions. Some ASE shooting loops had no iteration/time bound. The legacy DRS
path injected first-order Rayleigh power directly into both directions instead
of enforcing the sequential single-then-double scattering topology. The public
solver therefore preserves the locked deterministic gain path but intentionally
does not preserve those noise-model defects.

## ASE convention and equations

For signal frequency nu_k and source wave j, the single-polarization spontaneous
source spectral density per unit length is represented as:

~~~text
q_k(z) = h nu_k sum_j [g_jk P_j(z) F_jk(T)]       W/(Hz m)

F_jk = n_ph + 1   when nu_j > nu_k  (Stokes)
F_jk = -n_ph      when nu_j < nu_k  (anti-Stokes)
n_ph = 1 / (exp(h |nu_j-nu_k| / (k_B T)) - 1)
~~~

The signed effective Raman coupling makes the final anti-Stokes source
non-negative. With optional Rayleigh coupling K, bidirectional ASE satisfies:

~~~text
dA_plus/dz  =  a_k(z) A_plus + K A_minus + q_k(z)
dA_minus/dz = -a_k(z) A_minus - K A_plus - q_k(z)
A_plus(0) = 0, A_minus(L) = 0
~~~

The implementation composes exact affine 2-by-2 transfer steps for
piecewise-constant midpoint coefficients and solves the two boundary conditions
directly. Internal A_plus/A_minus values are single-polarization W/Hz. Reported
ASE power applies polarization_modes and the wavelength-specific reference
bandwidth only at the output boundary.

## Noise-figure reference planes

The solver reports two definitions:

~~~text
F_effective = [1 + S_ASE,total/(h nu)] / G_on-off
F_span      = [1 + S_ASE,total/(h nu)] / G_net
~~~

- effective_noise_figure_db is the Raman on/off effective-gain reference.
- span_noise_figure_db treats the complete fiber/Raman span as an input-output
  black box.
- noise_figure_db selects one of these through noise.nf_reference.

A negative effective NF in dB is not automatically an error for distributed
pre-amplification; the reference plane must always accompany the reported value.
DRS is coherent multipath interference and is not added to ASE NF without an
explicit source/receiver/coherence model.

## DRS topology

Only the twice-scattered power returning to the receiver direction is named
DRS/DRB:

~~~text
-dP_SRB/dz = a_k(z) P_SRB + K P_signal,   P_SRB(L) = 0
 dP_DRB/dz = a_k(z) P_DRB + K P_SRB,      P_DRB(0) = 0
~~~

For zero gain and constant signal power, the analytic limit is:

~~~text
P_SRB(0) = K P_signal L
P_DRB(L) = 0.5 K^2 P_signal L^2
~~~

Automated tests verify the quadratic K-scaling limit. DRS-to-signal power is
reported separately; conversion to system Q or BER additionally requires laser
linewidth/coherence length, polarization statistics, modulation, filtering, and
receiver models.

## Numerical evidence

The locked case uses seven backward pumps, 87 signals, an 80-km fiber, and a
1-km default noise grid.

Recorded public-solver results:

- two-polarization forward ASE PSD: 1.4336e-18 to 2.0992e-17 W/Hz;
- Raman effective NF: -3.9503 to 0.9308 dB;
- ASE+DRS+NF NumPy post-processing median: 0.0101 to 0.0149 s.

Using the 125-m grid as the refinement reference:

| Noise-grid step | Maximum ASE relative difference | Maximum DRS relative difference | Maximum NF absolute difference |
|---|---:|---:|---:|
| 1,000 m (default) | 0.0702% | 0.272% | 0.00300 dB |
| 500 m | lower than default | lower than default | lower than default |
| 250 m | lower than 500 m | lower than 500 m | lower than 500 m |

The default 1-km grid targets large dataset generation. Use 250 to 500 m and
perform a case-specific refinement study for high-accuracy research.

PyTorch-CPU and NumPy spectra agreed at approximately 1e-13 relative error for
ASE/DRS and approximately 1e-12 dB for NF in the recorded check. This is not a
substitute for testing on real CUDA hardware.

## Safety and bounded work

- ASE boundary conditions are direct and contain no convergence loop.
- Noise spatial steps are bounded by noise.max_spatial_steps.
- NumPy noise work shares the per-sample wall-clock deadline.
- CPU dataset rows fail independently.
- PyTorch reconstructs deterministic profiles and propagates ASE/SRB/DRB in
  batch tensors suitable for CUDA.

## Excluded physical effects

The current small-perturbation, mean-power model does not include pump RIN
transfer, polarization-dependent gain, nonlinear phase noise, stimulated
Brillouin scattering, coherent DRS beat statistics, or noise strong enough to
alter pump/signal depletion. Experimental comparison must record OSA resolution
and equivalent-noise bandwidth, polarization convention, filters, connector
losses, and NF reference plane.

## References

- J. Hu et al., JOSA B 22, 2083-2090 (2005), backward-pumped Raman-amplifier
  ASE and double-Rayleigh-scattering model.
- ITU-T Recommendation G.665, characteristics of Raman amplifiers.
- ITU-T G-series Supplement 39, optical-system design and engineering
  considerations.
