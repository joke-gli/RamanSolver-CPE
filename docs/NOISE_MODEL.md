# ASE, DRS, and noise-figure model

## Scope and coupling assumption

The solver uses a perturbative steady-state noise model. Pump and signal powers
are solved first. ASE and Rayleigh-scattered terms are then propagated on the
resulting deterministic power profile, so selecting noise outputs cannot change
gain, pump launch power, or the shooting residual.

This topology follows the backward-pumped Raman-amplifier model described by
J. Hu et al., JOSA B 22, 2083-2090 (2005). Noise-figure reference-plane terms
follow ITU-T G.665. The default 0.1-nm reporting bandwidth is converted to Hz at
each signal wavelength.

## ASE convention

For signal frequency `nu_k` and source wave `j`, the single-polarization
spontaneous source spectral density per unit length is

~~~text
q_k(z) = h nu_k sum_j [g_jk P_j(z) F_jk(T)]       W/(Hz m)

F_jk = n_ph + 1   when nu_j > nu_k  (Stokes)
F_jk = -n_ph      when nu_j < nu_k  (anti-Stokes)
n_ph = 1 / (exp(h |nu_j-nu_k| / (k_B T)) - 1)
~~~

The signed effective Raman coupling keeps the physical source non-negative.
With Rayleigh coupling coefficient `K`, the bidirectional ASE equations are

~~~text
dA_plus/dz  =  a_k(z) A_plus + K A_minus + q_k(z)
dA_minus/dz = -a_k(z) A_minus - K A_plus - q_k(z)
A_plus(0) = 0, A_minus(L) = 0
~~~

Piecewise-constant midpoint coefficients are composed as exact affine 2-by-2
transfer steps, and the two boundary conditions are solved directly. Internal
ASE values are single-polarization W/Hz. `polarization_modes` and the reporting
bandwidth are applied only when output power and NF are formed.

## Noise-figure definitions

The solver reports two explicit reference planes:

~~~text
F_effective = [1 + S_ASE,total/(h nu)] / G_on-off
F_span      = [1 + S_ASE,total/(h nu)] / G_net
~~~

- `effective_noise_figure_db` uses Raman on/off effective gain.
- `span_noise_figure_db` treats the full fiber/Raman span as a black box.
- `noise_figure_db` selects one through `noise.nf_reference`.

A negative effective NF in dB can occur for distributed pre-amplification; the
reference plane must accompany every reported value. Coherent DRS is not added
to ASE NF without an explicit source, receiver, and coherence model.

## Double Rayleigh scattering

Only twice-scattered power returning to the receiver direction is reported as
DRS/DRB:

~~~text
-dP_SRB/dz = a_k(z) P_SRB + K P_signal,   P_SRB(L) = 0
 dP_DRB/dz = a_k(z) P_DRB + K P_SRB,      P_DRB(0) = 0
~~~

For zero gain and constant signal power, the analytic limit is

~~~text
P_SRB(0) = K P_signal L
P_DRB(L) = 0.5 K^2 P_signal L^2
~~~

The self-contained test suite checks this quadratic limit. DRS-to-signal power
is reported separately; conversion to Q or BER additionally needs linewidth or
coherence length, polarization statistics, modulation, filtering, and receiver
models.

## Numerical controls and internal checks

- ASE boundary conditions are direct and contain no convergence loop.
- DRS uses two finite spatial scans.
- `noise.max_spatial_steps` bounds grid work.
- NumPy noise work shares the per-sample wall-clock deadline.
- PyTorch reconstructs profiles and propagates ASE/SRB/DRB in batch tensors.
- Automated checks cover the zero-gain ASE and DRS limits, bandwidth/PSD/NF
  scaling, non-negative ASE/DRS outputs, NumPy/PyTorch agreement, and invariance
  of deterministic outputs when noise calculations are selected.

The default 1-km noise grid targets dataset generation. Use a finer grid and a
case-specific refinement study when the spatial-discretization error matters to
a research claim. CPU tensor checks do not establish target-CUDA throughput or
cross-device precision.

## Excluded effects

The current mean-power model excludes pump RIN transfer,
polarization-dependent gain, nonlinear phase noise, stimulated Brillouin
scattering, coherent DRS beat statistics, and noise strong enough to alter pump
or signal depletion. Experimental work should record OSA resolution and
equivalent-noise bandwidth, polarization convention, filters, connector losses,
and the NF reference plane.

## References

- J. Hu et al., JOSA B 22, 2083-2090 (2005), backward-pumped Raman-amplifier
  ASE and double-Rayleigh-scattering model.
- ITU-T Recommendation G.665, characteristics of Raman amplifiers.
- ITU-T G-series Supplement 39, optical-system design and engineering
  considerations.
