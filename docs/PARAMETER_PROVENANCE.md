# Parameter provenance

## Scope of the source statement

The bundled default fiber parameter values and the attenuation and Raman-gain
profiles were transcribed from the VPI parameter file used by the original
research project. The source statement applies to the default fiber/profile
entries listed below. It does not imply that runtime limits, numerical
tolerances, noise-reporting choices, or software architecture came from VPI.

The original VPI file is not included in this repository. Its exact filename,
VPI release, component revision, and export date were not preserved in the
current archive. This is a known provenance gap. The bundled values therefore
support numerical reproduction of this software configuration, but they must
not be presented as independently measured data or as a universal standard
fiber specification.

## Recorded mapping

| Solver field | Bundled value or file | Interpretation in this solver | Recorded source |
|---|---:|---|---|
| `profiles.attenuation_file` | `Attenuation1.dat` | Wavelength in nm; attenuation in dB/km | Original-project VPI parameter file |
| `profiles.raman_gain_file` | `RamanGain(1500).dat` | Frequency shift in Hz; effective Raman coupling used by the locked equations | Original-project VPI parameter file |
| `profiles.raman_cutoff_hz` | `3.505e13 Hz` | Interpolation cutoff | Original-project VPI configuration |
| `fiber.length_m` | `80000 m` | Fiber length | Original-project VPI configuration |
| `fiber.keff` | `2.0` | Polarization-degeneracy divisor in Raman coupling | Original-project VPI configuration |
| `fiber.gamma` | `7.0e-8 1/m` | Rayleigh backscattering coefficient used by ASE/DRS | Original-project VPI configuration |
| `fiber.aeff_m2` | `1.0e-10 m^2` | Effective-area metadata, equivalent to 100 square micrometres | Original-project VPI configuration |

The bundled Raman table is already treated as the effective coupling used by
the locked solver equations. `aeff_m2` is retained as physical metadata and is
not multiplied into that table a second time. Attenuation is converted from
dB/km to the power attenuation coefficient in 1/m by the implementation.

## Integrity record

Git stores the public data tables with LF line endings. The pre-publication
working copy used Windows CRLF line endings. Both byte-level records are kept
below; the parsed numeric values are identical.

| File | Public-repository LF SHA-256 | Pre-publication CRLF SHA-256 |
|---|---|---|
| `raman_solver/data/Attenuation1.dat` | `22a789f40f69743994be739c3d0d9ae88ebdc65203f2a04ab681c75be7efe669` | `9d29e9eff2789df3077d9a7af4c80d3d88aa540c9f5b076dac5d8acce2b35845` |
| `raman_solver/data/RamanGain(1500).dat` | `f0aab7e0074cbb63e7c5920acf6c141c52ea26f4952a0ad17d90fed46fab46ea` | `8175d8a200ba4e429587fc9fe0e0f24e9fb121edae5acbae4c7bf2ffc7be2591` |

## Replacing the defaults

Custom `.dat`, `.txt`, `.csv`, `.xlsx`, or `.mat` profiles can be selected in
the configuration, CLI, API, or GUI. Before publishing results, record:

1. the file origin and the right to use or redistribute it;
2. the VPI version/component and export procedure when applicable;
3. the column definitions and physical units;
4. every scale or conversion applied on import;
5. the final file checksum and solver configuration.

Do not commit proprietary VPI project files. VPI and VPIphotonics are
trademarks of their respective owners; this repository is independent and is
not affiliated with or endorsed by VPIphotonics.
