# Bundled physical profiles

The default fiber parameter values and the attenuation and Raman-gain tables in
this directory were transcribed from the VPI parameter file used by the
original research project. They are included to reproduce the locked numerical
configuration; they are not claimed to be independent measurements or a
universal standard fiber model.

The original VPI parameter file and VPI software are not distributed with this
package. Its exact filename, VPI version, component revision, and export date
were not preserved in the current archive. See the repository files
`docs/PARAMETER_PROVENANCE.md` and `NOTICE` for the complete provenance record
and redistribution boundary.

Locked SHA-256 checksums:

- `Attenuation1.dat`: `9d29e9eff2789df3077d9a7af4c80d3d88aa540c9f5b076dac5d8acce2b35845`
- `RamanGain(1500).dat`: `8175d8a200ba4e429587fc9fe0e0f24e9fb121edae5acbae4c7bf2ffc7be2591`

Custom profiles can be selected through a configuration file, the CLI, the
Python API, or the GUI. Record the source, units, conversion, license status,
and checksum of every replacement profile used in a reproducible experiment.
