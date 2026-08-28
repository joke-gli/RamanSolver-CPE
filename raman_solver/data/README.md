# Bundled solver data

The fiber values and physical profile tables in this directory are sourced
from a VPI parameter file and form the runnable default configuration. VPI
software and a VPI project file are not required at runtime.

Canonical table units are:

- `Attenuation1.dat`: wavelength in nm, attenuation in dB/km;
- `RamanGain(1500).dat`: frequency shift in Hz, effective Raman coupling in
  1/(W m).

SHA-256 checksums after normalizing text line endings to LF are:

- `Attenuation1.dat`: `22a789f40f69743994be739c3d0d9ae88ebdc65203f2a04ab681c75be7efe669`
- `RamanGain(1500).dat`: `f0aab7e0074cbb63e7c5920acf6c141c52ea26f4952a0ad17d90fed46fab46ea`

Custom profiles can be selected through configuration, Python, the command
line, or the interface. See `docs/PHYSICAL_PARAMETERS.md` for formats, unit
conversion, MAT selection, and range requirements.
