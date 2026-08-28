# Physical parameters and units

## Bundled parameter source

The bundled fiber values, attenuation table, and Raman-gain table are sourced
from a VPI parameter file. The numerical tables required by the solver are
distributed in `raman_solver/data`; running the solver does not require VPI
software or a VPI project file.

The bundled settings describe this package's default fiber configuration. A
user-supplied fiber must declare its own units and must be qualified for the
intended physical system.

## Canonical solver units

| Quantity | Configuration or file field | Canonical unit |
|---|---|---|
| Attenuation x coordinate | profile column 1 | nm |
| Attenuation coefficient | profile column 2 | dB/km |
| Raman x coordinate | profile column 1 | Hz frequency shift |
| Effective Raman coupling | profile column 2 | 1/(W m) |
| Fiber length | `fiber.length_m` | m |
| Polarization factor | `fiber.keff` | dimensionless |
| Rayleigh backscatter coefficient | `fiber.gamma` | 1/m |
| Effective area | `fiber.aeff_m2` | m² |
| Pump and signal wavelength | API and table fields | nm |
| Pump and signal power | API and table fields | W |

The bundled Raman table already contains effective coupling in 1/(W m), so it
is not divided by effective area. When a supplied Raman table is declared in
m/W, the loader calculates effective coupling as

```text
g_effective [1/(W m)] = g_material [m/W] / A_eff [m²].
```

## Supported profile declarations

| Profile axis or value | Accepted unit values |
|---|---|
| Attenuation wavelength | `nm`, `um`, `m` |
| Attenuation coefficient | `db/km`, `db/m`, `1/km`, `1/m` |
| Raman frequency shift | `hz`, `khz`, `mhz`, `ghz`, `thz` |
| Raman gain | `1/(w*m)`, `1/(w*km)`, `m/w` |

Unit names are case-insensitive and common forms such as `µm`, `THz`, and
`W^-1 m^-1` are normalized. Unrecognized declarations fail before integration.

For a power attenuation coefficient, conversions use

```text
alpha [1/m]     = alpha [dB/km] * ln(10) / (10 * 1000)
alpha [dB/km]  = alpha [1/m] * 10 * 1000 / ln(10)
```

An effective Raman value in 1/(W km) is divided by 1000 to obtain 1/(W m).

## Profile file contract

DAT, TXT, CSV, XLSX, XLS, and MAT inputs are supported. Every input must resolve
to a finite real numeric table with at least two rows and exactly two columns:

```text
x_coordinate    physical_value
```

Coordinates must be strictly increasing after unit conversion. Attenuation
wavelengths must be positive, attenuation values must be non-negative, Raman
frequency shifts must lie in 0 to 1e16 Hz, and Raman gain must be non-negative
with at least one positive entry.

MAT level-5/7.2 files support:

- one `N x 2` or `2 x N` numeric table selected by `*_mat_variable`;
- separate numeric vectors selected by `*_mat_x_variable` and
  `*_mat_y_variable`;
- automatic selection when exactly one two-column numeric table exists.

MAT v7.3 is HDF5-based. Export it as MAT v7.2 or a two-column CSV before use.
The `convert-profile` command performs strict reading and unit normalization:

```bash
python -m raman_solver convert-profile \
  --kind attenuation --input attenuation.mat --variable attenuation \
  --x-unit um --y-unit 1/m --output attenuation.csv

python -m raman_solver convert-profile \
  --kind raman --input raman.mat --x-variable shift --y-variable gain \
  --x-unit thz --y-unit m/w --effective-area-m2 1e-10 \
  --output raman.dat
```

Converted output uses canonical units and can be written as CSV, DAT, or TXT.

## Range enforcement

By default, every pump and signal wavelength must lie inside the attenuation
table and every active frequency shift must lie inside the Raman table. The
Raman table must also cover zero through `profiles.raman_cutoff_hz`. A range
failure normally indicates an incorrect unit declaration or an incomplete
profile.

`profiles.allow_profile_extrapolation=true` enables linear extrapolation. Use
it only when the extension is physically justified.

## Bundled defaults

| Setting | Value |
|---|---:|
| `profiles.raman_cutoff_hz` | `3.505e13 Hz` |
| `fiber.length_m` | `80000 m` |
| `fiber.keff` | `2.0` |
| `fiber.gamma` | `7.0e-8 1/m` |
| `fiber.aeff_m2` | `1.0e-10 m²` |

SHA-256 checksums after normalizing text line endings to LF are:

- `Attenuation1.dat`: `22a789f40f69743994be739c3d0d9ae88ebdc65203f2a04ab681c75be7efe669`
- `RamanGain(1500).dat`: `f0aab7e0074cbb63e7c5920acf6c141c52ea26f4952a0ad17d90fed46fab46ea`

For a supplied profile, preserve its source, unit declarations, conversion,
license status, checksum, and effective area when applicable.
