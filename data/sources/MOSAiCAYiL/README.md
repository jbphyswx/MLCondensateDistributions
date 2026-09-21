# mosaic_ayil — MOSAiC-AYiL DALES large-eddy simulation

Arctic mixed-phase cases, 190 days on one grid. Read through `MOSAiCAYiL.jl`, which already provides a
unified reader, the scalar-name translation and a Zarr conversion path — wrap it, do not reimplement it.

- Fielddump NetCDF and Zarr v3, 4-D `(time, z, y, x)`, `float32`, `_FillValue = NaN`.
- `itot = jtot = 320`, `kmax = 286` faces; uniform 10 m below 1220 m, geometric stretch, uniform ≈185 m
  above 7139 m. `khigh = 200` (≈2447 m) in the fielddumps. 6 snapshots per 3-hour day.
- Case key: `date` as `YYYYMMDD`.
- Fields: `qt`, `thl`, `ql`/`q_cloud_liquid`, `q_ice`, `q_rain`, `q_snow`, `q_graupel` and their number
  concentrations `n_*`; `u`, `v`, `w`; derived `temperature`, `exner`, `pressure`.

## Contracts

**Arakawa-C staggering.** `u` lives on `xu`, `v` on `yv`, `w` on `zw`; scalars are on cell centres.
Anything combining `w` with a scalar has to interpolate first.

**Pressure and exner are 1-D in `z`.** DALES has no 3-D pressure; the slab-mean hydrostatic profile is
broadcast. Treat them as profiles, not fields.

**The Julia reader is canonical.** Where the older Python converter spells a scalar differently
(`q_ice` vs `q_cloud_ice` for `sv008`) the two mean the same quantity and the Julia spelling wins.

**This is the source for the mixed-phase closures.** It carries `n_ice`, `n_snow` and `n_graupel`
alongside the mixing ratios, so a phase relaxation time can be computed rather than assumed.


The package handles all machinery, though local data are of course not git stored and can be accessed via local paths (we should probably support env flag or some sort of preferences or toml for this idk.) 


We MUST ensure our analysis respects both the `good` case list and the z_tops chosen to avoid anomalous ice polluting the data.
