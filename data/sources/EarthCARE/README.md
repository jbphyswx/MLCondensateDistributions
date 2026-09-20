# earthcare — EarthCARE ACM-CLP and ACM-CAP retrievals

Satellite curtains, 2-D `(along_track, vertical)`. HDF5 per orbit; case key is the orbit id plus the
processing baseline.

## Contracts

**The vertical coordinate is a 2-D field.** `height` is `(along_track, vertical)`, not a 1-D axis — every
along-track position has its own altitude profile.

**Units disagree with their own attributes.** `GRID_pressure_1km` is labelled Pa and carries hPa.
Condensate arrives as `g m⁻³` (ACM-CLP) or `kg m⁻³` (ACM-CAP), not a mixing ratio, so it needs `rho` and
`qv` to convert. The adapter declares the native unit and converts; it never assumes kg/kg.

**The variable set changes with the processing baseline.** ACM-CAP `EXBA` has no temperature, pressure or
humidity; `EXBC` does. A quantity absent from a baseline is absent, not defaulted.

**Retrieval gaps are pervasive.** NaN plus `quality_flag_1km` (which is 3-D, `(…, 10)`) and
`L2_quality_flag_1km`. The sample count per block is therefore data, not a constant.

**Only some quantities exist.** ACM-CAP has no retrieved air velocity — only `CPR_doppler_velocity` —
so `w` moments are unavailable there and the closures needing them cannot run on it.
