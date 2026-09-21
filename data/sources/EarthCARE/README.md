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


We again need to support a local toml or config or env flag to specify the data location (the old python code handles this).
The python code is rosbust and uses earthcarekit etc and a bunch of stuff.


On the julia side we really just need to be able to read and process the raw track data efficiently, reduce it in BSR for the right products etc.
The julia side is to-wit empty, and will need to be built up.

It also has --> polars processing pipelines that filter for cloudiness (but I forget if they store everything we need) and we should be able on the julia side to go straight from files or from parquet.

There was also a big discontinuity in statistics sometime in June 2026 when the new L2 processsing pipeline came in that apaprently changed how a lot of the relations look so we should be sure to be aware of that and what reductions differnt points come from.