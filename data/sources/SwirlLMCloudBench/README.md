# swirl_lm — Google/SwirlLM CloudBench LES

Remote Zarr on GCS, read through [SwirlLMCloudBench.jl](https://github.com/jbphyswx/SwirlLMCloudBench.jl).
500 sites × 4 months × 5 scenarios; 203.78 TB. Per case: `parameters.json`, `sounding.csv`, `data.zarr`.

- Grid: (6 km)² × 6 km, 128×128×480 native, Δx = Δy = 48.8 m, Δz = 12.5 m. Arrays are halo-trimmed to
  124×124. Horizontally periodic, collocated.
- Case key: `(site_id ∈ 0:499, month ∈ (1, 4, 7, 10), experiment)`.
- Only the last of five simulated days is saved, at 20-minute intervals (73 times).

## Contracts

**Zarr.jl reverses the axis order.** Verified against a live `q_c` array in [docs/zarr_layout.md](docs/zarr_layout.md). On disk `shape = [73, 124, 124, 480]`,
`_ARRAY_DIMENSIONS = ["t", "x", "y", "z"]`, `chunks = [1, 124, 124, 60]`. In Julia the same array reports
`size = (480, 124, 124, 73)` and `chunks = (60, 124, 124, 1)`. Build

```julia
julia_dim_names = (Symbol(m[4]), Symbol(m[3]), Symbol(m[2]), Symbol(m[1]))   # ["t","x","y","z"] → (:z,:y,:x,:t)
```

and index *that*. Using a position from `_ARRAY_DIMENSIONS` as an index into `size` or `chunks` reads the
wrong axis: `findfirst(=="z", _ARRAY_DIMENSIONS)` is 4, and `chunks[4]` is the time chunk, not the z chunk.

**Never reduce a lazy Zarr view.** Measurements in [docs/remote_read_findings.md](docs/remote_read_findings.md). Computing on a remote-backed array rather than a local copy cost a
10–100× slowdown once. Read the minimal footprint, `copyto!` into a preallocated buffer, and pass only
views of that buffer onward.

**Pressure is `p_ref`, not `p_ref + p`.** The reference profile is what this source reports as pressure.
Recorded in the row metadata so a table says which convention produced it.

**Condensate arrives as total `q_c`** and is split by a temperature ramp
(`SwirlLMCloudBench.Simulation.condensate_liquid_fraction`, linear 233 K → 273.15 K). So the liquid/ice
split of this source is *itself a parameterisation* — when comparing against a phase-partitioning
closure, plot that ramp as one of the curves rather than treating the split as truth.

**No ice size distribution.** `N_i` and `r̄_i` do not exist here, so the closures needing a phase
relaxation time cannot be evaluated on this source.
