# Data sources

One directory per source, each holding the Julia and Python pieces needed to read it and present it
through the core's source interface. An experiment depends on the sources it uses and on nothing else.

```
data/sources/<Source>/
├── lib/julia/MLCondensateDistributions<Source>.jl/   implements the core source interface,
│                                                     registers itself on load
├── lib/python/                                       the same source for the Python side
├── data/                                             that source's own files
├── docs/                                             layout notes and measured findings
└── README.md                what the source is, where the data lives, its conventions and gotchas
```

A package name carries no `.jl` suffix — the directory does, the `name` field must not, or Pkg rejects
the package.

The core package knows nothing about any source. A source translates its native names, units and axis
order into the core vocabulary, and declares which quantities it can supply; a quantity it cannot
supply is absent, never substituted.

| source | data | rank | adapter | kind |
|---|---|---|---|---|
| `SwirlLMCloudBench` | SwirlLM CloudBench LES, remote Zarr on GCS | 4-D `(t, x, y, z)` | **yes** | field |
| `MOSAiCAYiL` | MOSAiC-AYiL DALES fielddumps, NetCDF and Zarr v3 | 4-D `(time, z, y, x)` | no | field |
| `SOCRATES` | SAM LES `stat` profiles, 100 m / 12.8 km domain | 2-D `(time, z)` | no | **table** |
| `EarthCARE` | EarthCARE ACM-CLP / ACM-CAP retrievals | 2-D `(along_track, vertical)` | no | field |

A **field** source serves resolved arrays through `load_slab!` and is reduced by
BlockwiseStatisticalReductions at whatever window sizes are asked for. A **table** source serves rows
whose moments are already reduced, through `read_table` and `supplied_quantities`, and contributes at
the one averaging scale it was computed at.
