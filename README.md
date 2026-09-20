# MLCondensateDistributions

Subgrid condensate distributions learned from high-resolution data, and compared against the canonical
parameterisations.

```
lib/julia/MLCondensateDistributions.jl/   core Julia package — no data-source dependencies
lib/python/                               core Python package
data/sources/<Source>/                    one directory per source: its data AND the code to read it
    lib/{julia,python}/                   the adapter packages; see data/sources/README.md
    data/                                 that source's own files
data/                                     shared depot, addressed by config; see data/README.md
experiments/<Source>/<name>/              source-specific experiments
experiments/<name>/                       cross-source experiments
```

The core knows nothing about any particular dataset. A source translates its native names, units and
axis order into the core vocabulary and declares which quantities it can supply. An experiment depends
on the core plus the sources it uses, and delivers data to the core's methods rather than the core
reaching for data itself.

Statistical reductions are computed by
[BlockwiseStatisticalReductions.jl](https://github.com/jbphyswx/BlockwiseStatisticalReductions), which
produces mergeable statistics over many window sizes in one planned pass. There is no second
statistics path.

## Status

The core vocabulary, schema, reduction, store and closures run.
`experiments/SwirlLMCloudBench/proof_of_concept` runs end to end against a local mirror.

SwirlLM CloudBench has an adapter. MOSAiC-AYiL, SOCRATES and EarthCARE have directories and READMEs.
`experiments/literature_closures` is the next target and needs all three.

## Documentation

- [data/sources/README.md](data/sources/README.md) — the source interface and what each source provides
- [data/README.md](data/README.md) — depot addressing, and what predates the schema rework
- [lib/julia/MLCondensateDistributions.jl/utils/README.md](lib/julia/MLCondensateDistributions.jl/utils/README.md)
- `lib/julia/MLCondensateDistributions.jl/docs/` — numerics, the reduction schedule, remote-read findings
