# Data

Two things live here: the shared depot for generated output, and one directory per data source holding
that source's own files alongside the code that reads them.

```
sources/<Source>/       per-source data, adapter packages and docs; see sources/README.md
processed/              tabular block statistics written by Store
models/                 serialized model artifacts
figures/                generated figures
cache/                  workflow bookkeeping
```

The four generated directories are addressed through `MLCondensateDistributions.Depot`, whose root comes
from an explicit argument, the `MLCD_DATA_ROOT` environment variable, or a config file's `data_root`
key. `Depot` has no default root and errors when none of those supplies one, so a checkout and the data
it reads stay independent.

`Store` writes to `<root>/processed/<source>/<product>/<partition>/{data.parquet,manifest.toml}`, and
stamps the schema version, the moment convention, the sample-set definitions and the reduction request
into the Parquet key-value metadata. A file whose stamp is absent or unrecognised is refused on read.

## Legacy tables

`sources/SwirlLMCloudBench/data/tabular/` holds 63 Parquet files, 107,250,021 rows, named
`googleles_case__NNN__month__MM__exp__amip.parquet`, all from one source, one month and one scenario.
They carry a 36-column schema with no `z`, no `time`, no sample count and no schema stamp, so nothing
on disk identifies the code that produced them.

Two inconsistencies within that set:

- `googleles_case__003__month__01__exp__amip.parquet` has **zero rows**.
- `sources/SwirlLMCloudBench/workflow_cache/amip_baseline_checked.tsv` lists **200** cases as
  `generated`, including case 3, against **63** files present. Neither is authoritative.
