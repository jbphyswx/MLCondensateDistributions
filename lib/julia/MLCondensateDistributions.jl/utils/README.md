# utils

Support modules included by `src/MLCondensateDistributions.jl`.

| file | provides |
|---|---|
| `workflow_state.jl` | `WorkflowState` — TSV manifests of which cases a workflow has checked. The caller supplies the directory. |
| `env_helpers.jl` | `EnvHelpers` — parsing booleans and integer lists out of environment variables. |
| `dynamics.jl` | `Dynamics` — kinetic energy and turbulent kinetic energy, from fields or from moments. |
| `analysis.jl` | `Analysis` — grouped reductions, quantile summaries, 2-D matrices for plotting. |
| `data_handling.jl` | `DataHandling` — Parquet discovery, column selection, loading. |
| `dataloader.jl` | `load_processed_data`, `standardize_data`, `prune_incompatible_parquet_files!`. |
| `common.jl` | `Common` — robust limits, binned medians, metrics tables. |
| `train_lux.jl` | `train_model`, loaded only by the Lux extension. |

Training and diagnostics are decoupled: training writes an artifact, plotting regenerates figures from
that artifact without retraining.
