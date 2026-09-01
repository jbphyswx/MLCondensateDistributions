# MLCondensateDistributions — Backends, Devices & ML-Framework Architecture (design + work plan)

Status: **DESIGN — approved axes, implementation pending**. This is the persistent plan of record;
it is not all held in any chat context. Update it as work lands (check items off, add file:line refs).

Author intent (verbatim constraints that shaped this):
- Everything should work — GPU training **and** GPU reductions, on real hardware, across backends.
- No half-finished stubs, no `Base.require`, no ad-hoc hacks. Root-cause / proper fixes only.
- ML framework is **pluggable** (Lux, Flux, hand-rolled) — core is framework-agnostic.
- GPU is **backend-agnostic** (CUDA, AMDGPU, Metal, oneAPI via KernelAbstractions) — never CUDA-only.
- GPU is not only for training: BSR GPU reductions, GPU inference, GPU preprocessing all matter.
- Backends must support **inference**, not just training.
- Each ML backend must construct **many architectures** (MLP, transformer, mixture-density/ADG, …).

---

## 0. The three orthogonal axes (do not conflate)

MLCD has been treating "CUDA" as one knob. It is three independent axes:

| Axis | Controls | Mechanism owner |
|---|---|---|
| **Compute device** | *where arrays live* — CPU / CUDA / AMDGPU / Metal / oneAPI | the backend package the user loads; device is **duck-typed** in MLCD |
| **Execution parallelism** | *how work fans out* — serial / threads / distributed / MPI | MLCD `AbstractParallelBackend` (pipeline); BSR `*Backend` (reductions) |
| **ML framework** | *what builds/trains/infers the net* — Lux / Flux / hand-rolled | MLCD framework extensions |

Every feature request ("train on GPU", "BSR GPU mode", "Metal not CUDA", "threaded pipeline",
"Flux instead of Lux", "inference on GPU") is a cell in this grid. Model each axis
backend-agnostically; never bolt a specific backend onto a specific function.

---

## 1. Device handling — duck-typed, lives in extensions (NO core MLDataDevices dep)

- **Fact:** `MLDataDevices.jl` (5 light deps: Adapt, Functors, Preferences, Random, SciMLPublic) is the
  shared device layer that **both Lux and modern Flux (≥0.16) depend on and re-export**. Device types:
  `CPUDevice, CUDADevice, AMDGPUDevice, MetalDevice, oneAPIDevice, OpenCLDevice, ReactantDevice`.
  API: `gpu_device(; force)` (auto-selects loaded+functional backend, else CPU), `cpu_device()`,
  `dev(x)` (recurses any Functors-walkable param tree via Adapt), `MLDataDevices.functional(CUDADevice)`.
  Gotcha: CUDA is only `functional` once **both** `CUDA` **and** `cuDNN` are loaded.
- **Design decision (per owner):** MLCD **core does not depend on MLDataDevices**. The `device` kwarg is
  a plain callable functor. Core default `device = identity` (CPU no-op). The **Lux/Flux extension**
  (which re-exports MLDataDevices) supplies `gpu_device()`/`cpu_device()` and applies them. This keeps
  core light and framework/device-agnostic while still giving full backend-agnostic GPU.
- **Contract:** anywhere data must move, call `device(x)` (move to compute device) and `host(x)` (move
  back to CPU for metrics/serialization). Both default to `identity` in core; framework extensions pass
  real device/host functors. Metrics/decoding always run on host arrays.

---

## 2. Core (framework/device/backend-agnostic) — what belongs here

Files: `src/MLCondensateDistributions.jl`, `src/types.jl`, new `src/training_core.jl`, `utils/dataloader.jl`,
`utils/data_handling.jl`, `utils/*` data/IO, `viz/viz.jl`.

1. **Data & IO** (already core, framework-free): `load_processed_data`, `standardize_data`,
   `prune_incompatible_parquet_files!`, `preview_processed_file`, `DataHandling`.
2. **Pure training math → hoist into `src/training_core.jl`** (currently trapped in `utils/train_lux.jl`,
   all operate on plain `Matrix`/`Vector`, zero framework):
   `_target_metrics, _finite_sample_mask, _standardize_targets, _destandardize_targets, _is_phase_target,
   _build_output_mapping, _sigmoid, _bce_with_logits, _presence_magnitude_loss, _decode_predictions,
   _clamp_physical_constraints`.
3. **Framework-agnostic training loop** in core, calling a small **ML-backend interface** (see §4).
4. **Architecture spec types** (config only, no framework): see §4.
5. **Parallel-execution API** over `AbstractParallelBackend` (see §5).
6. **BSR reduction backend threading** — `backend` kwarg plumbed through coarse-graining (see §6).
7. **Backend-neutral model-artifact schema** (see §7).
8. **Generic function declarations + erroring fallbacks** for everything an extension provides
   (`build_model`, `train_model`, `predict`, `parallel_map`, `parallel_foreach`, `_nprocs`,
   `bsr_execution_backend`, `write_training_diagnostics`).

---

## 3. Extension roster — every extension has a real, non-redundant job

| Extension | Trigger(s) | Job |
|---|---|---|
| `…CairoMakieExt` | CairoMakie (+Printf) | plotting/diagnostics (already real, ~33 KB) |
| `…LuxExt` | Lux | `build_model` for every arch → Lux; Lux `init_params/forward/apply_gradient!`; device via re-exported MLDataDevices; inference |
| `…FluxExt` | Flux | same interface, Flux impls (adapt `model(x)→(y,nothing)`); device via re-exported MLDataDevices; inference |
| `…OhMyThreadsExt` | OhMyThreads | real `parallel_map`/`parallel_foreach` (OMT.tmap/tforeach); also activates BSR ThreadedBackend at session level |
| `…DistributedExt` | Distributed | distributed `parallel_map` (pmap) + `_nprocs()` override |
| `…KernelAbstractionsExt` | KernelAbstractions | generic `bsr_execution_backend(device,…) → BSR.GPUBackend(ka_backend)`; KA.CPU() test path; backend-agnostic layer |
| `…CUDAExt` | KernelAbstractions + CUDA | `bsr_execution_backend(::CUDADevice,…) → BSR.GPUBackend(CUDABackend())` specialization; **trigger set aligned to BSR's convention** (fixes current swap) |

Future device extensions (AMDGPU/Metal/oneAPI) follow CUDAExt's pattern (one `bsr_execution_backend`
method each) — the KA layer makes them trivial.

Notes:
- **Trigger fix:** today MLCD has `CUDAExt=["CUDA"]`, `KAExt=["KernelAbstractions","CUDA"]` — *swapped*
  vs BSR (`KAExt=["KernelAbstractions"]`, `CUDAExt=["KernelAbstractions","CUDA"]`). Align to BSR's
  convention: KA-generic ext on `["KernelAbstractions"]`, CUDA specialization on `["KernelAbstractions","CUDA"]`.
- **Device transfer for training is NOT an MLCD CUDA/KA ext job** — that's Lux/Flux (+MLDataDevices).
  MLCD's CUDA/KA exts exist solely for the **BSR-reduction device→backend mapping** (and future
  MLCD-specific device kernels). This is the honest, non-redundant role.

---

## 4. ML architectures, training, and inference (the framework interface)

Core defines architecture **spec** types (plain config, no framework):

```
abstract type AbstractArchitecture end
struct MLPArch          <: AbstractArchitecture   # hidden_dims, activations, output heads
struct TransformerArch  <: AbstractArchitecture   # whole-column: depth, heads, dim, seqlen(z)
struct MixtureDensityArch <: AbstractArchitecture # ADG-style: n_gaussians, vars (w,qt,ql,qi,θli), n_moments
# (classifier+regressor is expressed as output-head config on any arch, not a separate arch)
```

Core **backend interface** (generic functions; extensions add methods, one method set per framework):

```
build_model(arch::AbstractArchitecture, ::MLBackend; input_dim, output_dim, kwargs...) -> model
init_params(rng, model, ::MLBackend; device=identity)          -> (ps, st)     # Flux: ps in model, st=nothing
forward(model, x, ps, st, ::MLBackend)                          -> (y, st)     # Flux adapter: (model(x), nothing)
apply_gradient!(opt_state, ps, loss_fn, ::MLBackend)            -> (opt_state, ps, loss)
save_weights / load_weights(::MLBackend, blob)                  -> serialize/deserialize the param blob
```

- `MLBackend` is a marker (`LuxBackend`, `FluxBackend`) chosen by which extension is loaded (or explicit).
- `CondensateMLP(...)` is kept as a **thin wrapper** = `build_model(MLPArch(...), backend; ...)` for
  back-compat with existing exports/tests.
- **Training loop** (core, in `training_core.jl`): data→finite-mask→standardize→split→epochs
  (`forward`→`_presence_magnitude_loss`→`apply_gradient!`, early-stop, best-ckpt)→`host`→metrics→save.
  Device via `device`/`host` functors passed from the framework extension's `train_model` method.
- **Inference** (core `predict`): load artifact → `build_model(arch, backend)` → `load_weights` →
  `forward` (on `device`) → `host` → `_decode_predictions`/`_clamp_physical_constraints`. Backend supplies
  only `build_model`/`load_weights`/`forward`.
- **Architecture study deliverables** (Track 4): MLP (baseline, two-head presence+magnitude),
  Transformer (whole-column — learns vertical structure, cloud-top covariances vs motions below),
  MixtureDensity/ADG (predict N-Gaussian params over w,qt,ql,qi,θli → reconstruct PDF/moments; direct
  condensate + liq/ice + w′qₗ′/w′qᵢ′). Metric focus: SGS covariances (cov_*, esp. w′q′), not just means.

---

## 5. Execution parallelism (pipeline fan-out) — real `parallel_map`

- `src/types.jl` already has `AbstractParallelBackend`: `Serial/Threads/Distributed/Auto`. Today they
  only store counts and do nothing. Give them behavior:
  - Core: `parallel_map(f, xs, ::SerialParallelBackend)=map`; `::ThreadsParallelBackend` via a
    `_threaded_map`/`_threaded_foreach` **hook** (Base.Threads `@spawn`/`@sync` fallback); `::Auto` unwraps.
  - `OhMyThreadsExt`: override `_threaded_map`/`_threaded_foreach` → `OMT.tmap`/`OMT.tforeach` (loading
    OhMyThreads transparently upgrades the threaded path — real effect, no signature collision).
  - `DistributedExt`: `parallel_map(f, xs, ::DistributedParallelBackend) = Distributed.pmap`.
- **Refactor `experiments/amip_baseline/batch_generate_data.jl`**: delete `run_case_batch`,
  `run_case_batch_omt` (the `Base.require(Base.PkgId(UUID…))` **hack**), `run_case_batch_distributed`;
  replace with one `run_case_batch(cases, backend) = parallel_map(run_case!, cases, backend)`.
- Bug fixed here already: `AutoParallelBackend(prefer_threads::Bool = False)` → `false` (`types.jl`).

**Axis separation reminder:** this pipeline parallelism (over files/timesteps/cases) is **orthogonal** to
BSR's per-reduction compute backend (§6). A run may be `parallel=:threads` (pipeline) with each case doing
`backend=SerialBackend()` reductions, or vice-versa.

---

## 6. BSR reduction backend threading + finishing BSR's GPU path

BSR backends: `SerialBackend`, `ThreadedBackend(ntasks)`, `GPUBackend{B}(ka_backend)`,
`AutoBackend`, `DistributedBackend{Inner}`, `MPIBackend{Inner}`. Backend-agnostic GPU via KA
(CUDA/AMDGPU/Metal/oneAPI). Activation = load trigger pkg (OhMyThreads/KA/CUDA/Distributed/MPI) + pass
the `*Backend()` to `reduce_stats(...; backend=)`.

**(a) Thread a `backend` kwarg through MLCD** (default `SerialBackend()`), chokepoints:
- `utils/bsr_wrappers.jl`: `bsr_blockwise_mean` (70), `bsr_product_mean` (79), `bsr_blockwise_mean_M2`
  (89), `bsr_blockwise_covariance_C` (100), `bsr_product_moments` (111) → forward to `reduce_stats(...; backend)`.
- `utils/coarse_graining.jl`: `_bsr_block_mean` (9), `cg_horizontal_variance` (180), `cg_product_moments` (300).
- `utils/coarsening_pipeline.jl`: `coarsen_fields_multires_bsr` (118), plus the `coarsen_*` entrypoints
  (223, 244, 414, 437, 597, 600, 687, 690). Thread up to the public API.
- `bsr_execution_backend(device, parallel)` convenience (core + CUDA/KA exts) maps the device/parallel
  choice to the right `BSR.*Backend()`.

**(b) FINISH BSR's GPU device-buffer path (BSR repo — this is mine, and it's currently incomplete):**
- Problem: `src/buffers.jl:28-33` `allocate_tower` hardcodes `Array{Acc,N}`; called unconditionally at
  `api.jl:147` / `prepared.jl:44`. KA kernels are device-agnostic and CPU-validated (`GPUBackend(CPU())`),
  but `GPUBackend(CUDABackend())` through the high-level API allocates **host** buffers → wrong on real GPU.
- Fix: make `allocate_tower`/`allocate_accumulators` **device-aware** — allocate via the KA backend
  (`KernelAbstractions.allocate(b.backend, Acc, dims)` / `similar` on a device array), move inputs to the
  device, keep results on device until finalize, then `host`-copy. Add a `test_gpu_ka.jl` path that
  exercises device allocation on `KA.CPU()` (buffer-type assertions) so the plumbing is covered even
  without CUDA hardware; real-CUDA e2e stays hardware-gated but the code path is complete and correct.

---

## 7. Backend-neutral model artifact

Replace the Lux-typed save NamedTuple with a neutral envelope + opaque weights blob:

```
(; backend::Symbol,                 # :lux | :flux | :handrolled
   arch::AbstractArchitecture,      # reconstruct with build_model(arch, backend)
   weights,                         # backend-opaque (Lux: (ps,st); Flux: model/params)
   μ, σ, μy, σy,                    # scaling Matrices
   feature_cols, target_cols::Vector{Symbol},
   model_output_dim::Int, magnitude_idx, presence_idx::Vector{Int},
   train_fraction::Float64, seed::Int, best_epoch::Int, best_test_loss::Float64)
```

Run artifact (`train_lux.jl:417-436`) is already fully neutral (plain arrays) — keep as-is.
Reload: read envelope → `build_model(arch, backend)` → `load_weights` → ready for `predict`.

---

## 8. Python / PyTorch track (Track 4, parallel)

- `python/train_pytorch.py`: read the **same Parquet** (polars) + a JSON sidecar of the artifact envelope
  (arch/scaling/columns) so Julia↔Python interop is real. Mirror the two-head presence+magnitude loss and
  the metric suite. Same architecture study (MLP/transformer/mixture) for cross-framework comparison.
- Standardize on **Parquet** end-to-end (Julia Parquet2 ↔ Python polars/pyarrow); verify round-trip.

---

## 9. Bugs found (fix as part of this)

- [x] `src/types.jl` `AutoParallelBackend(prefer_threads::Bool = False)` → `false` (undefined `False`).
- [ ] `utils/train_lux.jl:232` `train_fraction <= 0 || train_fraction >= 1 && error(...)` — `&&` binds
  tighter than `||`, so the guard is **dead**. Fix: `(train_fraction <= 0 || train_fraction >= 1) && error(...)`.
  (Fold into the training_core hoist.)
- [ ] BSR host-only `allocate_tower` (see §6b) — the GPU-reduction correctness gap.

Both source bugs were latent because there were **no tests** on those paths — §11 closes that.

---

## 10. Aqua / ExplicitImports hygiene (keep green throughout)

- Every declared `[extensions]` entry must have (1) all triggers in `[weakdeps]`, (2) a real ext file,
  (3) `[compat]`. No empty stubs, no orphaned triggers.
- Core `[deps]` carries no unused deps; `[compat]` includes `julia`.
- `ExplicitImports`: no stale/implicit imports; no undefined exports.

---

## 11. Tests — one per axis (the gap that let the bugs through)

- `test_parallel_backends.jl`: construct Serial/Threads/Distributed/Auto (incl. `AutoParallelBackend()`
  default path — would have caught `False`); `parallel_map`/`parallel_foreach` correctness & ordering;
  OhMyThreads + Distributed extensions produce identical results to serial.
- `test_devices.jl`: `device=identity` default; framework device round-trip on CPU (`cpu_device()`),
  `device=:gpu` errors cleanly when no functional GPU.
- `test_ml_backends.jl`: Lux and Flux each `build_model` every arch; `forward` shape/`(y,st)` contract;
  tiny end-to-end `train_model` on synthetic data reproduces expected loss shape; `predict` round-trips;
  artifact save/load is backend-neutral; guard rejects bad `train_fraction` (catches the §9 bug).
- `test_bsr_backend_threading.jl`: coarse-graining with SerialBackend == ThreadedBackend == GPUBackend(CPU())
  (values), backend arg forwarded from wrappers to `reduce_stats`.
- BSR side: device-aware `allocate_tower` buffer-type assertions on `KA.CPU()`.

---

## 12. Sequencing (milestones)

1. **M1 — Parallel axis:** `parallel_map` core + OhMyThreads/Distributed exts; refactor `batch_generate_data.jl`
   (delete `Base.require`); tests. (Unblocks pipeline throughput, Track 3.)
2. **M2 — Framework axis:** hoist `training_core.jl`; framework interface; move Lux impl to LuxExt; implement
   FluxExt (MLP first); device-aware `train_model` (GPU training works, any backend); `predict` inference;
   neutral artifact; tests. Fix the `train_fraction` bug.
3. **M3 — BSR GPU axis:** finish BSR device-aware buffers; MLCD `bsr_execution_backend` + KA/CUDA ext mapping;
   thread `backend` through coarse-graining; align trigger sets; tests. (GPU reductions work e2e.)
4. **M4 — Architectures:** Transformer + MixtureDensity/ADG in Lux & Flux; architecture-study scorecard on
   SGS covariances.
5. **M5 — Python/PyTorch:** parquet-interop training path + cross-framework comparison.
6. Keep Aqua/ExplicitImports green at every milestone; MLCD CI once BSR/SwirlLMCloudBench are current on GitHub.

---

## 13. Open decisions (owner)

- Training loop: **core-owned with backend primitives** (chosen — max sharing, DRY across Lux/Flux/archs)
  vs per-extension loop. Revisit only if the primitive interface proves leaky for transformers.
- Whether AMDGPU/Metal/oneAPI device extensions ship now or when hardware is available (KA layer makes each
  a ~5-line `bsr_execution_backend` method + a `build`-side device mapping).
