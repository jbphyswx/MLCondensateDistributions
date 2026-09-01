module BSRWrappers

# Thin MLCD-side adapter onto the rebuilt BlockwiseStatisticalReductions (BSR) `reduce_stats` API.
#
# BSR is a general reduction engine; MLCD is an unprivileged consumer. All that lives here is the
# glue that turns MLCD's block-statistics requests into `reduce_stats` calls. We define a few custom
# statistic *tags* using BSR's public extension interface — but only to expose the central-moment
# NUMERATORS (M2 = Σ(x-x̄)², C = Σ(x-x̄)(y-ȳ)) that BSR's `VarAcc`/`CovAcc` already store internally.
# MLCD carries those numerators through its own vertical Chan/Pebay merges (see StatisticalMethods /
# MOMENTS_NUMERICS_PIPELINE.md), so exposing them directly (a) fuses each request into one pass and
# (b) narrows Float64→Float32 exactly once, matching the pure-array `conv3d_*` ground truth. No MLCD
# domain logic goes into BSR.

using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR, AbstractStatistic, AbstractAccumulator, VarAcc, CovAcc,
    accumulation_eltype, reduce_stats, Mean, Var, Cov

# ── Fused product-mean accumulator: ⟨xy⟩ per block WITHOUT materializing the product array ──
# A clean arity-2 mergeable monoid summing x*y (associative + commutative). Restores the fused
# behavior of the pre-rebuild `product_mean` — the elementwise product never leaves the block loop.

"Accumulator holding count and Σ(x·y) — the fused product-sum."
struct ProdMeanAcc{T} <: AbstractAccumulator
    n::Int
    s::T
end
BSR.empty_acc(::Type{ProdMeanAcc{T}}) where {T} = ProdMeanAcc{T}(0, zero(T))
BSR.lift(::Type{ProdMeanAcc{T}}, x, y) where {T} = ProdMeanAcc{T}(1, T(x) * T(y))
Base.merge(a::ProdMeanAcc{T}, b::ProdMeanAcc{T}) where {T} = ProdMeanAcc{T}(a.n + b.n, a.s + b.s)
BSR.arity(::Type{<:ProdMeanAcc}) = 2

"`ProdMean()` — the block mean of the elementwise product ⟨xy⟩ (arity 2), computed fused."
struct ProdMean <: AbstractStatistic end
BSR.accumulator_type(::ProdMean, ::Type{Tin}) where {Tin} = ProdMeanAcc{accumulation_eltype(Tin)}
BSR.result_value(::ProdMean, a::ProdMeanAcc{T}, ::Type{Tout}) where {T,Tout} = Tout(a.s / a.n)
BSR.default_output_eltype(::ProdMean, ::Type{Tin}) where {Tin} = Tin
BSR.stat_name(::ProdMean) = :prodmean

# ── Custom tags exposing the raw central-moment numerators (arity inferred from the accumulator) ──

"`M2Sum()` — the variance numerator Σ(x-x̄)² per block (BSR `VarAcc.M2`)."
struct M2Sum <: AbstractStatistic end
BSR.accumulator_type(::M2Sum, ::Type{Tin}) where {Tin} = VarAcc{accumulation_eltype(Tin)}
BSR.result_value(::M2Sum, a::VarAcc{T}, ::Type{Tout}) where {T,Tout} = Tout(a.M2)
BSR.default_output_eltype(::M2Sum, ::Type{Tin}) where {Tin} = Tin
BSR.stat_name(::M2Sum) = :m2

"`CSum()` — the covariance numerator Σ(x-x̄)(y-ȳ) per block (BSR `CovAcc.C`). Arity 2."
struct CSum <: AbstractStatistic end
"`MeanX()` — the mean of the first field of a pair (BSR `CovAcc.meanx`). Arity 2."
struct MeanX <: AbstractStatistic end
"`MeanY()` — the mean of the second field of a pair (BSR `CovAcc.meany`). Arity 2."
struct MeanY <: AbstractStatistic end
for S in (:CSum, :MeanX, :MeanY)
    @eval BSR.accumulator_type(::$S, ::Type{Tin}) where {Tin} = CovAcc{accumulation_eltype(Tin)}
    @eval BSR.default_output_eltype(::$S, ::Type{Tin}) where {Tin} = Tin
end
BSR.result_value(::CSum, a::CovAcc{T}, ::Type{Tout}) where {T,Tout} = Tout(a.C)
BSR.result_value(::MeanX, a::CovAcc{T}, ::Type{Tout}) where {T,Tout} = Tout(a.meanx)
BSR.result_value(::MeanY, a::CovAcc{T}, ::Type{Tout}) where {T,Tout} = Tout(a.meany)
BSR.stat_name(::CSum) = :csum
BSR.stat_name(::MeanX) = :meanx
BSR.stat_name(::MeanY) = :meany

# ── Wrappers (signatures + return semantics unchanged from the pre-rebuild versions) ──

"""bsr_blockwise_mean(arr, fx, fy, fz)

Blockwise (non-overlapping, truncating) mean over `(fx, fy, fz)` blocks. Returns an Array.
"""
function bsr_blockwise_mean(arr::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    f = (fx, fy, fz)
    return reduce_stats(arr, f; stats = (Mean(),))(f, Mean())
end

"""bsr_product_mean(x, y, wx, wy, wz)

Blockwise mean of the elementwise product `x .* y` (≡ ⟨xy⟩ per block). Returns an Array.
"""
function bsr_product_mean(x::AbstractArray, y::AbstractArray, wx::Int, wy::Int, wz::Int)
    f = (wx, wy, wz)
    return reduce_stats(x, y, f; stats = (ProdMean(),))(f, ProdMean())
end

"""bsr_blockwise_mean_M2(arr, fx, fy, fz)

Return `(mean, M2)` where `M2` is the population sum of squared deviations `Σ (x - x̄)²` per block,
matching `conv3d_block_mean_M2` semantics. `Mean` and `M2Sum` share one `VarAcc` ⇒ single pass.
"""
function bsr_blockwise_mean_M2(arr::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    f = (fx, fy, fz)
    nt = reduce_stats(arr, f; stats = (Mean(), M2Sum()))[f]
    return nt.mean, nt.m2
end

"""bsr_blockwise_covariance_C(x, y, fx, fy, fz)

Return `(mean_x, mean_y, C)` where `C` is the population covariance numerator `Σ (x−x̄)(y−ȳ)` per
block, matching `conv3d_block_covariance_C` semantics. `MeanX`/`MeanY`/`CSum` share one `CovAcc`.
"""
function bsr_blockwise_covariance_C(x::AbstractArray{T,3}, y::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    f = (fx, fy, fz)
    nt = reduce_stats(x, y, f; stats = (MeanX(), MeanY(), CSum()))[f]
    return nt.meanx, nt.meany, nt.csum
end

"""bsr_product_moments(x, y, wx, wy, wz; corrected=true)

NamedTuple `(mean_x, mean_y, var_x, var_y, cov_xy)` per block (field names preserved from the
pre-rebuild API). `corrected` selects sample (÷(n-1)) vs population (÷n) variance/covariance.
"""
function bsr_product_moments(x::AbstractArray, y::AbstractArray, wx::Int, wy::Int, wz::Int; corrected::Bool = true)
    f = (wx, wy, wz)
    rx = reduce_stats(x, f; stats = (Mean(), Var(; corrected = corrected)))[f]
    ry = reduce_stats(y, f; stats = (Mean(), Var(; corrected = corrected)))[f]
    cxy = reduce_stats(x, y, f; stats = (Cov(; corrected = corrected),))(f, Cov(; corrected = corrected))
    return (mean_x = rx.mean, mean_y = ry.mean, var_x = rx.var, var_y = ry.var, cov_xy = cxy)
end

export bsr_blockwise_mean, bsr_product_mean, bsr_product_moments, bsr_blockwise_mean_M2, bsr_blockwise_covariance_C
export M2Sum, CSum, MeanX, MeanY, ProdMean

end # module
