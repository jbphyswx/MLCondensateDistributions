"""
Loss and metrics for a learned closure, with no ML framework in sight.

Every target is a statistic of a finite sample — a window holds `n` points — so how well truth is known
is not a free parameter. It follows from `n` and from the kind of statistic, and each kind has its own
law:

| kind | truth | sampling error of the estimate |
|---|---|---|
| `:fraction` | `k` of `n` samples | binomial: the likelihood is exact, no approximation |
| `:spread` | a standard deviation | relative error `1/sqrt(2n)` |
| `:correlation` | a Pearson correlation `r` | `(1 - r^2)/sqrt(n)` |

So a 100 m window holding four points and a 6 km window holding fifteen thousand are weighted by what
they actually say, and no per-target weight has to be tuned to achieve it.

The scalar functions below state each formula once. [`LossPlan`](@ref) evaluates the same formulas over
whole arrays, which is what training differentiates: reverse-mode automatic differentiation of a scalar
loop allocates one closure per element, and on a 12x4096 batch that cost four seconds and six gigabytes
per gradient. `test_training.jl` asserts the two agree elementwise, so neither can drift from the other.
"""
module Training

using ChainRulesCore: ChainRulesCore
using Statistics: Statistics

export binomial_nll, gaussian_chisq, sampling_variance, target_loss
export LossPlan, loss, loss_gradient, breakdown, total_loss
export target_metrics

"""
Smallest distance a predicted probability is held away from zero and one, in the precision being used.

It must scale with the type. A fixed `1e-12` is below `eps(Float32)`, so `1 - 1e-12` rounds to exactly
one in single precision, `log1p(-q)` becomes `-Inf`, and the loss is infinite on the first batch.
"""
prob_floor(::Type{T}) where {T} = eps(scalar_float(T))

"""
    scalar_float(T) -> Type

The concrete floating-point type underlying `T`.

An array's eltype is not always a plain float: a tracing compiler substitutes its own number type, and
so does a dual number under forward-mode differentiation. `eps` and a numeric literal conversion need
the real thing, while `zero(T)` and `one(T)` are happy with the wrapper.
"""
scalar_float(::Type{T}) where {T <: AbstractFloat} = T
scalar_float(::Type{T}) where {T} = float(eltype(T))

# ── The formulas, stated once, on scalars ───────────────────────────────────────

"""
    binomial_nll(p, k, n) -> Real

Negative log-likelihood of `k` successes in `n` trials at probability `p`, dropping the term that does
not depend on `p`.

**Not divided by `n`.** A window of fifteen thousand samples says more about a cloud fraction than one
of four, and dividing by `n` would discard exactly that. The batch is divided by `sum(n)` instead,
which keeps the relative weighting and the magnitude both.
"""
function binomial_nll(p, k, n)
    f = prob_floor(float(typeof(p)))
    q = clamp(p, f, oneunit(f) - f)
    return -(k * log(q) + (n - k) * log1p(-q))
end

"""
    gaussian_chisq(yhat, y, v) -> Real

Half the squared miss in units of the observation's variance `v`, which is the part of a Gaussian
negative log-likelihood that depends on the prediction.

The `log(v)/2` term is omitted on purpose: `v` comes from the *observation* (see
[`sampling_variance`](@ref)), so that term is the same for every model scored on the same data. It
shifts the loss by a constant, contributes nothing to a gradient, and would otherwise dominate the
number being reported.
"""
gaussian_chisq(yhat, y, v) = (y - yhat)^2 / v / 2

"""
    sampling_variance(kind::Symbol, y, n; floor = 1e-6) -> Real

Variance of a `kind` statistic estimated from `n` samples, given the value `y` that was **observed**.

It is a property of the measurement, not of the model: how well a window pins down its own standard
deviation depends on how many points the window held and on how big that deviation was, and a model's
guess has no say in it. Deriving it from the prediction instead — which an earlier version of this file
did — lets a head that initialises near zero claim near-infinite certainty, which produced a loss of
order `1e24`, a gradient to match, and parameters that overflowed `Float32` on the first step.

`:spread` uses `sigma^2/(2n)`, the variance of a standard deviation, which assumes the field is close
to Gaussian. Condensate is not: its fourth moment exceeds `3 sigma^4`, so a spread target is weighted
somewhat too confidently. Requesting `Moment(:qc,:qc,:qc,:qc)` and using the measured fourth moment
removes the assumption.

`:correlation` uses `(1 - r^2)^2/n`, the large-sample variance of a Pearson correlation.
"""
function sampling_variance(kind::Symbol, y, n; floor::Real = 1.0e-6)
    m = max(n, 1)
    kind === :spread && return max(y^2, floor) / (2 * m)
    kind === :correlation && return max((1 - y^2)^2, floor) / m
    throw(ArgumentError("no sampling law for kind :$kind; :fraction is handled by binomial_nll"))
end

"""
    target_loss(kind::Symbol, yhat, y, n; floor = 1e-6) -> Real

One target's contribution from one row, before any weighting across rows or targets.

This states each formula once and is the reference the vectorised path is checked against elementwise;
it is not the path a training step runs.
"""
function target_loss(kind::Symbol, yhat, y, n; floor::Real = 1.0e-6)
    kind === :fraction && return binomial_nll(yhat, y * n, n)
    return gaussian_chisq(yhat, y, sampling_variance(kind, y, n; floor = floor))
end

# ── The same formulas over whole arrays ─────────────────────────────────────────

"""
    LossPlan(kinds; weights = nothing)

Everything about a loss that does not change from batch to batch, worked out once.

Targets are grouped by kind so that each group is evaluated as whole-array arithmetic with no branch
per element. Nothing here depends on a prediction, so a gradient never flows through it.
"""
struct LossPlan{T <: Real, VS <: AbstractVector{<:Symbol}, VI <: AbstractVector{<:Integer}, VT <: AbstractVector{<:AbstractFloat}}
    kinds::VS
    fraction::VI
    spread::VI
    correlation::VI
    weights::VT
    variance_floor::T
end

"""
    LossPlan(kinds; weights = nothing, variance_floor = 1e-6)

`variance_floor` bounds the observation variance from below, in the squared units of a target — and
every target here is dimensionless and order one, so `1e-6` means a spread measured as smaller than
`1e-3` is treated as `1e-3`. Without it a target observed as exactly zero would claim infinite
certainty and one row would own the whole batch.
"""
function LossPlan(kinds::AbstractVector{Symbol}; weights = nothing, variance_floor::Real = 1.0e-6)
    for k in kinds
        k in (:fraction, :spread, :correlation) ||
            throw(ArgumentError("unknown target kind :$k"))
    end
    variance_floor > 0 ||
        throw(ArgumentError("variance_floor must be positive, got $variance_floor"))
    w = weights === nothing ? ones(Float64, length(kinds)) : collect(float.(weights))
    length(w) == length(kinds) ||
        throw(DimensionMismatch("$(length(w)) weights for $(length(kinds)) targets"))
    T = promote_type(eltype(w), typeof(float(variance_floor)))
    ks = collect(kinds)
    fr = findall(==(:fraction), kinds)
    sp = findall(==(:spread), kinds)
    co = findall(==(:correlation), kinds)
    wv = convert(Vector{T}, w)
    return LossPlan{T, typeof(ks), typeof(fr), typeof(wv)}(ks, fr, sp, co, wv, T(variance_floor))
end

Base.length(p::LossPlan) = length(p.kinds)

"Per-target sums of a masked block, and the weight the batch gave each of its targets."
function _block(rows, Yhat, Y, valid, cnt, kind, floor_)
    yh = @view Yhat[rows, :]
    yy = @view Y[rows, :]
    vv = @view valid[rows, :]
    T = eltype(yh)

    if kind === :fraction
        f = prob_floor(T)
        q = @. clamp(yh, f, one(T) - f)
        L = @. -(yy * cnt * log(q) + (cnt - yy * cnt) * log1p(-q))
        denom = sum(vv .* cnt; dims = 2)
    else
        # the inverse variance of the observation, from the observation. It does not involve `yh`,
        # so it is constant under differentiation and the whole term is a weighted square.
        ivar = if kind === :spread
            @. 2 * cnt / max(yy^2, scalar_float(T)(floor_))
        else
            @. cnt / max((one(T) - yy^2)^2, scalar_float(T)(floor_))
        end
        L = @. (yy - yh)^2 * ivar / 2
        denom = sum(vv; dims = 2)
    end
    # multiplied by the mask rather than selected with `ifelse`: every term above is finite for
    # finite inputs, so there is no NaN in an invalid slot to guard against, and a multiply has no
    # branch and works the same for a Bool mask, a float mask, or a tracing compiler's number type.
    return (sums = sum(L .* vv; dims = 2), denom = denom)
end

"""
    loss(plan::LossPlan, Yhat, Y, valid, counts) -> Real

The scalar a training step minimises.

`Yhat` and `Y` are `targets x rows`; `valid[i, j]` is false where row `j` says nothing about target `i`,
and that entry is skipped entirely — not imputed, not counted, not penalised. `counts[j]` is row `j`'s
sample count.

Two normalisations, because the two families carry their weight differently. A `:fraction` target sums
its per-row likelihoods and divides by the total number of samples those rows held, so a window's
influence is its sample count. The others already hold `n` inside their standard error, so they divide
by the number of valid rows. Both land at order one, which is what makes a weighted sum meaningful.

A target no row speaks to contributes exactly zero. A target whose value is `NaN` because the model
produced `NaN` contributes `NaN`, and must: zeroing it would let a diverged run report a perfect fit.
The two are told apart by the batch weight, never by the value.
"""
function loss(plan::LossPlan, Yhat::AbstractMatrix, Y::AbstractMatrix, valid::AbstractMatrix,
              counts::AbstractVector)
    _check(plan, Yhat, Y, valid, counts)
    T = eltype(Yhat)
    cnt = reshape(counts, 1, :)
    total = zero(T)
    for (rows, kind) in ((plan.fraction, :fraction), (plan.spread, :spread),
                         (plan.correlation, :correlation))
        isempty(rows) && continue
        b = _block(rows, Yhat, Y, valid, cnt, kind, plan.variance_floor)
        # the weights are narrowed to the predictions' precision. Left in Float64 they make the loss
        # Float64, and that cotangent flows back through a Float32 network as a mixed-precision
        # matmul, which drops off the optimised CPU path with a warning and runs generic.
        wv = reshape(convert(Vector{scalar_float(T)}, view(plan.weights, rows)), :, 1)
        total += sum(wv .* b.sums ./ max.(b.denom, 1) .* (b.denom .> 0))
    end
    return total
end

"""
    loss_gradient(plan::LossPlan, Yhat, Y, valid, counts) -> Matrix

Derivative of [`loss`](@ref) with respect to `Yhat`, in closed form.

One fused broadcast per kind, so the backward pass costs about what the forward does. Generic reverse
mode instead has to record the forward arithmetic and replay it, which on a 12x4096 batch was six times
the time and twenty times the memory of this.

    d/dyhat  of  -(k log q + (n-k) log(1-q))   =   -(k/q - (n-k)/(1-q))   inside the clamp, 0 outside
    d/dyhat  of  (y - yhat)^2 * ivar / 2       =   -(y - yhat) * ivar
"""
function loss_gradient(plan::LossPlan, Yhat::AbstractMatrix, Y::AbstractMatrix,
                       valid::AbstractMatrix, counts::AbstractVector)
    _check(plan, Yhat, Y, valid, counts)
    T = eltype(Yhat)
    # `zeros` would put the gradient on the host while the predictions are on a device, and every
    # write below would then be a scalar index into device memory
    dY = zero(Yhat)
    cnt = reshape(counts, 1, :)
    for (rows, kind) in ((plan.fraction, :fraction), (plan.spread, :spread),
                         (plan.correlation, :correlation))
        isempty(rows) && continue
        yh = @view Yhat[rows, :]
        yy = @view Y[rows, :]
        vv = @view valid[rows, :]
        out = @view dY[rows, :]
        denom = kind === :fraction ? sum(vv .* cnt; dims = 2) : sum(vv; dims = 2)
        # `@.` would fuse `reshape` and `view` too, so the column of weights is built first
        wcol = reshape(convert(Vector{scalar_float(T)}, view(plan.weights, rows)), :, 1)
        # a target the batch says nothing about scales by zero rather than by 1/0
        scale = @. wcol / max(denom, 1) * (denom > 0)
        if kind === :fraction
            f = prob_floor(T)
            q = @. clamp(yh, f, one(T) - f)
            inside = @. (yh > f) & (yh < one(T) - f)
            @. out = -scale * (yy * cnt / q - (cnt - yy * cnt) / (one(T) - q)) * vv * inside
        else
            ivar = if kind === :spread
                @. 2 * cnt / max(yy^2, scalar_float(T)(plan.variance_floor))
            else
                @. cnt / max((one(T) - yy^2)^2, scalar_float(T)(plan.variance_floor))
            end
            @. out = -scale * (yy - yh) * ivar * vv
        end
    end
    return dY
end

function ChainRulesCore.rrule(::typeof(loss), plan::LossPlan, Yhat::AbstractMatrix,
                              Y::AbstractMatrix, valid::AbstractMatrix, counts::AbstractVector)
    value = loss(plan, Yhat, Y, valid, counts)
    function loss_pullback(delta)
        dY = loss_gradient(plan, Yhat, Y, valid, counts)
        return (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), delta .* dY,
                ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent())
    end
    return value, loss_pullback
end

"""
    breakdown(plan::LossPlan, Yhat, Y, valid, counts) -> (; loss, per_target, contributions)

[`loss`](@ref) with the per-target detail a scorecard reports. Allocates a little more and is not what
a training step calls; the number it returns as `loss` is the same one.

`per_target` is `NaN` for a target no row in the batch speaks to, rather than zero, which would read as
a target that fitted perfectly.
"""
function breakdown(plan::LossPlan, Yhat::AbstractMatrix, Y::AbstractMatrix, valid::AbstractMatrix,
                   counts::AbstractVector)
    _check(plan, Yhat, Y, valid, counts)
    cnt = reshape(counts, 1, :)
    m = length(plan)
    per_target = fill(NaN, m)
    contributions = zeros(float(eltype(Yhat)), m)
    for (rows, kind) in ((plan.fraction, :fraction), (plan.spread, :spread),
                         (plan.correlation, :correlation))
        isempty(rows) && continue
        b = _block(rows, Yhat, Y, valid, cnt, kind, plan.variance_floor)
        for (a, i) in enumerate(rows)
            b.denom[a] > 0 || continue
            per_target[i] = b.sums[a] / b.denom[a]
            contributions[i] = plan.weights[i] * per_target[i]
        end
    end
    return (loss = sum(contributions), per_target = per_target, contributions = contributions)
end

function _check(plan::LossPlan, Yhat, Y, valid, counts)
    m, n = size(Y)
    size(Yhat) == (m, n) || throw(DimensionMismatch(
        "predictions are $(size(Yhat)) but truth is $((m, n))"))
    size(valid) == (m, n) || throw(DimensionMismatch(
        "the validity mask is $(size(valid)) but truth is $((m, n))"))
    length(plan) == m || throw(DimensionMismatch("$(length(plan)) kinds for $m targets"))
    length(counts) == n || throw(DimensionMismatch("$(length(counts)) counts for $n rows"))
    return nothing
end

"""
    total_loss(Yhat, Y, valid, kinds, counts; weights = nothing)

[`breakdown`](@ref) for a caller that has no [`LossPlan`](@ref) to hand. Builds one per call, so it is
for scoring and tests rather than for a training loop.
"""
total_loss(Yhat::AbstractMatrix, Y::AbstractMatrix, valid::AbstractMatrix,
           kinds::AbstractVector{Symbol}, counts::AbstractVector; weights = nothing) =
    breakdown(LossPlan(kinds; weights = weights), Yhat, Y, valid, counts)

# ── Metrics ─────────────────────────────────────────────────────────────────────

"""
    target_metrics(y_true, y_pred) -> (; mse, rmse, mae, r2, n)

Plain skill numbers for one target, on whatever subset the caller passes.

`r2` is `NaN` when the truth has no variance, which is what a constant target gives and is not a
perfect fit.
"""
function target_metrics(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "$(length(y_true)) truths against $(length(y_pred)) predictions"))
    n = length(y_true)
    n > 0 || return (mse = NaN, rmse = NaN, mae = NaN, r2 = NaN, n = 0)
    err = y_pred .- y_true
    mse = Statistics.mean(abs2, err)
    denom = sum(abs2, y_true .- Statistics.mean(y_true))
    return (mse = mse, rmse = sqrt(mse), mae = Statistics.mean(abs, err),
            r2 = denom == 0 ? NaN : 1 - sum(abs2, err) / denom, n = n)
end

end # module
