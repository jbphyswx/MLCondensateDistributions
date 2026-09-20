"""
What an incomplete row actually constrains.

A source that does not observe a feature is not reporting a corrupted complete row; it is reporting an
exact observation of the target marginalised over whatever that feature was. Fitting that marginal is
the only thing that is neither biased toward an invented value nor forced to ignore the feature
entirely, and it is what a masked model has to be trained to reproduce.

This module supplies the marginal: a conditional distribution for the absent features given the present
ones, fitted on rows that observe everything, and draws from it.
"""
module Partial

using LinearAlgebra: LinearAlgebra
using Random: Random
using Statistics: Statistics

export GaussianConditional, fit_conditional, conditional_draws, complete_columns

"""
    complete_columns(observed) -> Vector{Int}

Columns of a feature matrix whose every entry is observed.
"""
complete_columns(observed::AbstractMatrix) =
    [j for j in axes(observed, 2) if all(view(observed, :, j))]

"""
    GaussianConditional(mean, covariance)

A joint Gaussian over the feature groups, from which the absent ones are drawn given the present ones.

A Gaussian is chosen because the groups are dimensionless and order one by construction, not because
the features are believed to be jointly normal. It is the reference path's proposal distribution, and
the masked model is scored against the marginal it produces rather than against the proposal itself.
"""
struct GaussianConditional{T <: AbstractFloat, VT <: AbstractVector{T}, AT <: AbstractMatrix{T}}
    mean::VT
    covariance::AT
end

"""
    fit_conditional(X, observed; ridge = 1e-6) -> GaussianConditional

Fit the joint on the columns of `X` that observe every feature.

`ridge` is added to the diagonal so that a feature group which is constant across the complete rows —
a source reducing at one averaging scale makes `log_dx` exactly that — leaves the covariance invertible
instead of singular.
"""
function fit_conditional(X::AbstractMatrix, observed::AbstractMatrix; ridge::Real = 1.0e-6)
    columns = complete_columns(observed)
    length(columns) > size(X, 1) || throw(ArgumentError(
        "fitting a joint over $(size(X, 1)) features needs more than $(size(X, 1)) rows that observe " *
        "all of them, but $(length(columns)) do"))

    complete = Float64.(view(X, :, columns))
    mu = vec(Statistics.mean(complete; dims = 2))
    centred = complete .- mu
    sigma = (centred * centred') ./ length(columns)
    sigma += ridge * LinearAlgebra.I
    return GaussianConditional(mu, sigma)
end

"""
    conditional_draws(rng, gc, x, observed, k) -> Matrix

`k` draws of the full feature vector for one row: its observed entries repeated, and its absent ones
drawn from their conditional distribution given those.

Returns `length(x) x k`. A row observing everything returns its own values `k` times, so a complete row
costs nothing and needs no separate path.
"""
function conditional_draws(rng::Random.AbstractRNG, gc::GaussianConditional,
                           x::AbstractVector, observed::AbstractVector, k::Int)
    k >= 1 || throw(ArgumentError("a marginal needs at least one draw, got $k"))
    T = eltype(gc.mean)
    out = repeat(T.(x), 1, k)
    absent = findall(!, observed)
    isempty(absent) && return out

    present = findall(observed)
    mu_a, mu_p = gc.mean[absent], gc.mean[present]
    S_aa = gc.covariance[absent, absent]
    S_ap = gc.covariance[absent, present]
    S_pp = gc.covariance[present, present]

    # the Schur complement: the conditional mean shifts with how far this row's observed features sit
    # from their own mean, and the conditional spread is what the observed features do not explain
    gain = S_ap / S_pp
    mean_given = mu_a .+ gain * (T.(view(x, present)) .- mu_p)
    # the ridge in the joint carries through the Schur complement, so this stays positive definite and
    # needs no pivoting, whose permutation would have to be undone before the factor could be used
    factor = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S_aa - gain * S_ap')).L

    out[absent, :] .= mean_given .+ factor * randn(rng, T, length(absent), k)
    return out
end

"""
    conditional_draws(rng, gc, X, pattern, k) -> Vector{Matrix}

`k` draws of a whole batch that shares one missingness `pattern`, as `k` matrices the size of `X`.

Missingness is a property of the source, not of the row, so every row of a batch is absent the same
features. Sharing the pattern lets the conditional be formed once for the batch instead of once per
row, which is what makes the reference path affordable enough to check the fast one against.
"""
function conditional_draws(rng::Random.AbstractRNG, gc::GaussianConditional,
                           X::AbstractMatrix, pattern::AbstractVector{Bool}, k::Int)
    k >= 1 || throw(ArgumentError("a marginal needs at least one draw, got $k"))
    length(pattern) == size(X, 1) || throw(DimensionMismatch(
        "the pattern names $(length(pattern)) features but the batch has $(size(X, 1))"))
    T = eltype(gc.mean)
    base = T.(X)
    absent = findall(!, pattern)
    isempty(absent) && return [copy(base) for _ in 1:k]

    present = findall(pattern)
    gain = gc.covariance[absent, present] / gc.covariance[present, present]
    mean_given = gc.mean[absent] .+ gain * (view(base, present, :) .- gc.mean[present])
    factor = LinearAlgebra.cholesky(
        LinearAlgebra.Symmetric(gc.covariance[absent, absent] - gain * gc.covariance[absent, present]')).L

    return map(1:k) do _
        draw = copy(base)
        draw[absent, :] .= mean_given .+ factor * randn(rng, T, length(absent), size(X, 2))
        draw
    end
end

end # module
