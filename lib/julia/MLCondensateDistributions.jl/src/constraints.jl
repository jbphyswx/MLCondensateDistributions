"""
Bounds a predicted subgrid relation has to satisfy, written so that a violating value is unreachable.

Two of them are exact consequences of the grid-mean condensate being an input and the cloudy set being
`{q_c >= q_threshold}`, so they hold for every row rather than on average, and whatever the network has
learned. A penalty term makes a violation expensive; a parameterisation makes it impossible, and only
the second is a guarantee.
"""
module Constraints

export cloud_fraction_ceiling, condensate_variance_floor
export correction_window, MAX_CORRECTION, anchored_deficit
export realisable_correlations, scale_to_integral

"""
    cloud_fraction_ceiling(mean_qc, q_threshold) -> Real

The largest cloud fraction a cell holding `mean_qc` can have.

Condensate is non-negative and is at least `q_threshold` on the cloudy part, so
`mean_qc >= C q_threshold`. Exact for every row, and it takes a cell with no condensate to a cloud
fraction of zero as a continuous limit rather than by a separate branch.
"""
cloud_fraction_ceiling(mean_qc, q_threshold) =
    min(one(float(typeof(mean_qc))), mean_qc / q_threshold)

"""
    condensate_variance_floor(mean_qc, cloud_fraction, q_threshold) -> Real

The smallest condensate variance a cell holding `mean_qc` over a fraction `cloud_fraction` can have.

Splitting the mean over the cloudy set and applying Cauchy-Schwarz to the cloudy part gives
`E[qc^2] >= (mean_qc - (1 - C) q_threshold)^2 / C`, and the floor is that less `mean_qc^2`. It is
attained when the condensate is uniform across the cloudy area, and it tends to `mean_qc^2 (1 - C) / C`
as the threshold falls. Zero where the bound is vacuous.
"""
function condensate_variance_floor(mean_qc, cloud_fraction, q_threshold)
    FT = float(promote_type(typeof(mean_qc), typeof(cloud_fraction), typeof(q_threshold)))
    C = FT(cloud_fraction)
    C > 0 || return zero(FT)
    # squaring needs a non-negative lower bound on the cloudy mass: where the clear part alone could
    # account for the mean, Cauchy-Schwarz says nothing and squaring a negative would invent a floor
    cloudy_mass = max(FT(mean_qc) - (one(FT) - C) * FT(q_threshold), zero(FT))
    return max(cloudy_mass^2 / C - FT(mean_qc)^2, zero(FT))
end

"Width of the deficit window over which a correction is allowed to act, in units of `Q1`."
const CORRECTION_WIDTH = 4.0

"""
Largest correction that still leaves the corrected deficit non-decreasing in the deficit.

`W(Q1) = exp(-Q1^2 / 2 W0^2)` has `|W'|` at most `1 / (W0 sqrt(e))`, attained at `Q1 = +/- W0`, so a
correction bounded by `W0 sqrt(e)` keeps `d(Q1_eff)/d(Q1) = 1 + W' delta` non-negative everywhere. A
shift of this size in `Q1` is far larger than any correction a fit needs, so the bound costs nothing.
"""
const MAX_CORRECTION = CORRECTION_WIDTH * sqrt(ℯ)

"""
    correction_window(Q1) -> Real

How much of a correction is admitted at deficit `Q1`, falling to zero far from saturation.

This is what makes the analytic limits unreachable by training: as the cell dries or saturates the
correction vanishes and the closure's own asymptotes are recovered exactly.
"""
correction_window(Q1) = exp(-Q1^2 / (2 * CORRECTION_WIDTH^2))

"""
    anchored_deficit(Q1, raw) -> Real

`Q1` corrected by a network output `raw`, windowed so the correction vanishes far from saturation and
bounded so the result stays non-decreasing in `Q1`.

`raw` is unbounded; `tanh` is what bounds it. `raw = 0` returns `Q1` unchanged, which is what lets an
untrained head reproduce the closure it anchors on exactly.

`raw` must not itself depend on `Q1`: the monotonicity holds because the correction is constant in
`Q1`, and a correction that reads `Q1` breaks the proof rather than the code.
"""
anchored_deficit(Q1, raw) = Q1 + correction_window(Q1) * MAX_CORRECTION * tanh(raw)

"""
    realisable_correlations(r_uv, raw_uc, raw_vc) -> (r_uc, r_vc)

Two correlations with a third variable that are jointly attainable, given the correlation `r_uv`
between the first two.

Predicting `r_uc` and `r_vc` independently can describe no field at all: with `r_uv = -0.9`, the pair
`(0.9, 0.9)` needs a correlation matrix that is not positive semi-definite, and a moment set that no
field can produce is not a physics error but a meaningless answer. Fixing `r_uc` leaves `r_vc` confined
to `r_uv r_uc +/- sqrt((1 - r_uv^2)(1 - r_uc^2))`, and writing it in that form makes every output
realisable by construction rather than by penalty.

`raw_uc` and `raw_vc` are unbounded, as a network's outputs are.
"""
function realisable_correlations(r_uv, raw_uc, raw_vc)
    r_uc = tanh(raw_uc)
    span = sqrt(max((1 - r_uv^2) * (1 - r_uc^2), zero(float(typeof(r_uv)))))
    return (r_uc, r_uv * r_uc + tanh(raw_vc) * span)
end

"""
    scale_to_integral(values, weights, target) -> Matrix

Rescale each column of `values` so that `sum(weights .* values)` over its levels equals `target`.

`values` and `weights` are `levels x columns` and `target` is one number per column. What the quantity
is, what the weights are and where the target comes from are all the caller's: for a condensate path
the weights would be `rho dz` and the target the column's own integrated mean, but nothing here assumes
that.

A column whose unconstrained integral is zero is left alone. Scaling cannot reach a non-zero target
from nothing, and inventing a vertical distribution to hit one would be making up the very thing the
constraint is supposed to pin down.

Multiplicative, so a non-negative profile stays non-negative and the shape the network predicted
survives — only its amplitude is set. Written without mutation so it differentiates as it stands.
"""
function scale_to_integral(values::AbstractMatrix, weights::AbstractMatrix,
                           target::AbstractVector)
    size(weights) == size(values) || throw(DimensionMismatch(
        "the weights are $(size(weights)) but the values are $(size(values))"))
    length(target) == size(values, 2) || throw(DimensionMismatch(
        "$(length(target)) column targets against $(size(values, 2)) columns"))
    current = sum(weights .* values; dims = 1)
    # `@.` fuses every call in the expression, `reshape` included, so the row of targets is built first
    wanted = reshape(target, 1, :)
    scale = @. ifelse(current == 0, one(eltype(current)), wanted / current)
    return values .* scale
end

end # module
