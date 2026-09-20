"""
A published closure carrying a learned correction, presented as a closure like any other.

Being an `AbstractClosure` is the point: the scorecard, the calibrator and the sensitivity prober that
already exist for the analytic closures apply to a learned one without change, so the comparison is on
identical rows through identical code rather than through a second path written for the occasion.

The correction is any callable, not a network type, so nothing here depends on a machine-learning
framework and either backend can supply one.
"""
module LearnedClosures

using ..Closures: Closures
using ..Constraints: Constraints

export NNClosure

"""
    NNClosure(anchor, correction; q_threshold)

`anchor` evaluated at a deficit the `correction` is allowed to shift, with the cloud fraction held
under the ceiling the grid-mean condensate implies.

`correction(features) -> Real` returns one unbounded number per row; [`Constraints.anchored_deficit`](@ref)
is what bounds it. A correction of zero reproduces `anchor` exactly wherever the ceiling is slack, which
is what makes an untrained closure and the published one the same object rather than two similar ones.

`correction` must not read the deficit: the guarantee that cloud fraction does not fall as a cell
approaches saturation holds because the correction is constant in `Q1`.
"""
struct NNClosure{A <: Closures.AbstractClosure, F, T <: AbstractFloat} <: Closures.AbstractClosure
    anchor::A
    correction::F
    q_threshold::T
end

NNClosure(anchor, correction; q_threshold) =
    NNClosure(anchor, correction, float(q_threshold))

Closures.required_inputs(c::NNClosure) =
    unique(vcat(Closures.required_inputs(c.anchor), [:mean_qc, :features]))

function Closures.evaluate(c::NNClosure, input)
    absent = Closures.missing_inputs(c, input)
    isempty(absent) || throw(ArgumentError(
        "NNClosure over $(nameof(typeof(c.anchor))) needs $(join(absent, ", ")), which the input does " *
        "not supply. It reads $(join(Closures.required_inputs(c), ", ")). No default is substituted."))

    sigma = input[:sigma_s]
    sigma > 0 || throw(ArgumentError("sigma_s must be positive, got $sigma"))
    Q1 = input[:sbar] / sigma
    shifted = Constraints.anchored_deficit(Q1, c.correction(input[:features]))

    names = Closures.required_inputs(c.anchor)
    values = map(k -> k === :sbar ? shifted * sigma : input[k], names)
    out = Closures.evaluate(c.anchor, NamedTuple{Tuple(names)}(Tuple(values)))

    ceiling = Constraints.cloud_fraction_ceiling(input[:mean_qc], c.q_threshold)
    return merge(out, (cloud_fraction = min(out.cloud_fraction, ceiling),
                       Q1 = shifted, deficit_shift = shifted - Q1))
end

end # module
