"""
The features a learned closure reads, as dimensionless groups of a stored row.

A host model carries the grid mean of everything it prognoses — including condensate, which is
advected, sedimented and acted on by microphysics — and carries no subgrid relation at all. So a grid
mean is admissible as a feature and a subgrid condensate statistic is not: the latter is what a closure
predicts. [`admissible_column`](@ref) is that rule, and a group reading a refused column cannot be
registered.

Groups are dimensionless by construction. Temperature leaves the problem through the saturation-deficit
linearisation, which converts every `K`-carrying moment onto the `kg kg-1` scale, and the remaining
`L` and `T` units cancel against the vertical-velocity spread and the window extent. A group is
therefore comparable across sources, resolutions and climates without being rescaled by statistics of
whatever happened to be in the training set.
"""
module Features

using ..Closures: Closures
using ..ClosureInputs: ClosureInputs
using ..Quantities: Quantities
using ..Schema: Schema
using ..Vocabulary: Vocabulary

export FeatureGroup, register_group!, group, registered_groups, group_reads
export FeatureSpec, feature_names, build_features
export admissible_column, refusal_reason
export PROGNOSTIC_GROUPS, THIRD_MOMENT_GROUPS, SATURATION_COLUMNS

# ── What may be read ────────────────────────────────────────────────────────────

"""
Geometry columns a feature may read: the window's own size and position in height.

`z` and `dz` are physical coordinates a closure depends on through pressure and stratification. The
horizontal ones are extents, not positions.
"""
const ADMISSIBLE_GEOMETRY = (:z, :dz, :extent_x, :extent_y, :extent_track,
                             :native_dx, :native_dy, :native_dz, :native_dtrack)

"""
Geometry columns a feature may not read, and why each is refused.

`column_*` and `window_index` group rows into vertical columns and `lat`/`lon`/`source`/`case`/`time_*`
say where a row came from. A closure that reads any of them has memorised a location or a case rather
than learned a relation. `n` is the window's sample size, which weights a row's contribution to the
loss and is not a property of the air.
"""
const REFUSED_GEOMETRY = (
    :source => "provenance, not physics",
    :case => "provenance, not physics",
    :time_start => "provenance, not physics",
    :time_end => "provenance, not physics",
    :lat => "a location, and a closure is not a function of where it is applied",
    :lon => "a location, and a closure is not a function of where it is applied",
    :column_x => "a grouping label for reassembling a column, carrying no physical meaning",
    :column_y => "a grouping label for reassembling a column, carrying no physical meaning",
    :column_track => "a grouping label for reassembling a column, carrying no physical meaning",
    :window_index => "a grouping label for reassembling a column, carrying no physical meaning",
    :n => "the window's sample size, which weights the loss rather than describing the air",
)

"""
Fields whose value is a function of the condensate field, beyond those `Vocabulary` marks
`:condensate`.

A vertical gradient of condensate is a condensate observation, but its registered kind is `:derived`,
so the kind alone does not catch it.
"""
const CONDENSATE_DERIVED = (:dqldz, :dqidz)

_is_condensate(f::Symbol) =
    Vocabulary.field(f).kind === :condensate || f in CONDENSATE_DERIVED

"""
    refusal_reason(col::Symbol) -> Union{Nothing,String}

Why `col` may not be a feature, or `nothing` when it may.
"""
function refusal_reason(col::Symbol)
    col in ADMISSIBLE_GEOMETRY && return nothing
    for (name, why) in REFUSED_GEOMETRY
        col === name && return why
    end
    q, set = try
        Schema.parse_column(col)
    catch err
        err isa ArgumentError && return "not a quantity column and not an admissible geometry column"
        rethrow()
    end
    q isa Quantities.SampleCount &&
        return "a conditional sample count, and n__set / n is the cloud fraction this predicts"
    set === :all || return "a conditional column, which states how the subgrid distribution is shaped"
    q isa Quantities.Moment || return nothing
    bad = [f for f in Quantities.fields_of(q) if _is_condensate(f)]
    isempty(bad) && return nothing
    return "a subgrid moment of $(join(bad, " and ")), which is a subgrid condensate relation and so " *
           "is predicted rather than read"
end

"""
    admissible_column(col::Symbol) -> Bool

Whether `col` may be read by a feature. See [`refusal_reason`](@ref) for why not.
"""
admissible_column(col::Symbol) = refusal_reason(col) === nothing

# ── A group ─────────────────────────────────────────────────────────────────────

"""
Columns the saturation coordinate is built from.

`ClosureInputs.saturation_coordinate` assembles `sbar`, `sigma_s` and `Q1` from these and a
thermodynamics provider, so a group using any of them reads all of them.
"""
const SATURATION_COLUMNS = (:mean_qt, :mean_thetali, :mean_p,
                            :m2_qt_qt, :m2_qt_thetali, :m2_thetali_thetali)

"""
    FeatureGroup(; name, reads, fn)

One dimensionless group. `fn(row, tp, coord)` is called only when every column in `reads` is present,
so it may index the row directly.

`needs_coord` declares whether `fn` reads the saturation coordinate, and a group that does is skipped
when the row cannot build one. It is declared rather than inferred from `reads`, because reading a
column the coordinate happens to be built from does not imply needing the coordinate: `:rh` and
`:log_p` both read `mean_p` and neither needs it.

`reads` names stored columns and is checked against [`admissible_column`](@ref) at registration, which
is where the grid-mean-versus-subgrid-relation rule is enforced.
"""
struct FeatureGroup{VS <: AbstractVector{<:Symbol}, F}
    name::Symbol
    reads::VS
    needs_coord::Bool
    fn::F
end

FeatureGroup(; name::Symbol, reads, fn::Function, needs_coord::Bool = false) =
    FeatureGroup(name, collect(Symbol.(reads)), needs_coord, fn)

const REGISTRY = Dict{Symbol, FeatureGroup}()

"""
    register_group!(g::FeatureGroup) -> FeatureGroup

Add `g` to the registry, refusing a group that reads a column a feature may not read and naming both
the column and the reason.
"""
function register_group!(g::FeatureGroup)
    for col in g.reads
        why = refusal_reason(col)
        why === nothing || throw(ArgumentError(
            "feature group :$(g.name) reads :$col, which is $why. A feature reads what a host model " *
            "carries; a subgrid condensate relation is the prediction."))
    end
    haskey(REGISTRY, g.name) && throw(ArgumentError("feature group :$(g.name) is already registered"))
    REGISTRY[g.name] = g
    return g
end

"""
    group(name::Symbol) -> FeatureGroup

The registered group `name`, or an error naming the registered alternatives.
"""
function group(name::Symbol)
    haskey(REGISTRY, name) && return REGISTRY[name]
    throw(ArgumentError(
        "feature group :$name is not registered; registered groups are $(join(registered_groups(), ", "))"))
end

registered_groups() = sort!(collect(keys(REGISTRY)))

"Every column the groups of `names` read, deduplicated."
function group_reads(names)
    cols = Symbol[]
    for n in names, c in group(n).reads
        c in cols || push!(cols, c)
    end
    return cols
end

# ── The groups ──────────────────────────────────────────────────────────────────

_sigma_w(row) = sqrt(max(row[:m2_w_w], zero(row[:m2_w_w])))

# Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1: the deficit flux
# linearised in qt and thetali, which is what makes it available from prognosed moments alone.
_flux_ws(row, coord) =
    coord.a_L * (row[:m2_qt_w] - coord.beta * coord.exner * row[:m2_thetali_w])

"""
Groups whose `fn` reads the saturation coordinate.

Declared, not inferred: `:rh` and `:log_p` read columns the coordinate is built from without needing
the coordinate itself.
"""
const COORDINATE_GROUPS = (:Q1, :r_ws, :log_sigmas_over_qsl, :qc_over_sigmas, :delta_eq)

for (name, reads, fn) in (
    (:Q1, SATURATION_COLUMNS,
     (row, tp, coord) -> coord.Q1),

    (:r_ws, (SATURATION_COLUMNS..., :m2_w_w, :m2_qt_w, :m2_thetali_w),
     (row, tp, coord) -> _flux_ws(row, coord) / (_sigma_w(row) * coord.sigma_s)),

    (:w_over_sigmaw, (:mean_w, :m2_w_w),
     (row, tp, coord) -> row[:mean_w] / _sigma_w(row)),

    # e/sigma_w^2 is exactly 3/2 under isotropy, so a departure from it measures anisotropy.
    # A source carrying no horizontal velocity cannot supply this group, which is a missing
    # feature rather than a reason to substitute the isotropic value.
    (:e_over_sigmaw2, (:m2_u_u, :m2_v_v, :m2_w_w),
     (row, tp, coord) -> Schema.tke(row) / row[:m2_w_w]),

    (:log_aspect, (:dz, :extent_x),
     (row, tp, coord) -> log(row[:dz] / row[:extent_x])),

    (:log_z_over_dx, (:z, :extent_x),
     (row, tp, coord) -> log(row[:z] / row[:extent_x])),

    # sigma_s is already dimensionless, so Buckingham Pi does not remove it; dividing by the
    # saturation humidity makes it a relative spread and holds its distribution across climates.
    (:log_sigmas_over_qsl, (SATURATION_COLUMNS...,),
     (row, tp, coord) -> log(coord.sigma_s /
                             ClosureInputs.qsat_liquid(tp, ClosureInputs.liquid_temperature(
                                 tp, row[:mean_thetali], row[:mean_p]), row[:mean_p]))),

    (:rh, (:mean_qt, :mean_thetali, :mean_p),
     (row, tp, coord) -> row[:mean_qt] /
                         ClosureInputs.qsat_liquid(tp, ClosureInputs.liquid_temperature(
                             tp, row[:mean_thetali], row[:mean_p]), row[:mean_p])),

    # the water-over-ice supersaturation at ice saturation: the mixed-phase temperature coordinate
    (:s_iw, (:mean_ta,),
     (row, tp, coord) -> ClosureInputs.eta_liquid_ice(tp, row[:mean_ta]) - 1),

    (:log_p, (:mean_p,),
     (row, tp, coord) -> log(row[:mean_p] / 1.0e5)),

    (:log_dx, (:extent_x,),
     (row, tp, coord) -> log(row[:extent_x] / 1.0e3)),

    (:qc_over_sigmas, (SATURATION_COLUMNS..., :mean_qc),
     (row, tp, coord) -> row[:mean_qc] / coord.sigma_s),

    # how far the cell is from the saturation equilibrium the warm closures assume: the observed
    # condensate less what a Gaussian deficit of this Q1 would hold. Zero when they agree.
    (:delta_eq, (SATURATION_COLUMNS..., :mean_qc),
     (row, tp, coord) -> row[:mean_qc] / coord.sigma_s - Closures.gaussian_cloud(coord.Q1)[2]),

    (:x_liq, (:mean_qc, :mean_ql),
     (row, tp, coord) -> row[:mean_ql] / row[:mean_qc]),

    (:sk_s, (:m2_s_s, :m3_s_s_s),
     (row, tp, coord) -> row[:m3_s_s_s] / row[:m2_s_s]^(3 // 2)),

    (:sk_w, (:m2_w_w, :m3_w_w_w),
     (row, tp, coord) -> row[:m3_w_w_w] / row[:m2_w_w]^(3 // 2)),
)
    register_group!(FeatureGroup(; name = name, reads = reads, fn = fn,
                                 needs_coord = name in COORDINATE_GROUPS))
end

"""
Groups a host prognosing only first and second moments can supply.

`:e_over_sigmaw2` is absent because it needs horizontal velocity variances that most sources do not
carry; add it explicitly where they do.
"""
const PROGNOSTIC_GROUPS = (:Q1, :r_ws, :w_over_sigmaw, :log_aspect, :log_z_over_dx,
                           :log_sigmas_over_qsl, :rh, :s_iw, :log_p, :log_dx,
                           :qc_over_sigmas, :delta_eq, :x_liq)

"Groups needing a third moment, which CLUBB prognoses, SHOC diagnoses, and many hosts carry neither of."
const THIRD_MOMENT_GROUPS = (:sk_s, :sk_w)

# ── A spec, and building the matrix ─────────────────────────────────────────────

"""
    FeatureSpec(groups)

An ordered, duplicate-free list of registered group names. The input width of a model is
`length(spec.groups)`, so a spec is what sizes the first layer rather than a hardcoded number.

There is no tier field: a tier is which groups are listed. [`PROGNOSTIC_GROUPS`](@ref) and
[`THIRD_MOMENT_GROUPS`](@ref) name the two this plan compares.
"""
struct FeatureSpec{VS <: AbstractVector{<:Symbol}}
    groups::VS
    function FeatureSpec(groups)
        gs = collect(Symbol.(groups))
        isempty(gs) && throw(ArgumentError("a feature spec needs at least one group"))
        allunique(gs) || throw(ArgumentError("feature spec repeats a group: $(gs)"))
        foreach(group, gs)
        return new{typeof(gs)}(gs)
    end
end

feature_names(spec::FeatureSpec) = copy(spec.groups)

_needs_coordinate(spec::FeatureSpec) = any(n -> group(n).needs_coord, spec.groups)

"""
    build_features(rows, spec::FeatureSpec, tp, T = Float32) -> (X, observed, names)

`X` is `length(spec.groups) x length(rows)` of eltype `T`, features down the columns, which is the
orientation the model layers take. `observed[i, j]` is false where row `j` lacks a column group `i`
reads, or where the group evaluated to something non-finite; `X` is zero there and carries no
information.

`T` defaults to `Float32`, which is what a network should train in: `Float64` doubles the memory
traffic for no gain in a fit whose inputs are dimensionless and order one. Each group is still
evaluated in the row's own precision and narrowed once at the end, so the saturation coordinate does
not lose digits on the way.

A row missing a column is not an error and is not imputed. The mask is the input the partial-data
machinery reads, and a source that cannot supply a group constrains only the marginal over it.
"""
function build_features(rows, spec::FeatureSpec, tp::ClosureInputs.AbstractThermodynamics,
                        ::Type{T} = Float32) where {T <: AbstractFloat}
    n = length(rows)
    m = length(spec.groups)
    X = zeros(T, m, n)
    observed = falses(m, n)
    groups = [group(g) for g in spec.groups]
    want_coord = _needs_coordinate(spec)

    for (j, row) in enumerate(rows)
        coord = nothing
        if want_coord && all(c -> haskey(row, c), SATURATION_COLUMNS)
            coord = try
                ClosureInputs.saturation_coordinate(row, tp)
            catch err
                err isa ArgumentError ? nothing : rethrow()
            end
        end
        for (i, g) in enumerate(groups)
            all(c -> haskey(row, c), g.reads) || continue
            g.needs_coord && coord === nothing && continue
            # the group is evaluated in the row's own precision and narrowed once, so a Float32
            # training matrix does not make the thermodynamics run in Float32 too
            v = g.fn(row, tp, coord)
            isfinite(v) || continue
            X[i, j] = T(v)
            observed[i, j] = true
        end
    end
    return (X, observed, feature_names(spec))
end

end # module
