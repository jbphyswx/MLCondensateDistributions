"""
The geometry of a source's samples: which axes exist, what role each plays, how they are spaced.

A grid names axis *roles* rather than assuming a rank, so a 2-D curtain and a 4-D large-eddy simulation
are the same object with a different set of roles present.

Spacing is `BlockwiseStatisticalReductions.AxisSpacing`, re-exported here. A grid therefore needs no
translation to be reduced, and physical window bounds are the reduction engine's own.
"""
module Grids

using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR

export Axis, Grid, AXIS_ROLES
export roles, axis, hasrole, rank, spacing_of, extent_of, mean_step, slice

"""
Roles an axis may play.

`:track` is a horizontal path with no separable `x` and `y` — a flight leg or a satellite ground track.
A source has either `(:x, :y)` or `:track`, never both.
"""
const AXIS_ROLES = (:x, :y, :z, :time, :track)

_check_cells(::BSR.Regular, ::Symbol, ::Int) = nothing
_check_cells(s::BSR.Edges, role::Symbol, len::Int) =
    length(s.edges) == len + 1 || throw(DimensionMismatch(
        "axis :$role has $len samples but its $(length(s.edges)) edges describe $(length(s.edges) - 1) cells"))

"""
    Axis(role, length, spacing; periodic = false, staggered = false)

One axis, of `length` samples spaced by an [`AxisSpacing`](@ref). `staggered` marks an axis whose samples
sit on cell faces rather than centres, which a consumer must interpolate before combining with a centred
field.
"""
struct Axis{S<:BSR.AxisSpacing}
    role::Symbol
    length::Int
    spacing::S
    periodic::Bool
    staggered::Bool
    function Axis(role::Symbol, len::Integer, spacing::S;
                  periodic::Bool = false, staggered::Bool = false) where {S<:BSR.AxisSpacing}
        role in AXIS_ROLES || throw(ArgumentError("axis role :$role is not one of $(AXIS_ROLES)"))
        len >= 1 || throw(ArgumentError("axis :$role needs at least one sample, got $len"))
        _check_cells(spacing, role, Int(len))
        return new{S}(role, Int(len), spacing, periodic, staggered)
    end
end

"Mean physical width of one cell, which is what a size in physical units resolves through."
mean_step(a::Axis) = BSR.mean_step(a.spacing, a.length)

"Total physical extent of an axis, in the axis' own units."
extent_of(a::Axis{<:BSR.Regular}) = a.spacing.step * a.length
extent_of(a::Axis{<:BSR.Edges}) = (e = a.spacing.edges; e[end] - e[1])

"""
    extent_of(spacing, range) -> Real

Physical extent of the cells `range` covers. Exact for both spacings, so every window of equal length
on a [`BSR.Regular`](@ref) axis reports one identical extent.
"""
extent_of(s::BSR.Regular, r::AbstractUnitRange) = length(r) * s.step
extent_of(s::BSR.Edges, r::AbstractUnitRange) = s.edges[last(r) + 1] - s.edges[first(r)]

"""
    slice(spacing, range) -> AxisSpacing

The spacing of the sub-axis `range` covers. A reduction over a slab needs the spacing of that slab: an
[`Edges`](@ref) list holds one more entry than the axis is long, and a [`Regular`](@ref) axis' first
edge moves.
"""
slice(s::BSR.Regular, r::AbstractUnitRange) = BSR.Regular(s.step; first = s.first + (first(r) - 1) * s.step)
slice(s::BSR.Edges, r::AbstractUnitRange) = BSR.Edges(view(s.edges, first(r):(last(r) + 1)))

"""
    Grid(axes::Axis...)

The axes of one case, in the order a source's arrays are indexed. Roles must be unique, and `:track`
cannot coexist with `:x` or `:y`.
"""
struct Grid{Ax<:Tuple{Vararg{Axis}}}
    axes::Ax
    function Grid(axes::Axis...)
        rs = map(a -> a.role, axes)
        allunique(rs) || throw(ArgumentError("grid has a repeated axis role in $rs"))
        if :track in rs && (:x in rs || :y in rs)
            throw(ArgumentError("grid mixes :track with :x/:y; a source has one horizontal parameterisation"))
        end
        return new{typeof(axes)}(axes)
    end
end

roles(g::Grid) = map(a -> a.role, g.axes)
rank(g::Grid) = length(g.axes)
hasrole(g::Grid, role::Symbol) = role in roles(g)
Base.size(g::Grid) = map(a -> a.length, g.axes)

_find(::Tuple{}, ::Symbol) = nothing
_find(axes::Tuple, role::Symbol) =
    first(axes).role === role ? first(axes) : _find(Base.tail(axes), role)

"""
    axis(g::Grid, role::Symbol) -> Axis

The axis playing `role`, or an error naming the roles this grid does have.
"""
function axis(g::Grid, role::Symbol)
    a = _find(g.axes, role)
    a === nothing && throw(ArgumentError("grid has no :$role axis; its roles are $(roles(g))"))
    return a
end

spacing_of(g::Grid, role::Symbol) = axis(g, role).spacing

"""
    slice(g::Grid, ranges) -> Grid

The grid of the sub-block `ranges` covers, one range per axis in grid order. Coordinates keep their
absolute position, and an axis is periodic only while the block still spans it.
"""
function slice(g::Grid, ranges::Tuple)
    length(ranges) == rank(g) || throw(DimensionMismatch(
        "$(length(ranges)) ranges for a grid of $(rank(g)) axes"))
    return Grid(map(g.axes, ranges) do a, r
        Axis(a.role, length(r), slice(a.spacing, r);
             periodic = a.periodic && length(r) == a.length, staggered = a.staggered)
    end...)
end

end # module
