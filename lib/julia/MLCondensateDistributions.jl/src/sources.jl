"""
The source interface. A source presents some dataset through the core vocabulary and nothing more.

Two flavours, both first class:

  * a **field source** yields gridded arrays, which the reduction engine reduces;
  * a **table source** yields rows that are already reduced.

A source declares which canonical fields it can supply. A field it cannot supply is absent — requesting
one is an error raised before any input is read, never a substituted or defaulted value.
"""
module Sources

using ..Vocabulary: Vocabulary
using ..Grids: Grids, Grid

export AbstractSource, AbstractFieldSource, AbstractTableSource
export source_id, cases, grid, available_fields, load_slab!, read_table
export register!, registered_sources, source, SLAB_ALL
export validate_fields, Slab

abstract type AbstractSource end
abstract type AbstractFieldSource <: AbstractSource end
abstract type AbstractTableSource <: AbstractSource end

"""
    source_id(s::AbstractSource) -> Symbol

Stable short identifier, written into the `source` column of every row.
"""
source_id(s::AbstractSource) = throw(MethodError(source_id, (s,)))

"""
    cases(s::AbstractSource; filters...) -> Vector

The case keys `s` can serve. A case key is whatever identifies one unit of the dataset; it must render
to a stable string through [`case_string`](@ref).
"""
cases(s::AbstractSource; kwargs...) = throw(MethodError(cases, (s,)))

"""
    case_string(s::AbstractSource, case) -> String

Canonical rendering of a case key, used as the `case` column and in stored paths.
"""
case_string(s::AbstractSource, case) = string(case)

"""
    grid(s::AbstractFieldSource, case) -> Grid

Axes of `case`, in the order this source's arrays are indexed.
"""
grid(s::AbstractFieldSource, case) = throw(MethodError(grid, (s, case)))

"""
    available_fields(s::AbstractSource, case) -> Vector{Symbol}

Canonical field names `s` can supply for `case`. Every name must be registered in `Vocabulary`.
"""
available_fields(s::AbstractSource, case) = throw(MethodError(available_fields, (s, case)))

"""
    Slab(ranges)

The portion of a case to read: one index range per axis of the grid, in grid order.
"""
struct Slab{N}
    ranges::NTuple{N,UnitRange{Int}}
    Slab(ranges::NTuple{N,AbstractUnitRange}) where {N} = new{N}(map(UnitRange{Int}, ranges))
end
Slab(ranges::AbstractUnitRange...) = Slab(ranges)
Slab(ranges::AbstractVector{<:AbstractUnitRange}) = Slab(Tuple(ranges))

"Every sample of a case."
SLAB_ALL(g::Grid) = Slab(map(a -> 1:a.length, g.axes))

Base.size(s::Slab) = map(length, s.ranges)

"""
    load_slab!(dest::NamedTuple, s::AbstractFieldSource, case, slab::Slab) -> Nothing

Fill `dest` with `slab` of `case`, in canonical names and canonical units. `dest` holds one array per
requested field, each already sized `size(slab)`.

Writing into caller-owned buffers is the contract, not an optimisation: it is what keeps a lazy,
possibly remote array from being handed downstream and reduced element by element.
"""
load_slab!(dest::NamedTuple, s::AbstractFieldSource, case, slab::Slab) =
    throw(MethodError(load_slab!, (dest, s, case, slab)))

"""
    read_table(s::AbstractTableSource, case) -> Any

Rows of `case`, already reduced, with the column grammar of `Schema`.
"""
read_table(s::AbstractTableSource, case) = throw(MethodError(read_table, (s, case)))

"""
    supplied_quantities(s::AbstractTableSource, case) -> Vector

Quantities a table source can supply. A quantity absent from this list is absent from the table.
"""
supplied_quantities(s::AbstractTableSource, case) = throw(MethodError(supplied_quantities, (s, case)))

const REGISTRY = Dict{Symbol,AbstractSource}()

"""
    register!(s::AbstractSource) -> AbstractSource

Make `s` findable by its id. A source package calls this from its `__init__`, so importing the package
is the discovery event and the core needs no knowledge of which sources exist.
"""
function register!(s::AbstractSource)
    id = source_id(s)
    if haskey(REGISTRY, id) && typeof(REGISTRY[id]) !== typeof(s)
        throw(ArgumentError("source :$id is already registered as $(typeof(REGISTRY[id]))"))
    end
    REGISTRY[id] = s
    return s
end

registered_sources() = sort!(collect(keys(REGISTRY)))

function source(id::Symbol)
    haskey(REGISTRY, id) && return REGISTRY[id]
    throw(ArgumentError("no source registered as :$id; registered sources are $(registered_sources()). " *
                        "Import the package that provides it."))
end

"""
    validate_fields(s::AbstractSource, case, requested) -> Vector{Symbol}

Check every requested field is registered and available, and return them. Raised before any input is
read, so a request that cannot be served fails at the request rather than deep inside a read.
"""
function validate_fields(s::AbstractSource, case, requested)
    foreach(Vocabulary.field, requested)
    have = available_fields(s, case)
    missing_fields = [f for f in requested if !(f in have)]
    isempty(missing_fields) || throw(ArgumentError(
        "source :$(source_id(s)) cannot supply $(join(missing_fields, ", ")) for case $(case_string(s, case)); " *
        "it supplies $(join(sort(have), ", "))"))
    return collect(requested)
end

end # module
