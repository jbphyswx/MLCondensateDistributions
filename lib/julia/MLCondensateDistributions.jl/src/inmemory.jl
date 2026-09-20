"""
A source over arrays the caller already holds.

This is how the core takes in-memory data: build one of these around a `NamedTuple` of arrays and the
reduction engine treats it like any other source. A dataset-specific source package exists to *produce*
such arrays from files; nothing in the core needs to know where they came from.
"""
module InMemory

using ..Grids: Grids, Grid
using ..Sources: Sources, AbstractFieldSource, Slab
using ..Vocabulary: Vocabulary

export InMemorySource

"""
    InMemorySource(id, grid, fields; case = "inmemory")

`fields` maps canonical field names to arrays, each of shape `size(grid)`.
"""
struct InMemorySource{F<:NamedTuple} <: AbstractFieldSource
    id::Symbol
    grid::Grid
    fields::F
    case::String
    function InMemorySource(id::Symbol, grid::Grid, fields::NamedTuple; case::AbstractString = "inmemory")
        expected = size(grid)
        for name in keys(fields)
            Vocabulary.field(name)
            arr = fields[name]
            size(arr) == expected || throw(DimensionMismatch(
                "field :$name has size $(size(arr)) but the grid is $expected"))
        end
        return new{typeof(fields)}(id, grid, fields, String(case))
    end
end

Sources.source_id(s::InMemorySource) = s.id
Sources.cases(s::InMemorySource; kwargs...) = [s.case]
Sources.case_string(::InMemorySource, case) = String(case)
Sources.grid(s::InMemorySource, case) = s.grid
Sources.available_fields(s::InMemorySource, case) = collect(keys(s.fields))

function Sources.load_slab!(dest::NamedTuple, s::InMemorySource, case, slab::Slab)
    length(slab.ranges) == Grids.rank(s.grid) || throw(DimensionMismatch(
        "slab covers $(length(slab.ranges)) axes but the grid has $(Grids.rank(s.grid))"))
    for (name, out) in pairs(dest)
        haskey(s.fields, name) || throw(ArgumentError(
            "source :$(s.id) has no field :$name; it has $(join(sort(collect(keys(s.fields))), ", "))"))
        src = s.fields[name]
        view_src = view(src, slab.ranges...)
        size(out) == size(view_src) || throw(DimensionMismatch(
            "destination for :$name is $(size(out)) but the slab is $(size(view_src))"))
        copyto!(out, view_src)
    end
    return nothing
end

end # module
