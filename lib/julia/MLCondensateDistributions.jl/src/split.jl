"""
Dividing a table into training and test parts, one whole case at a time.

For one case, the row at a 6 km window and the rows at 200 m windows over the same height and timestep
describe the same air, averaged over different areas. Splitting rows individually would therefore put
the same air in both parts and score the model on air it was trained on. Every split here keys on
`(source, case)`, so a case goes to one part entire.

A case's part is decided from its own name, so it does not move when other cases are added later.
"""
module Split

using SHA: SHA

export SplitSpec, assign_split, case_key

"Columns identifying the case a row belongs to."
const CASE_KEY_COLUMNS = (:source, :case)

"""
    case_key(row) -> String

The case a row belongs to.
"""
function case_key(row)
    parts = String[]
    for c in CASE_KEY_COLUMNS
        haskey(row, c) || throw(ArgumentError(
            "row carries no :$c, so it cannot be split by case; request the geometry block"))
        push!(parts, string(row[c]))
    end
    return join(parts, "\x1f")
end

"""
    SplitSpec(parts...)

Named parts and the fraction of cases each takes, as in `SplitSpec(:train => 0.8, :test => 0.2)`.
Fractions must be positive and sum to one.
"""
struct SplitSpec{VS <: AbstractVector{<:Symbol}, VT <: AbstractVector{<:Real}}
    names::VS
    edges::VT
    function SplitSpec(parts::Pair{Symbol,<:Real}...)
        isempty(parts) && throw(ArgumentError("a split needs at least one part"))
        names = [first(p) for p in parts]
        allunique(names) || throw(ArgumentError("split repeats a part name: $names"))
        fracs = [last(p) for p in parts]
        all(>(0), fracs) || throw(ArgumentError("every split fraction must be positive, got $fracs"))
        total = sum(fracs)
        # the caller's precision is carried, so the tolerance is theirs too
        isapprox(total, one(total); atol = sqrt(eps(float(typeof(total))))) || throw(ArgumentError(
            "split fractions must sum to one, got $total from $fracs"))
        edges = cumsum(fracs)
        return new{typeof(names), typeof(edges)}(names, edges)
    end
end

"""
    assign_split(rows, spec::SplitSpec) -> Vector{Symbol}

One part per row, decided by the row's case, so that no case spans two parts.

The part comes from a SHA-256 digest of the case's own name scaled into `[0, 1)`, which means it
depends on that name and nothing else: adding cases later, or reading the rows in a different order,
leaves every existing case where it was.
"""
function assign_split(rows, spec::SplitSpec)
    cache = Dict{String,Symbol}()
    labels = Vector{Symbol}(undef, length(rows))
    for (j, row) in enumerate(rows)
        k = case_key(row)
        labels[j] = get!(cache, k) do
            f = _fraction(k)
            i = findfirst(>(f), spec.edges)
            i === nothing ? spec.names[end] : spec.names[i]
        end
    end
    return labels
end

"A value in `[0, 1)` from the digest of `key`. The top 53 bits scale exactly and never reach one."
function _fraction(key::AbstractString)
    d = SHA.sha256(key)
    u = zero(UInt64)
    for i in 1:8
        u = (u << 8) | UInt64(d[i])
    end
    return Float64(u >> 11) * 2.0^-53
end

end # module
