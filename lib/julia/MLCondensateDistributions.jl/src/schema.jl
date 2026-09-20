"""
The projection between typed quantities and stored column names, and the accessors for everything that
is a pure function of a stored row.

Column grammar, with fields in the quantity's own sorted order:

| quantity | column |
|---|---|
| `SampleCount()` | `n` |
| `Mean(:qt)` | `mean_qt` |
| `Moment(:qt, :qt)` | `m2_qt_qt` |
| `Moment(:thetali, :w, :w)` | `m3_thetali_w_w` |
| `Extremum(:w, :max)` | `max_w` |

A sample set other than `:all` appends `__<set>`. Field and set names carry no underscore, so a double
underscore can only be the set separator and a single one can only separate factors.
"""
module Schema

using ..Quantities: Quantities, AbstractQuantity, SampleCount, Mean, Moment, Extremum
using ..Conditions: Conditions, SampleSet

export column_name, parse_column, quantity_columns
export variance, covariance, standard_deviation, skewness, correlation, tke, sample_fraction
export SCHEMA_VERSION, MOMENT_CONVENTION, GEOMETRY_COLUMNS, COLUMN_KEY_COLUMNS, column_key

"Bumped whenever the stored column grammar or the geometry block changes."
const SCHEMA_VERSION = "mlcd-tabular-1"

"Central moments are population moments: divided by the sample count, not by count minus one."
const MOMENT_CONVENTION = "population"

"""
Fixed non-moment columns of every row, in order.

`z` and `dz` are the measured centre and thickness of the coarse layer, read from the window's true cell
bounds rather than from the nominal requested size — on a stretched axis a size in physical units
resolves through the mean spacing, so the realised thickness varies with height.

`extent_*` and `native_d*` carry one entry per horizontal axis role. A source parameterised by `:track`
leaves the `x`/`y` entries empty and vice versa; an inapplicable column is empty, never filled in.

`column_*` and `window_index` say which rows belong to one vertical column, which the row set is
otherwise unordered with respect to. See [`COLUMN_KEY_COLUMNS`](@ref).
"""
const GEOMETRY_COLUMNS = (
    :source, :case, :time_start, :time_end,
    :z, :dz,
    :extent_x, :extent_y, :extent_track,
    :column_x, :column_y, :column_track, :window_index,
    :native_dx, :native_dy, :native_dz, :native_dtrack,
    :n, :lat, :lon,
)

"""
Columns whose equality marks two rows as levels of one vertical column.

`column_x`, `column_y` and `column_track` hold the horizontal centre of the column a row belongs to,
absolute in the source's own coordinates, so the key is the same whether a case was reduced whole or a
slab at a time — [`Grids.slice`](@ref) keeps coordinates at their absolute position. `window_index` is
the ordinal of the resolved window, which separates two windows that share a horizontal footprint and
aggregate different numbers of levels.

These are grouping labels and nothing else. Horizontal position carries no physical meaning here: a
closure is horizontally translation-invariant, which is why the older tabular layout dropped `x_idx`
and `y_idx` altogether. They exist so a column-structured model can reassemble a column after a write
and read, and the training feature set refuses them for the same reason it refuses `source` and `case`.
"""
const COLUMN_KEY_COLUMNS = (:source, :case, :time_start, :time_end,
                            :column_x, :column_y, :column_track, :window_index)

_suffix(set::Symbol) = set === :all ? "" : "__" * String(set)

"""
    column_name(q::AbstractQuantity, set::Symbol = :all) -> Symbol

The stored column for `q` over sample set `set`.
"""
column_name(q::AbstractQuantity, set::Symbol = :all) = Symbol(_stem(q), _suffix(set))
column_name(q::AbstractQuantity, set::SampleSet) = column_name(q, set.name)

_stem(::SampleCount) = "n"
_stem(q::Mean) = string("mean_", q.field)
_stem(q::Moment{N}) where {N} = string("m", N, "_", join(q.fields, "_"))
_stem(q::Extremum) = string(q.which, "_", q.field)

"""
    parse_column(name) -> (quantity, set)

Inverse of [`column_name`](@ref). Throws when `name` is not a quantity column.
"""
parse_column(name::Symbol) = parse_column(String(name))
function parse_column(name::AbstractString)
    parts = split(name, "__")
    length(parts) <= 2 || throw(ArgumentError("column \"$name\" has more than one sample-set separator"))
    set = length(parts) == 2 ? Symbol(parts[2]) : :all
    isempty(parts[1]) && throw(ArgumentError("column \"$name\" has an empty quantity part"))
    length(parts) == 2 && isempty(parts[2]) &&
        throw(ArgumentError("column \"$name\" has an empty sample-set name"))
    return (_parse_stem(String(parts[1]), name), set)
end

function _parse_stem(stem::String, whole::AbstractString)
    tokens = split(stem, "_")
    head = tokens[1]
    rest = Symbol.(tokens[2:end])
    head == "n" && isempty(rest) && return SampleCount()
    if head == "mean"
        length(rest) == 1 || throw(ArgumentError("column \"$whole\" names a mean of $(length(rest)) fields"))
        return Mean(rest[1])
    end
    if head in ("min", "max")
        length(rest) == 1 || throw(ArgumentError("column \"$whole\" names an extremum of $(length(rest)) fields"))
        return Extremum(rest[1], Symbol(head))
    end
    m = match(r"^m(\d+)$", head)
    if m !== nothing
        n = parse(Int, m.captures[1])
        length(rest) == n || throw(ArgumentError(
            "column \"$whole\" declares order $n but names $(length(rest)) factors"))
        return Moment(Tuple(rest))
    end
    throw(ArgumentError("column \"$whole\" does not name a quantity"))
end

"""
    quantity_columns(quantities, sets) -> Vector{Symbol}

Every column the cross product of `quantities` and `sets` produces, deduplicated, in request order.
"""
function quantity_columns(quantities, sets)
    cols = Symbol[]
    for set in sets, q in quantities
        c = column_name(q, set isa SampleSet ? set.name : set)
        c in cols || push!(cols, c)
    end
    return cols
end

_get(row, col::Symbol) = haskey(row, col) ? row[col] :
    throw(ArgumentError("row has no column :$col; request the quantity that produces it"))

"`variance(row, v; set)` — the second central moment of `v`, which is the stored `m2_v_v`."
variance(row, v::Symbol; set::Symbol = :all) = _get(row, column_name(Quantities.Variance(v), set))

"`covariance(row, a, b; set)` — the stored `m2_a_b`."
covariance(row, a::Symbol, b::Symbol; set::Symbol = :all) =
    _get(row, column_name(Quantities.Covariance(a, b), set))

standard_deviation(row, v::Symbol; set::Symbol = :all) = sqrt(variance(row, v; set = set))

"`skewness(row, v; set)` — `m3_v_v_v / m2_v_v^(3/2)`."
function skewness(row, v::Symbol; set::Symbol = :all)
    m2 = variance(row, v; set = set)
    m3 = _get(row, column_name(Moment(v, v, v), set))
    return m3 / m2^(3 // 2)
end

"`correlation(row, a, b; set)` — `m2_a_b / sqrt(m2_a_a * m2_b_b)`."
function correlation(row, a::Symbol, b::Symbol; set::Symbol = :all)
    return covariance(row, a, b; set = set) /
           sqrt(variance(row, a; set = set) * variance(row, b; set = set))
end

"`tke(row; set)` — half the trace of the velocity covariance, from `m2_u_u`, `m2_v_v` and `m2_w_w`."
tke(row; set::Symbol = :all) =
    (variance(row, :u; set = set) + variance(row, :v; set = set) + variance(row, :w; set = set)) / 2

"""
    sample_fraction(row, set) -> Real

Fraction of the window's samples in `set`, that is `n__<set> / n`. Cloud fraction is this with the
sample set that defines cloud.
"""
sample_fraction(row, set::Symbol) =
    _get(row, column_name(SampleCount(), set)) / _get(row, column_name(SampleCount(), :all))
sample_fraction(row, set::SampleSet) = sample_fraction(row, set.name)

"""
    column_key(row) -> Tuple

The value of every [`COLUMN_KEY_COLUMNS`](@ref) entry the row carries, in that order. Two rows are
levels of one vertical column exactly when their keys are equal, so grouping a table by this is how a
column-structured model assembles its input sequence.
"""
column_key(row) = Tuple(row[c] for c in COLUMN_KEY_COLUMNS if haskey(row, c))

end # module
