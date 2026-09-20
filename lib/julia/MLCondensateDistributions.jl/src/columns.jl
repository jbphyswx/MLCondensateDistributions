"""
Assembling a table of rows into vertical columns.

Anything columnwise — a transformer over levels, a convolution, a per-column constraint — needs the
levels of one column gathered in height order, and a table of rows is not that. This module is the seam
between the two, and it is the only place that knows a column is a sequence.

It names no feature, target, architecture or source: which quantities are read is the caller's specs,
and which rows belong to one column is [`Schema.column_key`](@ref).

Columns are ragged — a case screened to its cloudy span gives different heights in different places — so
every assembly carries a level mask, and nothing downstream may assume a rectangular block.
"""
module Columns

using ..Features: Features
using ..Schema: Schema
using ..Targets: Targets

export ColumnIndex, column_index, assemble, n_columns, max_levels
export previous_level, with_previous_level

"""
    ColumnIndex(keys, rows, order)

Which rows form each column, in height order.

`keys[c]` identifies column `c`, `rows[c]` are its row numbers sorted by `z`, and `order` is the
level count of the longest column.
"""
struct ColumnIndex{K, VK <: AbstractVector{K}, VR <: AbstractVector{<:AbstractVector{<:Integer}}}
    keys::VK
    rows::VR
    order::Int
end

n_columns(ix::ColumnIndex) = length(ix.keys)
max_levels(ix::ColumnIndex) = ix.order

"""
    column_index(rows; height = :z) -> ColumnIndex

Group rows into columns and sort each by height.

Rows are one column exactly when [`Schema.column_key`](@ref) matches, which is what the geometry block
exists to make possible. Order within a column is by `height` ascending, so level 1 is the lowest
retained level of that column rather than whichever row happened to be written first.
"""
function column_index(rows; height::Symbol = :z)
    isempty(rows) && throw(ArgumentError("no rows to assemble into columns"))
    groups = Dict{Any,Vector{Int}}()
    keys_seen = Any[]
    for (j, row) in enumerate(rows)
        haskey(row, height) || throw(ArgumentError(
            "row $j carries no :$height, so its level cannot be placed in a column"))
        k = Schema.column_key(row)
        if haskey(groups, k)
            push!(groups[k], j)
        else
            groups[k] = [j]
            push!(keys_seen, k)
        end
    end
    ordered = [sort(groups[k]; by = j -> rows[j][height]) for k in keys_seen]
    return ColumnIndex(keys_seen, ordered, maximum(length, ordered))
end

"""
    assemble(rows, ix, fspec, tspec, tp; T = Float32) -> NamedTuple

Columns as dense arrays, with the masks saying which entries are real.

Returns `features` of size `groups x levels x columns`, `targets` of `targets x levels x columns`,
`observed` and `valid` of the same shapes, `level` marking which `(level, column)` slots hold a row at
all, and `counts` of `levels x columns`.

Shorter columns are padded and masked rather than dropped or interpolated: a column screened to its
cloudy span is not a broken column, and inventing levels to square the block would feed a model rows
that were never reduced.
"""
function assemble(rows, ix::ColumnIndex, fspec::Features.FeatureSpec, tspec::Targets.TargetSpec, tp;
                  T::Type = Float32)
    X, observed, _ = Features.build_features(rows, fspec, tp, T)
    Y, valid, counts = Targets.build_targets(rows, tspec, tp, T)

    nf, nt = size(X, 1), size(Y, 1)
    nl, nc = max_levels(ix), n_columns(ix)
    features = zeros(T, nf, nl, nc)
    targets = zeros(T, nt, nl, nc)
    feature_mask = falses(nf, nl, nc)
    target_mask = falses(nt, nl, nc)
    level = falses(nl, nc)
    sample_counts = zeros(eltype(counts), nl, nc)

    for (c, members) in enumerate(ix.rows), (l, j) in enumerate(members)
        features[:, l, c] .= view(X, :, j)
        targets[:, l, c] .= view(Y, :, j)
        feature_mask[:, l, c] .= view(observed, :, j)
        target_mask[:, l, c] .= view(valid, :, j)
        sample_counts[l, c] = counts[j]
        level[l, c] = true
    end

    return (features = features, targets = targets, observed = feature_mask, valid = target_mask,
            level = level, counts = sample_counts, keys = ix.keys)
end

"""
    assemble(rows, fspec, tspec, tp; height = :z, T = Float32)

Index and assemble in one call, for a caller with no use for the index itself.
"""
assemble(rows, fspec::Features.FeatureSpec, tspec::Targets.TargetSpec, tp;
         height::Symbol = :z, T::Type = Float32) =
    assemble(rows, column_index(rows; height = height), fspec, tspec, tp; T = T)

"""
    previous_level(targets; boundary = zero) -> Array

The subgrid state of the level below each level, for a model whose input includes it.

`targets` is `targets x levels x columns` and the result is the same size, holding `targets[:, k-1, :]`
at level `k` and `boundary` at level 1 — the column's lower boundary condition, which has no level
below it to read.

This is what makes `(A, B[1..k-1]) -> B[k]` expressible: during training the true states are shifted in
and every level is fitted in one pass, and at run time the same array is filled from the model's own
predictions instead.
"""
function previous_level(targets::AbstractArray{T,3}; boundary = zero(T)) where {T}
    nlevels = size(targets, 2)
    below = similar(targets)
    below[:, 1, :] .= boundary
    nlevels > 1 && (below[:, 2:end, :] .= view(targets, :, 1:(nlevels - 1), :))
    return below
end

"""
    with_previous_level(features, targets; boundary = zero) -> Array

`features` with each level's token extended by the level below's subgrid state.

The token at level `k` becomes `[A[k]; B[k-1]]`, which is the input a conditioned autoregressive model
reads. Under causal attention a level reaches every earlier token, so the whole history `B[1..k-1]` is
available through attention rather than by stacking it into the token.
"""
function with_previous_level(features::AbstractArray{T,3}, targets::AbstractArray{<:Any,3};
                             boundary = zero(T)) where {T}
    size(features)[2:3] == size(targets)[2:3] || throw(DimensionMismatch(
        "features span $(size(features)[2:3]) levels and columns but targets span " *
        "$(size(targets)[2:3])"))
    return vcat(features, T.(previous_level(targets; boundary = boundary)))
end

end # module
