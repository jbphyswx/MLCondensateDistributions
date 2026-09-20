"""
The reduction engine: a request over a source becomes windowed statistics, computed by
BlockwiseStatisticalReductions.

There is one statistics path. Conditioning is a mask over the input, not a second pass and not a
pre-filter, so a conditional moment costs the same planned traversal as an unconditional one.
"""
module Reduce

using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using ComputationalBackends: ComputationalBackends as CB

using ..Conditions: Conditions, AbstractCondition, Everything, Predicate, AllOf, AnyOf, Negate,
    SampleSet, ALL_SET
using ..Grids: Grids, Grid
using ..Quantities: Quantities, AbstractQuantity, SampleCount, Mean, Moment, Extremum
using ..Schema: Schema
using ..Sources: Sources
using ..Vocabulary: Vocabulary
using DataFrames: DataFrames

export ReductionRequest, Derivation, bsr_translation, request_fields, source_fields,
    statistic_fields
export window_sizes, reduce_fields, reduce_case, apply_mask!, row_count

"""
    Derivation(; produces, reads, fn)

Fields computed from a slab before it is reduced.

`fn(fields::NamedTuple) -> NamedTuple` receives the fields named in `reads` and returns those named in
`produces`. Both lists are declared rather than inferred, so a request knows which fields to ask the
source for and which it will make itself, and it can say so before any input is read.

This is how the saturation deficit becomes reducible. A third moment of a linear combination of `qt`
and `thetali` needs mixed cross-moments, which the reduction engine cannot request; deriving `s`
per grid point first turns that into a single-field third moment, which it can.
"""
struct Derivation{F}
    produces::Vector{Symbol}
    reads::Vector{Symbol}
    fn::F
    function Derivation(; produces, reads, fn)
        isempty(produces) && throw(ArgumentError("a derivation must produce at least one field"))
        foreach(Vocabulary.field, produces)
        foreach(Vocabulary.field, reads)
        overlap = intersect(produces, reads)
        isempty(overlap) ||
            throw(ArgumentError("a derivation cannot both read and produce $(join(overlap, ", "))"))
        return new{typeof(fn)}(collect(Symbol, produces), collect(Symbol, reads), fn)
    end
end

"""
    ReductionRequest(; quantities, sample_sets = [], horizontal_extents, vertical_extent, ...)

What to compute, over which windows, for which sample sets.

`horizontal_extents` and `vertical_extent` are physical, in the axis' own units; they resolve to cell
counts against the source grid. The `:all` sample set is always computed and need not be listed.

`accumulate_in` and `shift` are numerics contracts, not tuning knobs. A masked `Float32` field loses
BSR's automatic shifted accumulation, because the shift is sampled from the input and any non-finite
sample forces it to zero, so an explicit shift per field is required whenever a mask is in play.
"""
struct ReductionRequest
    quantities::Vector{AbstractQuantity}
    sample_sets::Vector{SampleSet}
    horizontal_extents::Vector{Float64}
    vertical_extent::Union{Nothing,Float64}
    placement::BSR.Placement
    edge::BSR.EdgePolicy
    accumulate_in::Type
    shift::Dict{Symbol,Float64}
    backend::CB.AbstractExecutionBackend
    derivations::Vector{Derivation}
    function ReductionRequest(;
            quantities::AbstractVector{<:AbstractQuantity},
            sample_sets::AbstractVector{<:SampleSet} = SampleSet[],
            horizontal_extents::AbstractVector{<:Real},
            vertical_extent::Union{Nothing,Real} = nothing,
            placement::BSR.Placement = BSR.Tiled(),
            edge::BSR.EdgePolicy = BSR.Truncate(),
            accumulate_in::Type = Float64,
            shift::AbstractDict{Symbol,<:Real} = Dict{Symbol,Float64}(),
            backend::CB.AbstractExecutionBackend = CB.AutoBackend(),
            derivations::AbstractVector{<:Derivation} = Derivation[])
        isempty(quantities) && throw(ArgumentError("a reduction request needs at least one quantity"))
        isempty(horizontal_extents) && throw(ArgumentError("a reduction request needs at least one horizontal extent"))
        all(>(0), horizontal_extents) || throw(ArgumentError("horizontal extents must be positive"))
        vertical_extent === nothing || vertical_extent > 0 ||
            throw(ArgumentError("the vertical extent must be positive"))
        sets = SampleSet[ALL_SET]
        for s in sample_sets
            s.name === :all && continue
            any(x -> x.name === s.name, sets) &&
                throw(ArgumentError("sample set :$(s.name) is requested twice"))
            push!(sets, s)
        end
        # every quantity must be expressible before any input is read
        foreach(bsr_stat, quantities)
        qs = any(q -> q isa SampleCount, quantities) ? collect(quantities) :
             vcat(AbstractQuantity[SampleCount()], collect(quantities))
        if accumulate_in <: Union{Float16,Float32} && length(sets) > 1 && isempty(shift)
            throw(ArgumentError(
                "accumulating in $accumulate_in with a conditional sample set needs an explicit `shift` " *
                "per field: masking writes NaN into the input, and the automatic shift is sampled from " *
                "that input and falls back to zero on a non-finite sample, which loses the conditioning " *
                "that keeps a large-offset field accurate. Pass `shift` or accumulate in Float64."))
        end
        derived = reduce(vcat, (d.produces for d in derivations); init = Symbol[])
        length(unique(derived)) == length(derived) ||
            throw(ArgumentError("two derivations produce the same field"))
        return new(
            qs, sets, collect(Float64, horizontal_extents),
            vertical_extent === nothing ? nothing : Float64(vertical_extent),
            placement, edge, accumulate_in,
            Dict{Symbol,Float64}(k => Float64(v) for (k, v) in shift), backend,
            collect(Derivation, derivations))
    end
end

"""
    request_fields(r::ReductionRequest) -> Vector{Symbol}

Every field the request needs available: the quantities' fields and the sample sets' condition fields.
"""
function request_fields(r::ReductionRequest)
    fs = Symbol[]
    for q in r.quantities, f in Quantities.fields_of(q)
        f in fs || push!(fs, f)
    end
    for s in r.sample_sets, f in Conditions.condition_fields(s)
        f in fs || push!(fs, f)
    end
    return fs
end

"""
    statistic_fields(r::ReductionRequest) -> Vector{Symbol}

Fields the statistics bind, in binding order. These and only these are handed to the reduction engine;
a condition's fields are used to build the mask and are not reduced.
"""
function statistic_fields(r::ReductionRequest)
    fs = Symbol[]
    for q in r.quantities, f in Quantities.fields_of(q)
        f in fs || push!(fs, f)
    end
    return fs
end

"Fields a derivation produces."
derived_fields(r::ReductionRequest) = reduce(vcat, (d.produces for d in r.derivations); init = Symbol[])

"""
    source_fields(r::ReductionRequest) -> Vector{Symbol}

Fields the source must supply: everything the request needs that no derivation produces, plus
everything the derivations read.
"""
function source_fields(r::ReductionRequest)
    produced = derived_fields(r)
    fs = [f for f in request_fields(r) if !(f in produced)]
    for d in r.derivations, f in d.reads
        f in fs || push!(fs, f)
    end
    return fs
end

"""
    apply_derivations(fields::NamedTuple, r::ReductionRequest) -> NamedTuple

`fields` extended with everything the request's derivations produce.
"""
function apply_derivations(fields::NamedTuple, r::ReductionRequest)
    isempty(r.derivations) && return fields
    out = fields
    for d in r.derivations
        absent = [f for f in d.reads if !haskey(out, f)]
        isempty(absent) || throw(ArgumentError(
            "a derivation reads $(join(absent, ", ")), which is not among the loaded fields $(keys(out))"))
        produced = d.fn(NamedTuple{Tuple(d.reads)}(map(f -> out[f], Tuple(d.reads))))
        Set(keys(produced)) == Set(d.produces) || throw(ArgumentError(
            "a derivation declared it produces $(d.produces) but returned $(collect(keys(produced)))"))
        for f in d.produces
            size(produced[f]) == size(first(values(out))) || throw(DimensionMismatch(
                "derived field :$f is $(size(produced[f])) but the slab is $(size(first(values(out))))"))
        end
        out = merge(out, produced)
    end
    return out
end

"""
    bsr_stat(q::AbstractQuantity) -> (tag, extract)

The BSR statistic computing `q`, and the function turning its result into the stored value.

`Var`/`Cov` are requested uncorrected because the stored convention is population moments. A single
field's third and fourth central moments come from `CentralMoments`, which returns the whole tuple, so
the extractor selects the order asked for; a moment of order three or more over several fields goes to
`CoMoment`, whose exponents are each field's repeat count. BSR fuses these: `Var(:w)` and
`CentralMoments(3, :w)` share one accumulator and cost one pass.
"""
bsr_stat(::SampleCount) = (BSR.Count(), identity)
bsr_stat(q::Mean) = (BSR.Mean(q.field), identity)
bsr_stat(q::Extremum) = ((q.which === :min ? BSR.Min(q.field) : BSR.Max(q.field)), identity)

function bsr_stat(q::Moment{N}) where {N}
    fs = q.fields
    distinct = unique(fs)
    if N == 2
        return length(distinct) == 1 ?
            (BSR.Var(fs[1]; corrected = false), identity) :
            (BSR.Cov(fs[1], fs[2]; corrected = false), identity)
    end
    if length(distinct) == 1
        N <= 4 || throw(ArgumentError(
            "a single field's central moments run to order four; requested order $N of :$(fs[1])"))
        return (BSR.CentralMoments(N, fs[1]), t -> t[N - 1])
    end
    # third order and above over more than one field, with each field's exponent its repeat count
    exponents = Tuple(count(==(f), fs) for f in distinct)
    return (BSR.CoMoment(Tuple(distinct), exponents), identity)
end

"""
    bsr_translation(quantities) -> (stats::NamedTuple, extract::Vector{Pair{Symbol,Any}})

The BSR `stats` argument for `quantities`, keyed by each quantity's unconditional column name, and the
per-key extractor turning a BSR result into the stored value.
"""
function bsr_translation(quantities)
    keys_ = Symbol[]
    tags = Any[]
    extract = Pair{Symbol,Any}[]
    for q in quantities
        key = Schema.column_name(q, :all)
        key in keys_ && continue
        tag, ex = bsr_stat(q)
        push!(keys_, key); push!(tags, tag); push!(extract, key => ex)
    end
    return (NamedTuple{Tuple(keys_)}(Tuple(tags)), extract)
end

"""
    mask!(dest, condition, fields) -> Int

Write `true` into `dest` where `condition` holds, and return the number of samples kept.
"""
function mask!(dest::AbstractArray{Bool}, c::AbstractCondition, fields::NamedTuple)
    _fill_mask!(dest, c, fields)
    return count(dest)
end

_fill_mask!(dest, ::Everything, ::NamedTuple) = fill!(dest, true)

function _fill_mask!(dest, c::Predicate{Fs}, fields::NamedTuple) where {Fs}
    absent = filter(f -> !haskey(fields, f), Fs)
    isempty(absent) || throw(ArgumentError(
        "condition reads $(join(absent, ", ")), which is not among the loaded fields $(keys(fields))"))
    dest .= c.fn.(map(f -> fields[f], Fs)...)
    return dest
end

function _fill_mask!(dest, c::AllOf, fields::NamedTuple)
    fill!(dest, true)
    scratch = similar(dest)
    for part in c.parts
        _fill_mask!(scratch, part, fields)
        @inbounds for i in eachindex(dest)
            dest[i] &= scratch[i]
        end
    end
    return dest
end

function _fill_mask!(dest, c::AnyOf, fields::NamedTuple)
    fill!(dest, false)
    scratch = similar(dest)
    for part in c.parts
        _fill_mask!(scratch, part, fields)
        @inbounds for i in eachindex(dest)
            dest[i] |= scratch[i]
        end
    end
    return dest
end

function _fill_mask!(dest, c::Negate, fields::NamedTuple)
    _fill_mask!(dest, c.part, fields)
    @inbounds for i in eachindex(dest)
        dest[i] = !dest[i]
    end
    return dest
end

"""
    apply_mask(fields::NamedTuple, keep::AbstractArray{Bool}) -> NamedTuple

Copy `fields` with every sample outside `keep` set to `NaN`, which is how a conditional statistic is
expressed: BSR's `skipnan` drops a non-finite sample from every statistic whose own fields it belongs
to, per statistic rather than per element, so one masked input serves every conditional moment.
"""
function apply_mask(fields::NamedTuple, keep::AbstractArray{Bool})
    buffers = NamedTuple{keys(fields)}(map(a -> similar(a, float(eltype(a))), values(fields)))
    return apply_mask!(buffers, fields, keep)
end

"""
    apply_mask!(buffers, fields, keep) -> buffers

[`apply_mask`](@ref) into buffers the caller owns. One reduction allocates these once and reuses them
across sample sets: the copy itself is a fraction of a second at slab size, but allocating a fresh set
per sample set makes it several times that in allocation and collection.
"""
function apply_mask!(buffers::NamedTuple, fields::NamedTuple, keep::AbstractArray{Bool})
    for name in keys(fields)
        out, arr = buffers[name], fields[name]
        nan = convert(eltype(out), NaN)
        @inbounds for i in eachindex(out, arr, keep)
            out[i] = keep[i] ? arr[i] : nan
        end
    end
    return buffers
end

# ── Windows ─────────────────────────────────────────────────────────────────────

"""
    window_sizes(r::ReductionRequest, g::Grid, shape = size(g)) -> Vector{NTuple{N,Int}}

One window size per requested horizontal extent, in cells, per axis of `g` in grid order.

A horizontal extent resolves against each horizontal axis' own mean spacing, so an anisotropic grid
gets a different cell count per axis rather than a square window assumed from one of them. A `:time`
axis is left unreduced: time is the sample axis, which keeps every window inside one slab and so needs
no accumulator merge across reads.

`shape` is the extent actually being reduced, which is the slab rather than the whole case when one is
given. Sizes are clamped to it, and duplicates are dropped — two nearby extents, or two extents both
past the end of an axis, can land on the same cell count.
"""
function window_sizes(r::ReductionRequest, g::Grid, shape::Tuple = size(g))
    length(shape) == Grids.rank(g) || throw(DimensionMismatch(
        "shape $shape covers $(length(shape)) axes but the grid has $(Grids.rank(g))"))
    horizontal = (:x, :y, :track)
    sizes = NTuple{Grids.rank(g),Int}[]
    for extent in r.horizontal_extents
        tup = ntuple(Grids.rank(g)) do d
            a, n = g.axes[d], shape[d]
            if a.role in horizontal
                clamp(round(Int, extent / Grids.mean_step(a)), 1, n)
            elseif a.role === :z
                r.vertical_extent === nothing ? n :
                    clamp(floor(Int, r.vertical_extent / Grids.mean_step(a)), 1, n)
            else
                1
            end
        end
        tup in sizes || push!(sizes, tup)
    end
    return sizes
end

# ── Running ─────────────────────────────────────────────────────────────────────

"""
    reduce_fields(r::ReductionRequest, fields::NamedTuple, g::Grid; source = "", case = "",
                  time_start = missing, time_end = missing) -> DataFrame

Windowed statistics of arrays the caller already holds, one row per (window, output cell), with the
column grammar of `Schema`.

`g` describes `fields` themselves, so for a slab of a larger case pass `Grids.slice(grid, ranges)`,
whose coordinates keep their absolute position. Each sample set beyond `:all` runs over a NaN-masked
copy with `skipnan`, which is what makes a conditional moment cost the same planned traversal as an
unconditional one.
"""
function reduce_fields(r::ReductionRequest, fields::NamedTuple, g::Grid;
                       source::AbstractString = "", case::AbstractString = "",
                       time_start = missing, time_end = missing)
    shape = size(g)
    for (name, arr) in pairs(fields)
        size(arr) == shape || throw(DimensionMismatch(
            "field :$name is $(size(arr)) but the grid is $shape"))
    end
    dest = apply_derivations(fields, r)
    absent = [f for f in request_fields(r) if !haskey(dest, f)]
    isempty(absent) || throw(ArgumentError(
        "the request needs $(join(absent, ", ")), which is neither supplied nor derived; " *
        "supplied $(join(keys(dest), ", "))"))

    T = r.accumulate_in
    dimnames = Grids.roles(g)
    spacing = map(a -> a.spacing, g.axes)
    windows = BSR.resolve(window_sizes(r, g), shape; edge = r.edge, placement = r.placement,
                          spacing = spacing, dimnames = dimnames)

    stats, extract = bsr_translation(r.quantities)
    # only the bound fields reach the engine, in binding order
    bound = statistic_fields(r)
    reduced = NamedTuple{Tuple(bound)}(map(f -> dest[f], Tuple(bound)))
    shift = isempty(r.shift) ? :auto : ntuple(i -> T(get(r.shift, bound[i], 0.0)), length(bound))
    keep = Array{Bool}(undef, shape)
    # one set of masked buffers for every conditional sample set, allocated once
    masked = any(s -> !(s.condition isa Everything), r.sample_sets) ?
        NamedTuple{Tuple(bound)}(map(a -> similar(a, float(eltype(a))), values(reduced))) : nothing
    rows = Dict{Symbol,Vector}()
    geom_done = false

    for set in r.sample_sets
        conditional = !(set.condition isa Everything)
        input = conditional ? (mask!(keep, set.condition, dest); apply_mask!(masked, reduced, keep)) : reduced
        res = BSR.blockstats(input, BSR.Resolved(windows); stats = stats, edge = r.edge,
                             dimnames = dimnames, spacing = spacing, skipnan = conditional,
                             shift = shift, acc_eltype = T, backend = r.backend)
        _collect_rows!(rows, res, extract, set, g, source, case, time_start, time_end, !geom_done)
        geom_done = true
    end

    order = Symbol[c for c in Schema.GEOMETRY_COLUMNS if haskey(rows, c)]
    append!(order, [c for c in keys(rows) if !(c in order)])
    return DataFrames.DataFrame([c => identity.(rows[c]) for c in order])
end

"""
    reduce_case(r::ReductionRequest, src, case; slab = nothing, time_start = missing, time_end = missing)
        -> DataFrame

[`reduce_fields`](@ref) over a slab that `src` reads for itself. Buffers are allocated in
`r.accumulate_in` and filled by `load_slab!`, so nothing lazy reaches the kernels.
"""
function reduce_case(r::ReductionRequest, src::Sources.AbstractFieldSource, case;
                     slab::Union{Nothing,Sources.Slab} = nothing,
                     time_start = missing, time_end = missing)
    g = Sources.grid(src, case)
    names = Sources.validate_fields(src, case, source_fields(r))
    sl = slab === nothing ? Sources.SLAB_ALL(g) : slab
    shape = size(sl)
    loaded = NamedTuple{Tuple(names)}(ntuple(_ -> Array{r.accumulate_in}(undef, shape), length(names)))
    Sources.load_slab!(loaded, src, case, sl)
    return reduce_fields(r, loaded, Grids.slice(g, sl.ranges);
                         source = String(Sources.source_id(src)),
                         case = Sources.case_string(src, case),
                         time_start = time_start, time_end = time_end)
end

"""
    row_count(res) -> Int

Rows one sample set contributes: one per output cell of every requested window.
"""
row_count(res) = sum(prod(map(BSR.nwindows, w)) for w in BSR.windows(res))

"""
Fill one row per output cell of every window, for one sample set, starting at row 1.

Columns are allocated once at their exact length and written by index, and every name lookup is hoisted
out of the loop over cells. Resolving a column name inside that loop means splitting a string per
value, which at tens of thousands of rows times tens of columns was the single largest cost in the
whole reduction — larger than the statistics it exists to record.
"""
function _collect_rows!(rows, res, extract, set, g::Grid, source, case, time_start, time_end,
                        with_geometry::Bool)
    roles = Grids.roles(g)
    n = row_count(res)
    spacing = map(a -> a.spacing, g.axes)
    native = map(a -> Float64(Grids.mean_step(a)), g.axes)
    zd = findfirst(==(:z), roles)
    td = findfirst(==(:time), roles)

    if with_geometry
        rows[:source] = fill(String(source), n)
        rows[:case] = fill(String(case), n)
        for (role, col, ncol) in ((:z, :z, :native_dz), (:x, :extent_x, :native_dx),
                                  (:y, :extent_y, :native_dy), (:track, :extent_track, :native_dtrack))
            present = role in roles
            rows[col] = present ? Vector{Float64}(undef, n) : fill(missing, n)
            rows[ncol] = present ? Vector{Float64}(undef, n) : fill(missing, n)
        end
        rows[:dz] = (:z in roles) ? Vector{Float64}(undef, n) : fill(missing, n)
        for (role, col) in ((:x, :column_x), (:y, :column_y), (:track, :column_track))
            rows[col] = (role in roles) ? Vector{Float64}(undef, n) : fill(missing, n)
        end
        rows[:window_index] = Vector{Int}(undef, n)
        # a time axis supplies each window's own span, so the column holds those rather than the caller's
        rows[:time_start] = td === nothing ? Vector{typeof(time_start)}(undef, n) : Vector{Float64}(undef, n)
        rows[:time_end] = td === nothing ? Vector{typeof(time_end)}(undef, n) : Vector{Float64}(undef, n)
    end
    # resolve each statistic's stored column name once, not once per value
    colnames = [Schema.column_name(Schema.parse_column(key)[1], set.name) for (key, _) in extract]
    for c in colnames
        rows[c] = Vector{Float64}(undef, n)
    end
    targets = [rows[c]::Vector{Float64} for c in colnames]

    # concrete handles to the geometry columns, so the inner loop writes without a dictionary lookup
    gz = (with_geometry && zd !== nothing) ?
        (rows[:z]::Vector{Float64}, rows[:dz]::Vector{Float64}, rows[:native_dz]::Vector{Float64},
         native[zd]) : nothing
    ghoriz = with_geometry ?
        Tuple((d, rows[col]::Vector{Float64}, rows[ncol]::Vector{Float64}, native[d],
               rows[ccol]::Vector{Float64})
              for (role, col, ncol, ccol) in ((:x, :extent_x, :native_dx, :column_x),
                                              (:y, :extent_y, :native_dy, :column_y),
                                              (:track, :extent_track, :native_dtrack, :column_track))
              for d in (findfirst(==(role), roles),) if d !== nothing) : ()
    widx = with_geometry ? rows[:window_index]::Vector{Int} : nothing
    tstart = with_geometry ? rows[:time_start] : nothing
    tend = with_geometry ? rows[:time_end] : nothing

    row = 0
    for (wi, w) in enumerate(BSR.windows(res))
        geo = BSR.geometry(res, w)
        nt = res[w]
        # the result array for each statistic, hoisted out of the loop over cells
        sources = [nt[key] for (key, _) in extract]
        # every output cell's physical extent along every axis, once per window rather than once per row
        exts = ntuple(d -> Float64[Grids.extent_of(spacing[d], rng) for rng in geo.ranges[d]],
                      Grids.rank(g))
        for I in CartesianIndices(map(BSR.nwindows, w))
            row += 1
            if with_geometry
                if gz !== nothing
                    gz[1][row] = geo.centers[zd][I[zd]]
                    gz[2][row] = exts[zd][I[zd]]
                    gz[3][row] = gz[4]
                end
                for (d, ecol, ncol, nat, ccol) in ghoriz
                    ecol[row] = exts[d][I[d]]
                    ncol[row] = nat
                    ccol[row] = geo.centers[d][I[d]]
                end
                widx[row] = wi
                tstart[row] = td === nothing ? time_start : Float64(geo.bounds[td][I[td]][1])
                tend[row] = td === nothing ? time_end : Float64(geo.bounds[td][I[td]][2])
            end
            for k in eachindex(targets)
                targets[k][row] = extract[k][2](sources[k][I])
            end
        end
    end
    return rows
end

end # module
