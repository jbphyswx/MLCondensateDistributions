"""
The Swirl-LM CloudBench large-eddy simulation ensemble as an MLCondensateDistributions source.

Physical constants, grid steps, phase partitioning and the cloud threshold are read from
`SwirlLMCloudBench`, which carries the published configuration. None is restated as a literal here.

Registers itself on import, so importing this package is what makes the source available.
"""
module MLCondensateDistributionsSwirlLMCloudBench

using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using SwirlLMCloudBench: Catalog, Simulation
using SwirlLMCloudBench.Simulation: CloudBenchInstance
using Zarr: Zarr

using MLCondensateDistributions.Closures: Closures, AbstractClosure
using MLCondensateDistributions.Grids: Grids, Grid, Axis
using MLCondensateDistributions.Sources: Sources, AbstractFieldSource, Slab

export SwirlLMSource, CloudBenchInstance, PhaseRamp
export swirl_lm_constants, julia_dim_names, cloudy_z_range, local_store_path

"""
Native Zarr array name for each canonical field.

`p` is the reference pressure `p_ref`, not `p_ref + p`. That is this dataset's convention for what
"pressure" means, and it is recorded in the row metadata so a table says which one produced it.
"""
const FIELD_ALIASES = (
    qt = "q_t",
    ta = "T",
    w = "w",
    u = "u",
    v = "v",
    p = "p_ref",
    rho = "rho",
    thetali = "theta_li",
    qc = "q_c",
)

"Fields this source derives rather than reads: total condensate split by the dataset's own ramp."
const DERIVED_FIELDS = (:ql, :qi)

"The array whose emptiness decides whether a slab is worth reading at all."
const SCREEN_FIELD = :qc

"""
    swirl_lm_constants() -> NamedTuple

The constants Swirl-LM states, from `Simulation.SWIRL_LM_CONSTANTS`, with the water vapour gas constant
derived from the universal gas constant and water's molar mass.

Swirl-LM states no latent heat and no saturation vapour pressure reference, so there is no `Lv`, `Ls`,
`T0` or `e0` here. A saturation curve needs those, and whatever supplies them is not this dataset.
"""
function swirl_lm_constants()
    c = Simulation.SWIRL_LM_CONSTANTS
    return (Rd = c.R_D, Rv = c.R_UNIVERSAL / c.WATER_MOL_MASS, cp = c.CP, cv = c.CV,
            g = c.G, gamma = c.GAMMA)
end

"""
    PhaseRamp()

The liquid fraction that split total condensate into `ql` and `qi` in this dataset, evaluated by
`Simulation.condensate_liquid_fraction`.

Where `ql` and `qi` from this source are the truth being plotted, this curve is part of the data.
"""
struct PhaseRamp <: AbstractClosure end

Closures.required_inputs(::PhaseRamp) = [:mean_ta]

function Closures.evaluate(c::PhaseRamp, input)
    absent = Closures.missing_inputs(c, input)
    isempty(absent) || throw(ArgumentError(
        "PhaseRamp needs $(join(absent, ", ")), which the input does not supply. " *
        "No default is substituted."))
    return (liquid_fraction = Simulation.condensate_liquid_fraction(input[:mean_ta]),)
end

"Canonical rendering of a case, used as the `case` column and in stored paths."
case_string(c::CloudBenchInstance) =
    string("site", c.site_id, "_m", c.month, "_", Symbol(c.experiment))

"""
    SwirlLMSource(; root = nothing)

The source. Opening a case's store is lazy and happens per call; nothing is cached here, because a
store handle is cheap next to the reads it serves.

`root` reads from a local mirror laid out as `<root>/<site>/<month>/<experiment>/data.zarr` instead of
over the network. Mirroring is what `SwirlLMCloudBench` provides `open_zarr_local` for.
"""
struct SwirlLMSource <: AbstractFieldSource
    root::Union{Nothing,String}
    SwirlLMSource(; root = nothing) = new(root === nothing ? nothing : String(root))
end

Sources.source_id(::SwirlLMSource) = :swirl_lm
Sources.case_string(::SwirlLMSource, case::CloudBenchInstance) = case_string(case)

"""
    cases(::SwirlLMSource; sites, months, experiments) -> Vector{CloudBenchInstance}

Every combination of the given sites, months and experiments. Defaults to the whole catalogue, which is
ten thousand cases, so a caller almost always narrows it.
"""
function Sources.cases(::SwirlLMSource;
                       sites = Catalog.CLOUDBENCH_CASE_INDICES,
                       months = Catalog.CLOUDBENCH_MONTHS,
                       experiments = Catalog.EXPERIMENTS)
    return [CloudBenchInstance(Int(s), Int(m), e) for e in experiments for m in months for s in sites]
end

"""
    julia_dim_names(a::Zarr.ZArray) -> NTuple{N,Symbol}

Axis names in the order Julia indexes the array.

Zarr.jl presents an array with its axes reversed relative to the store, so the `_ARRAY_DIMENSIONS`
attribute — which is written in store order — must be reversed to line up with `size` and `chunks`.
Using a position from that attribute directly is the recurring bug this exists to prevent: for a store
whose dimensions are `["t", "x", "y", "z"]`, `_ARRAY_DIMENSIONS[4]` is `"z"` while `size(a)[4]` is the
time extent.

See `../docs/zarr_layout.md`, which records the check against a live array.
"""
function julia_dim_names(a::Zarr.ZArray)
    haskey(a.attrs, "_ARRAY_DIMENSIONS") ||
        throw(ArgumentError("array has no _ARRAY_DIMENSIONS attribute naming its axes"))
    names = a.attrs["_ARRAY_DIMENSIONS"]
    length(names) == ndims(a) || throw(DimensionMismatch(
        "_ARRAY_DIMENSIONS names $(length(names)) axes for a $(ndims(a))-dimensional array"))
    return Tuple(Symbol(names[end - i + 1]) for i in 1:length(names))
end

"Role each store dimension name plays."
const ROLE_OF = Dict(:x => :x, :y => :y, :z => :z, :t => :time)

"""
Factor taking each axis' stored coordinate values to canonical units, metres and seconds.

The store writes time in nanoseconds: its coordinate steps by `1.2e12`, which is the published
`Simulation.CLOUDBENCH_OUTPUT_INTERVAL` of 1200 s expressed that way.
"""
const COORD_SCALE = (x = 1.0, y = 1.0, z = 1.0, time = 1.0e-9)

"Open a case's store, from a local mirror when the source has one."
_open(src::SwirlLMSource, case::CloudBenchInstance) =
    src.root === nothing ? Simulation.open_zarr(case) : Simulation.open_zarr_local(case, src.root)

"Path a local mirror puts a case's store at."
local_store_path(src::SwirlLMSource, case::CloudBenchInstance) =
    Simulation.zarr_local_path(case, src.root)

function _screen_array(g::Zarr.ZGroup)
    name = FIELD_ALIASES[SCREEN_FIELD]
    haskey(g.arrays, name) || throw(ArgumentError("store has no $name array to screen on"))
    return g.arrays[name]
end

"""
    grid(::SwirlLMSource, case) -> Grid

Axes in the order Julia indexes this store's arrays, which is the reverse of the store's own order.

Every axis extent is checked against the length of its coordinate array. Those extents differ from each
other in this dataset, so a mistaken axis order does not survive the check.
"""
Sources.grid(src::SwirlLMSource, case::CloudBenchInstance) = grid_from_store(_open(src, case))

function grid_from_store(g::Zarr.ZGroup)
    a = _screen_array(g)
    names = julia_dim_names(a)
    axes_out = Axis[]
    for (d, name) in enumerate(names)
        haskey(ROLE_OF, name) || throw(ArgumentError(
            "store dimension :$name has no role; known dimensions are $(sort(collect(keys(ROLE_OF))))"))
        role = ROLE_OF[name]
        extent = size(a, d)
        haskey(g.arrays, String(name)) || throw(ArgumentError(
            "store has no coordinate array for :$name, so its spacing is unknown"))
        coord = g.arrays[String(name)][:]
        length(coord) == extent || throw(DimensionMismatch(
            "coordinate :$name has $(length(coord)) values but axis $d of $(a.storage) is $extent long; " *
            "the axis order is wrong"))
        push!(axes_out, Axis(role, extent, uniform_spacing(role, coord); periodic = role in (:x, :y)))
    end
    return Grid(axes_out...)
end

"""
    uniform_spacing(role, centres) -> BSR.Regular

Uniform spacing in canonical units, whose step is the coordinate span divided by the number of
intervals.

Every axis of this dataset is uniformly spaced over a (6 km)² × 6 km domain, so uniformity is a
property of the dataset and is declared here. The step comes from the span rather than a literal, so a
case at another resolution still reads correctly, and from the span rather than a neighbour difference,
because one subtraction over the whole axis is far better conditioned than any single interval. The
arithmetic is `Float64` whatever the coordinates are stored as.
"""
function uniform_spacing(role::Symbol, centres::AbstractVector)
    v = Float64.(collect(centres)) .* COORD_SCALE[role]
    length(v) == 1 && return BSR.Regular(COORD_SCALE[role])
    step = (v[end] - v[1]) / (length(v) - 1)
    step > 0 || throw(ArgumentError(
        "coordinate :$role must increase; got span $(v[end] - v[1])"))
    return BSR.Regular(step; first = v[1] - step / 2)
end

"""
    available_fields(::SwirlLMSource, case) -> Vector{Symbol}

Canonical names this store can supply, including the two derived from total condensate.
"""
Sources.available_fields(src::SwirlLMSource, case::CloudBenchInstance) =
    available_from_store(_open(src, case))

function available_from_store(g::Zarr.ZGroup)
    out = Symbol[]
    for (canonical, native) in pairs(FIELD_ALIASES)
        haskey(g.arrays, native) && push!(out, canonical)
    end
    if :qc in out && :ta in out
        append!(out, DERIVED_FIELDS)
    end
    return out
end

"""
    load_slab!(dest, ::SwirlLMSource, case, slab) -> Nothing

Read `slab` into `dest`.

Each native array is materialised into a local buffer before anything reads it. Reducing a lazy
Zarr view instead cost a ten- to hundred-fold slowdown once: the store is remote, and indexing it
element by element issues a request per element. See `../docs/remote_read_findings.md`.
"""
Sources.load_slab!(dest::NamedTuple, src::SwirlLMSource, case::CloudBenchInstance, slab::Slab) =
    load_slab_from_store!(dest, _open(src, case), slab)

function load_slab_from_store!(dest::NamedTuple, g::Zarr.ZGroup, slab::Slab)
    wanted = keys(dest)
    needs_split = any(f -> f in DERIVED_FIELDS, wanted)
    native_needed = Symbol[f for f in wanted if f in keys(FIELD_ALIASES)]
    needs_split && for f in (:qc, :ta)
        f in native_needed || push!(native_needed, f)
    end

    # widen to the destination's precision before deriving anything: the caller asked to accumulate at
    # that precision, and splitting in the store's narrower type would throw the difference away
    T = promote_type(map(eltype, values(dest))...)

    raw = Dict{Symbol,Array}()
    for f in native_needed
        name = FIELD_ALIASES[f]
        haskey(g.arrays, name) || throw(ArgumentError("store has no $name array for field :$f"))
        raw[f] = convert(Array{T}, _read_local(g.arrays[name], slab))
    end

    if needs_split
        q_liq, q_ice = Simulation.split_q_c(raw[:qc], raw[:ta])
        raw[:ql] = q_liq
        raw[:qi] = q_ice
    end

    for (name, out) in pairs(dest)
        haskey(raw, name) || throw(ArgumentError(
            "field :$name is not available from this store; it supplies $(sort(collect(keys(raw))))"))
        size(out) == size(raw[name]) || throw(DimensionMismatch(
            "destination for :$name is $(size(out)) but the slab read is $(size(raw[name]))"))
        copyto!(out, raw[name])
    end
    return nothing
end

"Read one slab of a Zarr array into a local array, never returning a view of the store."
_read_local(a::Zarr.ZArray, slab::Slab) = a[slab.ranges...]

"""
    cloudy_z_range(src, case; threshold, timestep) -> Union{Nothing,UnitRange{Int}}

The span of vertical levels worth reading for one timestep: the smallest range covering every level
where the screening field reaches `threshold` anywhere, widened by one level on each side so a window
straddling the cloud edge still sees its dry side.

`threshold` defaults to `Simulation.CLOUDBENCH_CLOUD_THRESHOLD`, the condensate mass fraction above
which the published output counts a cell as cloudy.

Returns `nothing` when the timestep holds no cloud at all, which is the cheap way to skip it: only the
screening field is read to decide.
"""
function cloudy_z_range(src::SwirlLMSource, case::CloudBenchInstance;
                        threshold::Real = Simulation.CLOUDBENCH_CLOUD_THRESHOLD,
                        timestep::Integer = 1)
    a = _screen_array(_open(src, case))
    names = julia_dim_names(a)
    zd = findfirst(==(:z), names)
    td = findfirst(==(:t), names)
    (zd === nothing || td === nothing) &&
        throw(ArgumentError("the screening array needs a :z and a :t axis; it has $names"))

    ranges = [d == td ? (timestep:timestep) : (1:size(a, d)) for d in 1:ndims(a)]
    block = a[ranges...]
    nz = size(block, zd)
    cloudy = falses(nz)
    for k in 1:nz
        idx = [d == zd ? (k:k) : Base.Colon() for d in 1:ndims(block)]
        cloudy[k] = any(>=(threshold), @view block[idx...])
    end
    any(cloudy) || return nothing
    lo, hi = findfirst(cloudy), findlast(cloudy)
    return max(1, lo - 1):min(nz, hi + 1)
end

function __init__()
    Sources.register!(SwirlLMSource())
    return nothing
end

end # module
