"""
The tabular store: partitioned Parquet with a metadata stamp saying what produced each file.

Nothing on disk in the previous layout recorded its schema, its moment convention or the request that
built it, so a file written by one engine was indistinguishable from a file written by another. Every
file written here carries that provenance in its Parquet key-value metadata, and a reader refuses a
file whose schema version it does not know.
"""
module Store

using DataFrames: DataFrames
using Dates: Dates
using Parquet2: Parquet2
using TOML: TOML

using ..Conditions: Conditions, SampleSet
using ..Depot: Depot, DataDepot
using ..Quantities: Quantities
using ..Schema: Schema

export StoreMetadata, write_partition, read_partition, partition_path, manifest_path,
    read_manifest, list_partitions, materialize!

"Key under which the metadata block is written into a Parquet file."
const METADATA_KEY = "mlcd"

"""
    StoreMetadata(; source, quantities, sample_sets, request, extra = Dict())

What produced a partition. Written into the Parquet file and mirrored into the partition manifest.

`schema_version` and `moment_convention` come from `Schema` rather than the caller, so a file cannot
claim a convention its columns do not follow.
"""
struct StoreMetadata
    schema_version::String
    moment_convention::String
    source::String
    quantities::Vector{String}
    sample_sets::Vector{String}
    request::String
    created_utc::String
    extra::Dict{String,String}
end

function StoreMetadata(; source::AbstractString, quantities, sample_sets, request::AbstractString = "",
                       created_utc::AbstractString = string(Dates.now(Dates.UTC)),
                       extra::AbstractDict = Dict{String,String}())
    return StoreMetadata(
        Schema.SCHEMA_VERSION, Schema.MOMENT_CONVENTION, String(source),
        [String(Schema.column_name(q, :all)) for q in quantities],
        [String(s isa SampleSet ? s.name : s) for s in sample_sets],
        String(request), String(created_utc),
        Dict{String,String}(String(k) => string(v) for (k, v) in extra))
end

_flatten(m::StoreMetadata) = Dict{String,String}(
    "$METADATA_KEY.schema_version" => m.schema_version,
    "$METADATA_KEY.moment_convention" => m.moment_convention,
    "$METADATA_KEY.source" => m.source,
    "$METADATA_KEY.quantities" => join(m.quantities, ","),
    "$METADATA_KEY.sample_sets" => join(m.sample_sets, ","),
    "$METADATA_KEY.request" => m.request,
    "$METADATA_KEY.created_utc" => m.created_utc,
    (("$METADATA_KEY.extra.$k" => v) for (k, v) in m.extra)...,
)

"""
    partition_path(d::DataDepot, source, product, partition) -> String

Directory holding one partition: `<root>/processed/<source>/<product>/<partition>`.
"""
partition_path(d::DataDepot, source, product, partition) =
    Depot.resolve(d, :processed, String(source), String(product), String(partition))

"Path of a partition's data file."
data_path(d::DataDepot, source, product, partition) =
    joinpath(partition_path(d, source, product, partition), "data.parquet")

"Path of a partition's manifest."
manifest_path(d::DataDepot, source, product, partition) =
    joinpath(partition_path(d, source, product, partition), "manifest.toml")

"""
    write_partition(d, source, product, partition, df, meta) -> String

Write `df` as one partition and its manifest, and return the partition directory.

The data file is written to a temporary name and moved into place, so a reader never sees a half-written
partition and an interrupted write leaves the previous one intact.
"""
function write_partition(d::DataDepot, source, product, partition,
                         df::DataFrames.DataFrame, meta::StoreMetadata)
    dir = partition_path(d, source, product, partition)
    mkpath(dir)
    final = data_path(d, source, product, partition)
    tmp = final * ".writing"
    Parquet2.writefile(tmp, df; metadata = _flatten(meta))
    mv(tmp, final; force = true)

    open(manifest_path(d, source, product, partition), "w") do io
        TOML.print(io, Dict(
            "schema_version" => meta.schema_version,
            "moment_convention" => meta.moment_convention,
            "source" => meta.source,
            "product" => String(product),
            "partition" => String(partition),
            "created_utc" => meta.created_utc,
            "row_count" => DataFrames.nrow(df),
            "columns" => String.(DataFrames.names(df)),
            "quantities" => meta.quantities,
            "sample_sets" => meta.sample_sets,
            "request" => meta.request,
            "extra" => meta.extra,
        ))
    end
    return dir
end

"""
    read_partition(d, source, product, partition) -> (df, metadata)

Read one partition. Throws when the file's schema version is not the one this code writes, rather than
reading columns whose grammar it cannot parse.
"""
function read_partition(d::DataDepot, source, product, partition)
    path = data_path(d, source, product, partition)
    isfile(path) || throw(ArgumentError("no partition at $path"))
    ds = Parquet2.Dataset(path)
    raw = Parquet2.metadata(ds)
    version = get(raw, "$METADATA_KEY.schema_version", nothing)
    version === nothing && throw(ArgumentError(
        "$path carries no $METADATA_KEY.schema_version; it predates the stamped format and its column " *
        "grammar is unknown"))
    version == Schema.SCHEMA_VERSION || throw(ArgumentError(
        "$path was written under schema version $version, but this code writes $(Schema.SCHEMA_VERSION)"))
    return (DataFrames.DataFrame(ds), _unflatten(raw))
end

function _unflatten(raw::AbstractDict)
    get_(k, default = "") = get(raw, "$METADATA_KEY.$k", default)
    split_(k) = (v = get_(k); isempty(v) ? String[] : String.(split(v, ",")))
    prefix = "$METADATA_KEY.extra."
    extra = Dict{String,String}(k[length(prefix)+1:end] => v for (k, v) in raw if startswith(k, prefix))
    return StoreMetadata(get_("schema_version"), get_("moment_convention"), get_("source"),
                         split_("quantities"), split_("sample_sets"), get_("request"),
                         get_("created_utc"), extra)
end

"Read a partition's manifest."
read_manifest(d::DataDepot, source, product, partition) =
    TOML.parsefile(manifest_path(d, source, product, partition))

"""
    list_partitions(d, source, product) -> Vector{String}

Partition names that hold a data file, sorted.
"""
function list_partitions(d::DataDepot, source, product)
    root = Depot.resolve(d, :processed, String(source), String(product))
    isdir(root) || return String[]
    return sort!([p for p in readdir(root)
                  if isfile(joinpath(root, p, "data.parquet"))])
end

"""
    materialize!(df, names; set = :all) -> DataFrame

Add derived columns to `df` in place, computed from the sufficient statistics already there.

The canonical store holds no derived column, so two names can never carry the same number. A training
table can be as wide as it likes: name the quantities here and they are computed row by row.

`names` are drawn from `:tke`, `(:skewness, field)`, `(:correlation, a, b)`, `(:variance, field)`,
`(:standard_deviation, field)` and `(:fraction, set)`.
"""
function materialize!(df::DataFrames.DataFrame, names; set::Symbol = :all)
    suffix = set === :all ? "" : "__" * String(set)
    for spec in names
        col, values = _derive(df, spec, set)
        df[!, Symbol(String(col), suffix)] = values
    end
    return df
end

function _derive(df, spec::Symbol, set::Symbol)
    spec === :tke && return (:tke, [Schema.tke(r; set = set) for r in DataFrames.eachrow(df)])
    throw(ArgumentError("unknown derived quantity :$spec"))
end

function _derive(df, spec::Tuple, set::Symbol)
    kind = spec[1]
    rows = DataFrames.eachrow(df)
    kind === :variance && return (Symbol("var_", spec[2]),
        [Schema.variance(r, spec[2]; set = set) for r in rows])
    kind === :standard_deviation && return (Symbol("std_", spec[2]),
        [Schema.standard_deviation(r, spec[2]; set = set) for r in rows])
    kind === :skewness && return (Symbol("skew_", spec[2]),
        [Schema.skewness(r, spec[2]; set = set) for r in rows])
    kind === :correlation && return (Symbol("corr_", spec[2], "_", spec[3]),
        [Schema.correlation(r, spec[2], spec[3]; set = set) for r in rows])
    kind === :fraction && return (Symbol("frac_", spec[2]),
        [Schema.sample_fraction(r, spec[2]) for r in rows])
    throw(ArgumentError("unknown derived quantity $spec"))
end

end # module
