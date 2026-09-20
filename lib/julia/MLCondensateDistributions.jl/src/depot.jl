"""
Addressing for the shared data depot.

A depot is an explicit root directory. It is never inferred from the package's own location, so a
checkout and the data it reads are independent and a second depot needs no code change.
"""
module Depot

using TOML: TOML

export DataDepot, resolve, prepare!, DEPOT_KINDS

"The environment variable consulted when a root is not passed explicitly."
const ROOT_ENV_VAR = "MLCD_DATA_ROOT"

"Subdirectory of the depot root for each kind of artifact."
const DEPOT_KINDS = (
    processed = "processed",
    models = "models",
    figures = "figures",
    cache = "cache",
)

"""
    DataDepot(root::AbstractString)

A depot rooted at `root`, expanded and made absolute. The directory need not exist yet.
"""
struct DataDepot
    root::String
    DataDepot(root::AbstractString) = new(abspath(expanduser(String(root))))
end

"""
    DataDepot(; root = nothing, config = nothing)

The depot root, taken from `root`, else from the `$(ROOT_ENV_VAR)` environment variable, else from the
`data_root` key of the TOML file at `config`. Throws when none of them supplies one: there is no
default depot, because a wrong default silently reads or writes the wrong data.
"""
function DataDepot(; root = nothing, config = nothing)
    root !== nothing && return DataDepot(root)
    env = get(ENV, ROOT_ENV_VAR, "")
    isempty(env) || return DataDepot(env)
    if config !== nothing
        isfile(config) || throw(ArgumentError("depot config $(config) does not exist"))
        table = TOML.parsefile(String(config))
        haskey(table, "data_root") ||
            throw(ArgumentError("depot config $(config) has no `data_root` key"))
        root = String(table["data_root"])
        # a relative root in a config file means relative to that file, not to whatever directory the
        # process happens to be started from
        return DataDepot(isabspath(root) ? root : joinpath(dirname(abspath(String(config))), root))
    end
    throw(ArgumentError(
        "no data depot root: pass `root`, set $(ROOT_ENV_VAR), or pass `config` naming a TOML file with a `data_root` key"))
end

"""
    resolve(d::DataDepot, kind::Symbol, parts::AbstractString...) -> String

Path of `kind` under the depot with `parts` appended. `kind` is one of $(join(map(k -> "`:$k`", keys(DEPOT_KINDS)), ", ", " or ")).
Does not touch the filesystem.
"""
function resolve(d::DataDepot, kind::Symbol, parts::AbstractString...)
    haskey(DEPOT_KINDS, kind) || throw(ArgumentError(
        "unknown depot kind :$kind; known kinds are $(join(map(k -> ":$k", keys(DEPOT_KINDS)), ", "))"))
    return joinpath(d.root, DEPOT_KINDS[kind], parts...)
end

"""
    prepare!(d::DataDepot, kind::Symbol, parts::AbstractString...) -> String

[`resolve`](@ref) the path and create it as a directory.
"""
function prepare!(d::DataDepot, kind::Symbol, parts::AbstractString...)
    path = resolve(d, kind, parts...)
    mkpath(path)
    return path
end

Base.show(io::IO, d::DataDepot) = print(io, "DataDepot(", repr(d.root), ")")

end # module
