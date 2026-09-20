"""
The field vocabulary: the canonical names, units and kinds MLCD uses for physical quantities.

A source translates its native names into these. Canonical names are lowercase alphanumeric and
contain no underscore, which is what lets an underscore separate fields unambiguously in a column name.
"""
module Vocabulary

export Field, register_field!, field, isregistered, registered_fields, FIELD_KINDS

"Kinds a field may belong to."
const FIELD_KINDS = (:kinematic, :thermo, :condensate, :number, :derived)

const NAME_PATTERN = r"^[a-z][a-z0-9]*$"

"""
    Field(name, unit, long_name, kind)

One canonical field. `unit` is a CF-style string, `kind` one of `$(FIELD_KINDS)`.
"""
struct Field
    name::Symbol
    unit::String
    long_name::String
    kind::Symbol
    function Field(name::Symbol, unit::AbstractString, long_name::AbstractString, kind::Symbol)
        occursin(NAME_PATTERN, String(name)) || throw(ArgumentError(
            "field name :$name must be lowercase alphanumeric starting with a letter and contain no underscore"))
        kind in FIELD_KINDS || throw(ArgumentError("field kind :$kind is not one of $(FIELD_KINDS)"))
        isempty(unit) && throw(ArgumentError("field :$name needs a unit"))
        return new(name, String(unit), String(long_name), kind)
    end
end

const REGISTRY = Dict{Symbol,Field}()

"""
    register_field!(f::Field) -> Field

Add `f` to the registry. Re-registering a name is an error unless every attribute matches, so two
sources cannot disagree about what a name means.
"""
function register_field!(f::Field)
    if haskey(REGISTRY, f.name)
        existing = REGISTRY[f.name]
        existing == f || throw(ArgumentError(
            "field :$(f.name) is already registered as $(existing.unit) ($(existing.kind)); " *
            "cannot re-register as $(f.unit) ($(f.kind))"))
        return existing
    end
    REGISTRY[f.name] = f
    return f
end

register_field!(name::Symbol, unit::AbstractString, long_name::AbstractString, kind::Symbol) =
    register_field!(Field(name, unit, long_name, kind))

"""
    field(name::Symbol) -> Field

The registered field `name`, or an error naming the registered alternatives.
"""
function field(name::Symbol)
    haskey(REGISTRY, name) && return REGISTRY[name]
    throw(ArgumentError("field :$name is not registered; registered fields are $(join(registered_fields(), ", "))"))
end

isregistered(name::Symbol) = haskey(REGISTRY, name)
registered_fields() = sort!(collect(keys(REGISTRY)))

for (name, unit, long, kind) in (
    (:u,        "m s-1",    "eastward wind",                        :kinematic),
    (:v,        "m s-1",    "northward wind",                       :kinematic),
    (:w,        "m s-1",    "upward wind",                          :kinematic),
    (:qt,       "kg kg-1",  "total water specific humidity",        :thermo),
    (:qv,       "kg kg-1",  "water vapour specific humidity",       :thermo),
    (:ql,       "kg kg-1",  "cloud liquid water specific humidity", :condensate),
    (:qi,       "kg kg-1",  "cloud ice specific humidity",          :condensate),
    (:qc,       "kg kg-1",  "total cloud condensate",               :condensate),
    (:qr,       "kg kg-1",  "rain specific humidity",               :condensate),
    (:qs,       "kg kg-1",  "snow specific humidity",               :condensate),
    (:qg,       "kg kg-1",  "graupel specific humidity",            :condensate),
    (:ta,       "K",        "air temperature",                      :thermo),
    (:theta,    "K",        "potential temperature",                :thermo),
    (:thetal,   "K",        "liquid water potential temperature",   :thermo),
    (:thetali,  "K",        "liquid ice potential temperature",     :thermo),
    (:p,        "Pa",       "air pressure",                         :thermo),
    (:rho,      "kg m-3",   "air density",                          :thermo),
    (:nl,       "kg-1",     "cloud droplet number concentration",   :number),
    (:ni,       "kg-1",     "ice crystal number concentration",     :number),
    (:s,        "kg kg-1",  "saturation deficit",                   :derived),
    (:qsl,      "kg kg-1",  "saturation humidity over liquid",      :derived),
    (:qsi,      "kg kg-1",  "saturation humidity over ice",         :derived),
    (:dqldz,    "kg kg-1 m-1", "vertical gradient of ql",           :derived),
    (:dqidz,    "kg kg-1 m-1", "vertical gradient of qi",           :derived),
    (:dwdz,     "s-1",      "vertical gradient of w",               :derived),
)
    register_field!(Field(name, unit, long, kind))
end

end # module
