"""
Conditions selecting which samples enter a statistic, and the named sample sets built from them.

A condition is a predicate over named fields, so the test is an ordinary callable and needs no operator
table. Every reduction always computes the `:all` set; further sets are requested by name.
"""
module Conditions

using ..Vocabulary: Vocabulary

export AbstractCondition, Everything, Predicate, Threshold, AllOf, AnyOf, Negate, SampleSet
export ALL_SET, condition_fields

abstract type AbstractCondition end

"Every sample."
struct Everything <: AbstractCondition end

"""
    Predicate(fields, fn)

Samples for which `fn(values...)` is true, where `values` are the named `fields` of one sample in the
order given. `fn` is any callable, so a comparison is written as one: `Predicate((:qc,), >=(1e-6))`.
"""
struct Predicate{Fs,F} <: AbstractCondition
    fn::F
    function Predicate(fields::NTuple{N,Symbol}, fn::F) where {N,F}
        N >= 1 || throw(ArgumentError("a predicate reads at least one field"))
        for f in fields
            Vocabulary.field(f)
        end
        return new{fields,F}(fn)
    end
end

Predicate(field::Symbol, fn) = Predicate((field,), fn)

"""
    Threshold(field, test)

One-field [`Predicate`](@ref): `Threshold(:qc, >=(1e-6))` keeps samples whose `qc` is at least `1e-6`.
"""
Threshold(field::Symbol, test) = Predicate((field,), test)

"Samples satisfying every part."
struct AllOf{P<:Tuple{Vararg{AbstractCondition}}} <: AbstractCondition
    parts::P
    AllOf(parts::AbstractCondition...) = new{typeof(parts)}(parts)
end

"Samples satisfying at least one part."
struct AnyOf{P<:Tuple{Vararg{AbstractCondition}}} <: AbstractCondition
    parts::P
    AnyOf(parts::AbstractCondition...) = new{typeof(parts)}(parts)
end

"Samples not satisfying `part`."
struct Negate{C<:AbstractCondition} <: AbstractCondition
    part::C
end

const SET_NAME_PATTERN = r"^[a-z][a-z0-9]*$"

"""
    SampleSet(name, condition)

A named condition. `name` is lowercase alphanumeric without underscore, so it can be appended to a
column name after a double underscore. `:all` is reserved for [`Everything`](@ref).
"""
struct SampleSet{C<:AbstractCondition}
    name::Symbol
    condition::C
    function SampleSet(name::Symbol, condition::C) where {C<:AbstractCondition}
        occursin(SET_NAME_PATTERN, String(name)) || throw(ArgumentError(
            "sample set name :$name must be lowercase alphanumeric starting with a letter and contain no underscore"))
        if name === :all && !(condition isa Everything)
            throw(ArgumentError("the name :all is reserved for the unconditional set"))
        end
        return new{C}(name, condition)
    end
end

"The unconditional sample set, present in every reduction."
const ALL_SET = SampleSet(:all, Everything())

_dedupe(t::Tuple) = foldl((acc, x) -> x in acc ? acc : (acc..., x), t; init = ())

"Every field a condition reads, in first-use order."
condition_fields(::Everything) = ()
condition_fields(::Predicate{Fs}) where {Fs} = Fs
condition_fields(c::Union{AllOf,AnyOf}) =
    _dedupe(foldl((acc, p) -> (acc..., condition_fields(p)...), c.parts; init = ()))
condition_fields(c::Negate) = condition_fields(c.part)
condition_fields(s::SampleSet) = condition_fields(s.condition)

end # module
