"""
The quantities a reduction can produce for one window.

Only sufficient statistics live here: a sample count, raw means, central moments and extrema. Anything
that is a pure function of those is an accessor in `Schema`, not a quantity, so no two names ever carry
the same number.
"""
module Quantities

using ..Vocabulary: Vocabulary

export AbstractQuantity, SampleCount, Mean, Moment, Extremum
export order, fields_of, Variance, Covariance

abstract type AbstractQuantity end

"Number of samples in a window."
struct SampleCount <: AbstractQuantity end

"""
    Mean(field::Symbol)

The window mean of `field`.
"""
struct Mean <: AbstractQuantity
    field::Symbol
    Mean(field::Symbol) = (Vocabulary.field(field); new(field))
end

"""
    Moment(fields::Symbol...)
    Moment(fields::NTuple{N,Symbol})

The central cross-moment `⟨∏ᵢ (fieldsᵢ - mean(fieldsᵢ))⟩`, of order `N = length(fields)`. Repeat a field
to raise it to a power: `Moment(:w, :w, :thetali)` is `⟨w′²θli′⟩`. Factors are stored sorted, so the
same moment written two ways is the same object.
"""
struct Moment{N} <: AbstractQuantity
    fields::NTuple{N,Symbol}
    function Moment{N}(fields::NTuple{N,Symbol}) where {N}
        N >= 2 || throw(ArgumentError(
            "a central moment needs at least two factors (the first central moment is zero); got $N"))
        foreach(Vocabulary.field, fields)
        return new{N}(Tuple(sort!(collect(fields))))
    end
end
Moment(fields::NTuple{N,Symbol}) where {N} = Moment{N}(fields)
Moment(fields::Symbol...) = Moment(fields)

"""
    Extremum(field::Symbol, which::Symbol)

The window `:min` or `:max` of `field`.
"""
struct Extremum <: AbstractQuantity
    field::Symbol
    which::Symbol
    function Extremum(field::Symbol, which::Symbol)
        which in (:min, :max) || throw(ArgumentError("extremum must be :min or :max, got :$which"))
        Vocabulary.field(field)
        return new(field, which)
    end
end

"`Variance(v)` — the second central moment of `v` with itself."
Variance(v::Symbol) = Moment(v, v)
"`Covariance(a, b)` — the second central moment of `a` with `b`."
Covariance(a::Symbol, b::Symbol) = Moment(a, b)

"Order of a quantity: the number of central factors, zero for a count."
order(::SampleCount) = 0
order(::Mean) = 1
order(::Moment{N}) where {N} = N
order(::Extremum) = 1

"The fields a quantity reads, in stored order."
fields_of(::SampleCount) = ()
fields_of(q::Mean) = (q.field,)
fields_of(q::Moment) = q.fields
fields_of(q::Extremum) = (q.field,)

end # module
