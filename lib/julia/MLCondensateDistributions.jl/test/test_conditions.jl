using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Co = MLCD.Conditions

Test.@testset "A condition is a predicate over named fields" begin
    c = Co.Threshold(:qc, >=(1e-6))
    Test.@test c isa Co.Predicate
    Test.@test Co.condition_fields(c) === (:qc,)
    Test.@test c.fn(2e-6)
    Test.@test !c.fn(1e-9)

    # the test is an ordinary callable, so anything callable works
    Test.@test Co.condition_fields(Co.Predicate(:w, isfinite)) === (:w,)
    two = Co.Predicate((:ql, :qi), (a, b) -> a > b)
    Test.@test Co.condition_fields(two) === (:ql, :qi)
    Test.@test two.fn(2.0, 1.0)

    Test.@test_throws ArgumentError Co.Predicate((:notafield,), isfinite)
end

Test.@testset "Combinators are concretely typed" begin
    both = Co.AllOf(Co.Threshold(:qc, >=(1e-6)), Co.Threshold(:w, >(0.0)))
    Test.@test Co.condition_fields(both) === (:qc, :w)
    Test.@test isconcretetype(typeof(both))

    either = Co.AnyOf(Co.Threshold(:ql, >(0.0)), Co.Threshold(:qi, >(0.0)))
    Test.@test Co.condition_fields(either) === (:ql, :qi)
    Test.@test isconcretetype(typeof(either))

    # a field read by two parts is reported once
    Test.@test Co.condition_fields(Co.AllOf(Co.Threshold(:qc, >(0.0)),
                                            Co.Threshold(:qc, <(1.0)))) === (:qc,)

    Test.@test Co.condition_fields(Co.Negate(Co.Threshold(:qc, >=(1e-6)))) === (:qc,)
    Test.@test Co.condition_fields(Co.Everything()) === ()
end

Test.@testset "Sample sets" begin
    cloud = Co.SampleSet(:cloud, Co.Threshold(:qc, >=(1e-6)))
    Test.@test cloud.name === :cloud
    Test.@test Co.condition_fields(cloud) === (:qc,)

    Test.@test Co.ALL_SET.name === :all
    Test.@test Co.ALL_SET.condition isa Co.Everything

    # a name must be appendable to a column after a double underscore
    Test.@test_throws ArgumentError Co.SampleSet(:not_a_name, Co.Everything())
    Test.@test_throws ArgumentError Co.SampleSet(:Cloud, Co.Everything())
    Test.@test_throws ArgumentError Co.SampleSet(Symbol("2cold"), Co.Everything())
    # :all means the unconditional set and nothing else
    Test.@test_throws ArgumentError Co.SampleSet(:all, Co.Threshold(:qc, >(0.0)))
end
