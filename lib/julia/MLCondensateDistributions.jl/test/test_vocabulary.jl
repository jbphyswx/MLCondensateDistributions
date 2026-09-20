using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test
using TOML: TOML

const V = MLCD.Vocabulary
const Q = MLCD.Quantities
const C = MLCD.Conditions
const S = MLCD.Schema

# Reconstruct the typed quantity a fixture case describes.
function fixture_quantity(case::AbstractDict)
    kind = case["kind"]
    kind == "count"    && return Q.SampleCount()
    kind == "mean"     && return Q.Mean(Symbol(case["field"]))
    kind == "moment"   && return Q.Moment(Tuple(Symbol.(case["fields"])))
    kind == "extremum" && return Q.Extremum(Symbol(case["field"]), Symbol(case["which"]))
    error("fixture names an unknown quantity kind \"$kind\"")
end

Test.@testset "Vocabulary" begin
    Test.@test V.field(:qt).unit == "kg kg-1"
    Test.@test V.field(:thetali).kind === :thermo
    Test.@test V.isregistered(:w)
    Test.@test !V.isregistered(:theta_l)

    # a name with an underscore would make a column ambiguous
    Test.@test_throws ArgumentError V.Field(:theta_l, "K", "x", :thermo)
    Test.@test_throws ArgumentError V.Field(:Qt, "K", "x", :thermo)
    Test.@test_throws ArgumentError V.Field(:qt, "", "x", :thermo)
    Test.@test_throws ArgumentError V.Field(:qt, "K", "x", :nonsense)

    # re-registering the same name with different attributes is a conflict, not a silent overwrite
    Test.@test V.register_field!(V.Field(:qt, "kg kg-1", "total water specific humidity", :thermo)).name === :qt
    Test.@test_throws ArgumentError V.register_field!(V.Field(:qt, "g kg-1", "total water", :thermo))

    err = try V.field(:nope) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("qt", err.msg)
end

Test.@testset "Quantities" begin
    # factors are stored sorted, so one moment has one representation
    Test.@test Q.Moment(:w, :thetali, :w) === Q.Moment(:thetali, :w, :w)
    Test.@test Q.Moment(:w, :thetali, :w).fields == (:thetali, :w, :w)
    Test.@test Q.order(Q.Moment(:w, :w, :w)) == 3
    Test.@test Q.Variance(:qt) === Q.Moment(:qt, :qt)
    Test.@test Q.Covariance(:w, :qt) === Q.Covariance(:qt, :w)
    Test.@test Q.fields_of(Q.SampleCount()) == ()

    # a first central moment is identically zero
    Test.@test_throws ArgumentError Q.Moment((:w,))
    # unregistered fields cannot enter a quantity
    Test.@test_throws ArgumentError Q.Mean(:nope)
    Test.@test_throws ArgumentError Q.Moment(:w, :nope)
    Test.@test_throws ArgumentError Q.Extremum(:w, :middle)
end

Test.@testset "Schema names against the cross-language fixture" begin
    fixture = TOML.parsefile(joinpath(@__DIR__, "fixtures", "column_names.toml"))
    Test.@test fixture["schema_version"] == S.SCHEMA_VERSION
    Test.@test fixture["moment_convention"] == S.MOMENT_CONVENTION

    for case in fixture["cases"]
        q = fixture_quantity(case)
        set = Symbol(case["set"])
        expected = Symbol(case["column"])
        Test.@test S.column_name(q, set) === expected
        # and the projection inverts
        back_q, back_set = S.parse_column(expected)
        Test.@test back_q == q
        Test.@test back_set === set
        Test.@test S.column_name(back_q, back_set) === expected
    end

    for bad in fixture["rejected_columns"]
        Test.@test_throws ArgumentError S.parse_column(bad)
    end
end

Test.@testset "Schema accessors" begin
    row = (; n = 400, n__cloud = 50,
           m2_qt_qt = 4.0, m2_w_w = 9.0, m2_u_u = 1.0, m2_v_v = 2.0,
           m2_qt_w = 3.0, m3_w_w_w = 54.0)

    Test.@test S.variance(row, :qt) == 4.0
    Test.@test S.standard_deviation(row, :qt) == 2.0
    Test.@test S.covariance(row, :w, :qt) == 3.0
    Test.@test S.covariance(row, :qt, :w) == 3.0
    Test.@test S.correlation(row, :qt, :w) == 3.0 / sqrt(4.0 * 9.0)
    Test.@test S.skewness(row, :w) == 54.0 / 27.0
    Test.@test S.tke(row) == (1.0 + 2.0 + 9.0) / 2
    Test.@test S.sample_fraction(row, :cloud) == 50 / 400

    # a missing column names itself rather than failing obscurely
    err = try S.variance(row, :ql) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("m2_ql_ql", err.msg)
end

Test.@testset "quantity_columns" begin
    qs = [Q.SampleCount(), Q.Mean(:qt), Q.Variance(:w), Q.Moment(:w, :w, :w)]
    sets = [C.ALL_SET, C.SampleSet(:cloud, C.Threshold(:qc, >=(1e-6)))]
    cols = S.quantity_columns(qs, sets)
    Test.@test cols == [:n, :mean_qt, :m2_w_w, :m3_w_w_w,
                        :n__cloud, :mean_qt__cloud, :m2_w_w__cloud, :m3_w_w_w__cloud]
    Test.@test length(unique(cols)) == length(cols)
end
