using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const T = MLCD.Targets
const F = MLCD.Features
const CI = MLCD.ClosureInputs

# This file's own constants. The seam holds none, so a provider has to bring them.
struct TargetStubThermo{FT} <: CI.AbstractThermodynamics
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    T0::FT
    e0::FT
    p0::FT
end

const TTP = TargetStubThermo(287.0, 461.5, 1004.0, 2.5e6, 273.16, 611.657, 1.0e5)

CI.exner(t::TargetStubThermo, p) = (p / t.p0)^(t.Rd / t.cp)
CI.liquid_temperature(t::TargetStubThermo, thetali, p) = thetali * CI.exner(t, p)
function CI.qsat_liquid(t::TargetStubThermo, T_, p)
    eps = t.Rd / t.Rv
    e = t.e0 * exp(-t.Lv / t.Rv * (1 / T_ - 1 / t.T0))
    return eps * e / (p - (1 - eps) * e)
end
CI.beta_liquid(t::TargetStubThermo, T_, p) = t.Lv * CI.qsat_liquid(t, T_, p) / (t.Rv * T_^2)
CI.lv_over_cp(t::TargetStubThermo) = t.Lv / t.cp

"A row carrying truth for every registered target."
function truth_row()
    p = 9.5e4
    thetali = 292.0
    Tl = CI.liquid_temperature(TTP, thetali, p)
    qs = CI.qsat_liquid(TTP, Tl, p)
    return (mean_p = p, mean_thetali = thetali, mean_qt = qs + 3.0e-4,
            m2_qt_qt = 4.0e-8, m2_qt_thetali = 1.0e-5, m2_thetali_thetali = 0.04,
            m2_w_w = 0.36,
            m2_qc_qc = 9.0e-11, m2_ql_ql = 4.0e-11, m2_qi_qi = 1.0e-11,
            m2_qc_w = 1.2e-6, m2_ql_w = 8.0e-7, m2_qi_w = -2.0e-7,
            m2_ql_qi = -1.0e-11, m2_qc_qt = 3.0e-10,
            n = 1000, n__cloud = 250, n__cloudfixed = 200, n__liquid = 180, n__ice = 90)
end

Test.@testset "A subgrid relation is a target and what a host carries is not" begin
    # conditional counts and condensate moments are the prediction
    for col in (:n__cloud, :n__cloudfixed, :n__liquid, :n__ice,
                :m2_qc_qc, :m2_ql_ql, :m2_qi_qi, :m2_qc_w, :m2_ql_w, :m2_ql_qi, :m2_qc_qt,
                :m3_ql_ql_ql)
        Test.@test T.admissible_target(col)
    end
    # a grid mean is carried by the host, condensate included
    for col in (:mean_qc, :mean_ql, :mean_qi, :mean_qt, :mean_thetali, :mean_w)
        Test.@test !T.admissible_target(col)
        Test.@test occursin("read rather than predicted", T.target_refusal_reason(col))
    end
    # a subgrid moment with no condensate in it is prognosed by a turbulence scheme
    for col in (:m2_qt_qt, :m2_w_w, :m2_qt_thetali, :m3_w_w_w, :m2_s_s)
        Test.@test !T.admissible_target(col)
        Test.@test occursin("read rather than predicted", T.target_refusal_reason(col))
    end
    # the window's own sample count weights the loss
    Test.@test !T.admissible_target(:n)
    Test.@test occursin("weights the loss", T.target_refusal_reason(:n))
    Test.@test !T.admissible_target(:extent_x)

    # the two rules are complements on the columns that matter, and neither claims both
    for col in (:mean_qc, :m2_qt_qt, :m2_w_w)
        Test.@test F.admissible_column(col) && !T.admissible_target(col)
    end
    for col in (:n__cloud, :m2_qc_qc, :m2_ql_w)
        Test.@test T.admissible_target(col) && !F.admissible_column(col)
    end
end

Test.@testset "A group predicting an input cannot be registered" begin
    err = try
        T.register_target!(T.TargetGroup(name = :bad, predicts = [:mean_qc], reads = [:mean_qc],
                                         kind = :spread, fn = (row, tp, coord) -> 1.0))
    catch e
        e
    end
    Test.@test err isa ArgumentError
    Test.@test occursin("mean_qc", err.msg)
    Test.@test !(:bad in T.registered_targets())

    # predicting something it never reads is incoherent
    Test.@test_throws ArgumentError T.TargetGroup(
        name = :incoherent, predicts = [:m2_qc_qc], reads = [:n], kind = :spread,
        fn = (row, tp, coord) -> 1.0)
    # predicting nothing is not a target
    Test.@test_throws ArgumentError T.TargetGroup(
        name = :empty, predicts = Symbol[], reads = [:n], kind = :spread,
        fn = (row, tp, coord) -> 1.0)
    # an unknown likelihood family is refused rather than defaulted
    Test.@test_throws ArgumentError T.TargetGroup(
        name = :odd, predicts = [:n__cloud], reads = [:n, :n__cloud], kind = :nonsense,
        fn = (row, tp, coord) -> 1.0)
    Test.@test_throws ArgumentError T.register_target!(T.TargetGroup(
        name = :cloud_fraction, predicts = [:n__cloud], reads = [:n, :n__cloud], kind = :fraction,
        fn = (row, tp, coord) -> 1.0))
end

Test.@testset "Every target matches a hand-computed value and respects its own bound" begin
    row = truth_row()
    coord = CI.saturation_coordinate(row, TTP)
    val(name) = T.target(name).fn(row, TTP, coord)

    Test.@test val(:cloud_fraction) ≈ 250 / 1000
    Test.@test val(:cloud_fraction_fixed) ≈ 200 / 1000
    Test.@test val(:a_liq) ≈ 180 / 1000
    Test.@test val(:a_ice) ≈ 90 / 1000
    Test.@test val(:sigma_qc) ≈ sqrt(9.0e-11) / coord.sigma_s
    Test.@test val(:sigma_ql) ≈ sqrt(4.0e-11) / coord.sigma_s
    Test.@test val(:sigma_qi) ≈ sqrt(1.0e-11) / coord.sigma_s
    Test.@test val(:r_w_qc) ≈ 1.2e-6 / (sqrt(0.36) * sqrt(9.0e-11))
    Test.@test val(:r_w_ql) ≈ 8.0e-7 / (sqrt(0.36) * sqrt(4.0e-11))
    Test.@test val(:r_w_qi) ≈ -2.0e-7 / (sqrt(0.36) * sqrt(1.0e-11))
    Test.@test val(:r_ql_qi) ≈ -1.0e-11 / (sqrt(4.0e-11) * sqrt(1.0e-11))
    Test.@test val(:r_qc_qt) ≈ 3.0e-10 / (sqrt(9.0e-11) * sqrt(4.0e-8))

    # the bounds the heads of §5 parameterise, holding on real truth
    for t in (:cloud_fraction, :cloud_fraction_fixed, :a_liq, :a_ice)
        Test.@test 0 <= val(t) <= 1
    end
    for t in (:sigma_qc, :sigma_ql, :sigma_qi)
        Test.@test val(t) >= 0
    end
    for t in (:r_w_qc, :r_w_ql, :r_w_qi, :r_ql_qi, :r_qc_qt)
        Test.@test abs(val(t)) <= 1
    end

    # a correlation is scale free: doubling the flux and its two spreads leaves it alone
    scaled = merge(row, (m2_qc_w = 2 * row.m2_qc_w, m2_qc_qc = 4 * row.m2_qc_qc))
    Test.@test T.target(:r_w_qc).fn(scaled, TTP, coord) ≈ val(:r_w_qc)
end

Test.@testset "A spec sizes the output and declares each likelihood" begin
    spec = T.TargetSpec(T.CONDENSATE_TARGETS)
    Test.@test length(spec.targets) == length(T.CONDENSATE_TARGETS)
    Test.@test T.target_names(spec) == collect(T.CONDENSATE_TARGETS)
    Test.@test T.target_kinds(spec) == [:fraction, :spread, :correlation, :correlation]
    Test.@test all(k -> k in T.TARGET_KINDS, T.target_kinds(spec))

    # the phase-resolved targets are deliberately not in the default set
    for t in (:a_liq, :a_ice, :sigma_ql, :sigma_qi, :r_w_ql, :r_w_qi, :r_ql_qi)
        Test.@test !(t in T.CONDENSATE_TARGETS)
    end

    Test.@test_throws ArgumentError T.TargetSpec(Symbol[])
    Test.@test_throws ArgumentError T.TargetSpec([:sigma_qc, :sigma_qc])
    Test.@test_throws ArgumentError T.TargetSpec([:not_a_target])

    # everything the spec is the truth for is a subgrid relation, which registration enforces
    Test.@test all(T.admissible_target, T.target_predicts(spec.targets))
end

Test.@testset "A row missing a target is masked, and the count carries the sampling error" begin
    spec = T.TargetSpec((:cloud_fraction, :sigma_qc, :sigma_ql, :r_w_qi))
    full = truth_row()
    # a source that prognoses no phases: total condensate only
    phaseless = Base.structdiff(full, NamedTuple{(:m2_ql_ql, :m2_qi_qi, :m2_qi_w, :m2_ql_w,
                                                  :m2_ql_qi, :n__liquid, :n__ice)})

    Y, valid, counts = T.build_targets([full, phaseless], spec, TTP)
    Test.@test size(Y) == (4, 2)
    Test.@test counts == [1000, 1000]

    Test.@test all(valid[:, 1])
    Test.@test valid[:, 2] == [true, true, false, false]
    Test.@test Y[3, 2] == 0.0
    Test.@test Y[4, 2] == 0.0
    # what is observed is unaffected by what is missing beside it
    Test.@test Y[1, 2] ≈ Y[1, 1]
    Test.@test Y[2, 2] ≈ Y[2, 1]

    # the binomial numerator is recoverable exactly, which is what the loss needs
    Test.@test Y[1, 1] * counts[1] == 250.0
    Test.@test Y[1, 1] * counts[1] == float(full.n__cloud)
end

Test.@testset "A row with no thermodynamics masks every target needing the deficit spread" begin
    spec = T.TargetSpec((:cloud_fraction, :sigma_qc, :r_w_qc))
    bare = (n = 500, n__cloud = 100, m2_qc_qc = 9.0e-11, m2_qc_w = 1.2e-6, m2_w_w = 0.36)

    Y, valid, counts = T.build_targets([bare], spec, TTP)
    # the fraction and the correlation need no saturation coordinate; the spread does
    Test.@test valid[:, 1] == [true, false, true]
    Test.@test Y[1, 1] ≈ 100 / 500
    Test.@test counts == [500]
end
