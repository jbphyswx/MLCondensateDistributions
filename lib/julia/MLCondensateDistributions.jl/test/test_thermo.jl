using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const TH = MLCD.Thermo

# A parameter set for these tests only. Core ships none: a source supplies the values its own model used.
const P = TH.ThermoParams(Rd = 287.0, Rv = 461.5, cp = 1004.0, Lv = 2.5e6, Ls = 2.834e6,
                          T0 = 273.16, e0 = 611.2, p0 = 1.0e5)

Test.@testset "ThermoParams has no default and rejects nonsense" begin
    Test.@test_throws UndefKeywordError TH.ThermoParams()
    Test.@test_throws UndefKeywordError TH.ThermoParams(Rd = 287.0)
    Test.@test_throws ArgumentError TH.ThermoParams(Rd = -287.0, Rv = 461.5, cp = 1004.0, Lv = 2.5e6,
                                                    Ls = 2.834e6, T0 = 273.16, e0 = 611.2, p0 = 1.0e5)
    Test.@test TH.epsilon(P) ≈ 287.0 / 461.5
end

Test.@testset "Saturation vapour pressure" begin
    # at the reference temperature both phases return the reference pressure
    Test.@test TH.esat_liquid(P, P.T0) ≈ P.e0
    Test.@test TH.esat_ice(P, P.T0) ≈ P.e0
    # and both increase with temperature
    Test.@test TH.esat_liquid(P, 300.0) > TH.esat_liquid(P, 280.0) > TH.esat_liquid(P, 260.0)
    # ice is drier than liquid below freezing, and wetter above (the curves cross at T0)
    Test.@test TH.esat_ice(P, 253.0) < TH.esat_liquid(P, 253.0)
    Test.@test TH.esat_ice(P, 290.0) > TH.esat_liquid(P, 290.0)
end

Test.@testset "eta is exactly the ratio of the two curves" begin
    for T in (233.0, 253.0, 263.15, 273.16, 290.0)
        Test.@test TH.eta_liquid_ice(P, T) ≈ TH.esat_liquid(P, T) / TH.esat_ice(P, T)
    end
    Test.@test TH.eta_liquid_ice(P, P.T0) ≈ 1.0
    # S_iw = eta - 1 is the ice supersaturation at water saturation: positive when supercooled
    Test.@test TH.eta_liquid_ice(P, 253.0) - 1 > 0
    Test.@test TH.eta_liquid_ice(P, 253.0) > TH.eta_liquid_ice(P, 268.0) > 1
end

Test.@testset "Saturation specific humidity" begin
    Test.@test TH.qsat_from_esat(P, 0.0, 1.0e5) == 0.0
    q = TH.qsat_liquid(P, 293.0, 95000.0)
    # a smoke band: a unit slip or a sign flip leaves this range immediately
    Test.@test 0.013 < q < 0.018
    # drier when colder, drier when the total pressure is higher
    Test.@test TH.qsat_liquid(P, 283.0, 95000.0) < q
    Test.@test TH.qsat_liquid(P, 293.0, 1.05e5) < q
    Test.@test TH.qsat_ice(P, 253.0, 95000.0) < TH.qsat_liquid(P, 253.0, 95000.0)
end

Test.@testset "dqsat_dT is the exact derivative of qsat" begin
    for (T, pr) in ((253.0, 80000.0), (273.16, 95000.0), (293.0, 1.0e5))
        h = 1.0e-4
        fd_liq = (TH.qsat_liquid(P, T + h, pr) - TH.qsat_liquid(P, T - h, pr)) / (2h)
        fd_ice = (TH.qsat_ice(P, T + h, pr) - TH.qsat_ice(P, T - h, pr)) / (2h)
        Test.@test TH.dqsat_dT_liquid(P, T, pr) ≈ fd_liq rtol = 1e-6
        Test.@test TH.dqsat_dT_ice(P, T, pr) ≈ fd_ice rtol = 1e-6
    end
end

Test.@testset "The closure coefficient is the mixing-ratio form, not the exact derivative" begin
    for (T, pr) in ((253.0, 80000.0), (293.0, 1.0e5))
        beta = TH.beta_mixing_ratio_liquid(P, T, pr)
        exact = TH.dqsat_dT_liquid(P, T, pr)
        e = TH.esat_liquid(P, T)
        # they differ by exactly the factor the paper's form omits
        Test.@test exact / beta ≈ pr / (pr - (1 - TH.epsilon(P)) * e)
        Test.@test beta < exact
        # and that factor is within a couple of percent, so the two agree closely
        Test.@test isapprox(beta, exact; rtol = 0.02)
    end
    # saturation_deficit reports the paper's coefficient
    _, _, beta = TH.saturation_deficit(P, 0.016, 293.0, 95000.0)
    Test.@test beta ≈ TH.beta_mixing_ratio_liquid(P, 293.0, 95000.0)
    Test.@test beta != TH.dqsat_dT_liquid(P, 293.0, 95000.0)
end

Test.@testset "Exner and liquid water temperature" begin
    Test.@test TH.exner(P, P.p0) ≈ 1.0
    Test.@test TH.exner(P, 5.0e4) < 1.0
    Test.@test TH.temperature_from_thetal(P, 300.0, P.p0) ≈ 300.0
    Test.@test TH.temperature_from_thetal(P, 300.0, 5.0e4) < 300.0
end

Test.@testset "Saturation deficit" begin
    pr, Tl = 95000.0, 293.0
    qs = TH.qsat_liquid(P, Tl, pr)

    # subsaturated gives s < 0, supersaturated s > 0, and exactly saturated s == 0
    Test.@test TH.saturation_deficit(P, qs - 0.002, Tl, pr)[1] < 0
    Test.@test TH.saturation_deficit(P, qs, Tl, pr)[1] ≈ 0 atol = 1e-18
    s, a_L, beta = TH.saturation_deficit(P, qs + 0.002, Tl, pr)
    Test.@test s > 0
    # a_L damps the excess: for s > 0, s approximates the condensate and is below the raw excess
    Test.@test 0 < a_L < 1
    Test.@test s < 0.002
    Test.@test s ≈ a_L * 0.002
    # beta is the closure's coefficient, reported so sigma_s uses the same number
    Test.@test beta ≈ TH.beta_mixing_ratio_liquid(P, Tl, pr)
    # colder air condenses a larger share of a given excess
    Test.@test TH.saturation_deficit(P, TH.qsat_liquid(P, 263.0, pr) + 0.002, 263.0, pr)[2] > a_L
end

Test.@testset "sigma of the saturation deficit" begin
    _, a_L, beta = TH.saturation_deficit(P, 0.016, 293.0, 95000.0)
    Pi = TH.exner(P, 95000.0)

    # no variance in, no variance out
    Test.@test TH.sigma_saturation_deficit(a_L, beta, Pi, 0.0, 0.0, 0.0) == 0.0
    # with no temperature variance it reduces to a_L * std(qt)
    Test.@test TH.sigma_saturation_deficit(a_L, beta, Pi, 4.0e-8, 0.0, 0.0) ≈ a_L * sqrt(4.0e-8)
    # a positive qt-thetal covariance cancels part of the deficit variance
    hi = TH.sigma_saturation_deficit(a_L, beta, Pi, 4.0e-8, 0.0, 0.04)
    lo = TH.sigma_saturation_deficit(a_L, beta, Pi, 4.0e-8, 1.0e-5, 0.04)
    Test.@test lo < hi
    # the linearised form can go negative on inconsistent moments; it clamps rather than returning NaN
    Test.@test TH.sigma_saturation_deficit(a_L, beta, Pi, 0.0, 1.0, 0.0) == 0.0
    Test.@test !isnan(TH.sigma_saturation_deficit(a_L, beta, Pi, 0.0, 1.0, 0.0))
end
