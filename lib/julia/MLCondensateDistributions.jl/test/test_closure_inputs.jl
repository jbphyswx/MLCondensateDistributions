using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const CI = MLCD.ClosureInputs
const Cl = MLCD.Closures

# This file's own constants. The seam holds none, so a provider has to bring them.
struct StubThermo{FT} <: CI.AbstractThermodynamics
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    Ls::FT
    T0::FT
    e0::FT
    p0::FT
end

const TP = StubThermo(287.0, 461.5, 1004.0, 2.5e6, 2.834e6, 273.16, 611.657, 1.0e5)

CI.exner(t::StubThermo, p) = (p / t.p0)^(t.Rd / t.cp)
CI.liquid_temperature(t::StubThermo, thetali, p) = thetali * CI.exner(t, p)
_esat(t::StubThermo, L, T) = t.e0 * exp(-L / t.Rv * (1 / T - 1 / t.T0))
function CI.qsat_liquid(t::StubThermo, T, p)
    eps = t.Rd / t.Rv
    e = _esat(t, t.Lv, T)
    return eps * e / (p - (1 - eps) * e)
end
function CI.qsat_ice(t::StubThermo, T, p)
    eps = t.Rd / t.Rv
    e = _esat(t, t.Ls, T)
    return eps * e / (p - (1 - eps) * e)
end
CI.beta_liquid(t::StubThermo, T, p) = t.Lv * CI.qsat_liquid(t, T, p) / (t.Rv * T^2)
CI.lv_over_cp(t::StubThermo) = t.Lv / t.cp
CI.eta_liquid_ice(t::StubThermo, T) = exp((t.Ls - t.Lv) / t.Rv * (1 / T - 1 / t.T0))
CI.squires_a0(t::StubThermo, T, p) =
    Cl.squires_coefficient(g = 9.81, Lv = t.Lv, cp = t.cp, Rv = t.Rv, Rd = t.Rd, T = T)
CI.constant_provenance(::StubThermo) = Dict("source" => "test_closure_inputs.jl")

"A row carrying every column the warm closures and ADG1 read."
function full_row()
    p = 9.5e4
    thetali = 292.0
    Tl = CI.liquid_temperature(TP, thetali, p)
    qs = CI.qsat_liquid(TP, Tl, p)
    return (mean_p = p, mean_ta = Tl, mean_thetali = thetali, mean_qt = qs + 3.0e-4,
            mean_w = 0.05, mean_s = 1.0e-4,
            m2_qt_qt = 4.0e-8, m2_qt_thetali = 1.0e-5, m2_thetali_thetali = 0.04,
            m2_w_w = 0.36, m3_w_w_w = 0.12,
            m2_qt_w = 1.0e-5, m2_thetali_w = -0.02,
            m2_s_s = 2.5e-8, m3_s_s_s = 5.0e-13, m2_s_w = 1.5e-5,
            n = 1024, n__cloud = 300)
end

Test.@testset "The saturation coordinate is built from the row's own moments" begin
    row = full_row()
    c = CI.saturation_coordinate(row, TP)

    Test.@test c.sbar ≈ c.a_L * (row.mean_qt - CI.qsat_liquid(TP, row.mean_ta, row.mean_p))
    Test.@test 0 < c.a_L < 1
    Test.@test c.exner ≈ CI.exner(TP, row.mean_p)
    # the spread is the linear combination of this row's three second moments, not anything stored
    Test.@test c.sigma_s ≈ Cl.sigma_saturation_deficit(c.a_L, c.beta, c.exner,
                                                       row.m2_qt_qt, row.m2_qt_thetali,
                                                       row.m2_thetali_thetali)
    Test.@test c.Q1 ≈ c.sbar / c.sigma_s
    Test.@test c.skewness_s ≈ row.m3_s_s_s / row.m2_s_s^(3 // 2)

    # skewness_from = :none omits it rather than inventing one
    c2 = CI.saturation_coordinate(row, TP; skewness_from = :none)
    Test.@test !haskey(c2, :skewness_s)
    Test.@test c2.sbar == c.sbar
    Test.@test_throws ArgumentError CI.saturation_coordinate(row, TP; skewness_from = :guess)

    # a row with no pressure cannot place any thermodynamic quantity
    Test.@test_throws ArgumentError CI.saturation_coordinate((mean_qt = 0.01,), TP)
end

Test.@testset "Every closure a full row can feed is evaluable from it" begin
    row = full_row()
    for c in (Cl.SommeriaDeardorff(), Cl.Larson2001(), Cl.Naumann2013(), Cl.ADG1(), Cl.lmdz_ramp(),
              Cl.CuijpersBechtoldFlux(), Cl.NaumannFlux())
        inp = CI.closure_inputs(row, c, TP)
        Test.@test Cl.can_evaluate(c, inp)
        Test.@test Cl.evaluate(c, inp) isa NamedTuple
    end

    # the ADG1 inputs are read straight through the Schema accessors
    inp = CI.closure_inputs(row, Cl.ADG1(), TP)
    Test.@test inp.m2_w_w == row.m2_w_w
    Test.@test inp.m3_w_w_w == row.m3_w_w_w
    Test.@test inp.m2_thetali_w == row.m2_thetali_w
    # the flux closures get the conditional count as a fraction, and the deficit flux
    fi = CI.closure_inputs(row, Cl.CuijpersBechtoldFlux(), TP)
    Test.@test fi.cloud_fraction ≈ row.n__cloud / row.n
    Test.@test fi.flux_ws == row.m2_s_w
end

Test.@testset "An input the row cannot supply is absent, never invented" begin
    row = full_row()

    # drop the third moment of s: the double Gaussians stop being evaluable, the single one does not
    thin = Base.structdiff(row, (m3_s_s_s = nothing,))
    Test.@test !haskey(thin, :m3_s_s_s)
    Test.@test Cl.can_evaluate(Cl.SommeriaDeardorff(), CI.closure_inputs(thin, Cl.SommeriaDeardorff(), TP))
    for c in (Cl.Larson2001(), Cl.Naumann2013())
        inp = CI.closure_inputs(thin, c, TP)
        Test.@test !haskey(inp, :skewness_s)
        Test.@test !Cl.can_evaluate(c, inp)
        Test.@test :skewness_s in Cl.missing_inputs(c, inp)
        # and asking anyway throws rather than returning a plausible number
        Test.@test_throws ArgumentError Cl.evaluate(c, inp)
    end

    # with no conditional count there is no cloud fraction to report
    nocloud = Base.structdiff(row, (n__cloud = nothing,))
    Test.@test !haskey(CI.closure_inputs(nocloud, Cl.CuijpersBechtoldFlux(), TP), :cloud_fraction)

    # the mixed-phase closures need providers and declared constants, so a bare row cannot feed them
    for c in (Cl.KorolevFieldActivation(), Cl.FieldFurtado())
        inp = CI.closure_inputs(row, c, TP)
        Test.@test !Cl.can_evaluate(c, inp)
    end
    # every value that does come back is finite: nothing is a sentinel standing in for a real number
    for c in (Cl.SommeriaDeardorff(), Cl.Larson2001(), Cl.ADG1(), Cl.KorolevFieldActivation())
        for v in values(CI.closure_inputs(row, c, TP))
            Test.@test v isa Real && isfinite(v)
        end
    end
end

Test.@testset "input_report says what is resolved and what is not" begin
    row = full_row()
    rep = CI.input_report(row, Cl.FieldFurtado(), TP)
    Test.@test [r.input for r in rep] == Cl.required_inputs(Cl.FieldFurtado())

    got = Dict(r.input => r.resolved for r in rep)
    # these come from the row and the provider
    Test.@test got[:a0] && got[:w] && got[:sigma_w] && got[:qsi] && got[:s_iw]
    # these need providers or a decided constant, and are honestly reported as absent
    Test.@test !got[:tau_p]
    Test.@test !got[:tau_d]

    # b_i_star has no route at all, so it can only be supplied explicitly
    kf = CI.input_report(row, Cl.KorolevFieldActivation(), TP)
    Test.@test !Dict(r.input => r.resolved for r in kf)[:b_i_star]
    with = CI.closure_inputs(row, Cl.KorolevFieldActivation(), TP;
                             extra = (b_i_star = 1.0e-4, ni = 1.0e4, radius_i = 2.0e-5))
    Test.@test Cl.can_evaluate(Cl.KorolevFieldActivation(), with)
    Test.@test Cl.evaluate(Cl.KorolevFieldActivation(), with).threshold_velocity > 0
end

Test.@testset "The deficit flux has two named definitions and says which was used" begin
    row = full_row()
    direct = CI.closure_inputs(row, Cl.CuijpersBechtoldFlux(), TP; flux_ws_from = :s)
    lin = CI.closure_inputs(row, Cl.CuijpersBechtoldFlux(), TP; flux_ws_from = :linearised)

    Test.@test direct.flux_ws == row.m2_s_w
    c = CI.saturation_coordinate(row, TP)
    Test.@test lin.flux_ws ≈ c.a_L * (row.m2_qt_w - c.beta * c.exner * row.m2_thetali_w)
    # they are different numbers, which is why the choice is named rather than implicit
    Test.@test direct.flux_ws != lin.flux_ws
    Test.@test CI.saturation_coordinate(row, TP).from.pressure === :mean_p
end

Test.@testset "A provider that implements nothing throws rather than defaulting" begin
    struct Bare <: CI.AbstractThermodynamics end
    Test.@test_throws MethodError CI.exner(Bare(), 1.0e5)
    Test.@test_throws MethodError CI.lv_over_cp(Bare())
    Test.@test_throws MethodError CI.qsat_liquid(Bare(), 290.0, 1.0e5)

    struct BareIce <: CI.AbstractIceRelaxation end
    Test.@test_throws MethodError CI.phase_relaxation_time(BareIce(), full_row())
    struct BareTurb <: CI.AbstractTurbulenceScales end
    Test.@test_throws MethodError CI.dissipation_rate(BareTurb(), full_row())
end
