using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Cl = MLCD.Closures

Test.@testset "A closure refuses to run on inputs it does not have" begin
    sd = Cl.SommeriaDeardorff()
    Test.@test Cl.required_inputs(sd) == [:sbar, :sigma_s]
    Test.@test Cl.can_evaluate(sd, (sbar = 0.0, sigma_s = 1.0))
    Test.@test !Cl.can_evaluate(sd, (sbar = 0.0,))
    Test.@test Cl.missing_inputs(sd, (sbar = 0.0,)) == [:sigma_s]

    err = try Cl.evaluate(sd, (sbar = 0.0,)) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("sigma_s", err.msg)
    Test.@test occursin("No default is substituted", err.msg)

    Test.@test_throws ArgumentError Cl.evaluate(sd, (sbar = 0.0, sigma_s = 0.0))
    Test.@test_throws ArgumentError Cl.evaluate(sd, (sbar = 0.0, sigma_s = -1.0))
end

Test.@testset "Single Gaussian" begin
    # exactly saturated in the mean: half the box is cloudy and ql/sigma is the normal density at zero
    C, q = Cl.gaussian_cloud(0.0)
    Test.@test C ≈ 0.5
    Test.@test q ≈ 1 / sqrt(2 * pi)

    # deep in the tails the limits are clean
    Test.@test Cl.gaussian_cloud(-8.0)[1] ≈ 0 atol = 1e-12
    Test.@test Cl.gaussian_cloud(-8.0)[2] ≈ 0 atol = 1e-12
    Test.@test Cl.gaussian_cloud(8.0)[1] ≈ 1 atol = 1e-12
    # far into saturation every parcel is cloudy and the condensate is the mean deficit
    Test.@test Cl.gaussian_cloud(8.0)[2] ≈ 8.0 rtol = 1e-9

    # cloud fraction is monotone in the normalised deficit
    Test.@test issorted([Cl.gaussian_cloud(q)[1] for q in -4:0.5:4])

    # ql is the integral of s over the saturated tail: check against quadrature
    for Q1 in (-2.0, -0.5, 0.0, 1.0, 3.0)
        h, hi = 1e-4, 12.0
        grid = Q1:h:hi
        pdf(x) = exp(-(x - Q1)^2 / 2) / sqrt(2 * pi)
        # integrate s * p(s) over s > 0 in units of sigma
        s = 0.0:h:hi
        quad_C = sum(exp(-(x - Q1)^2 / 2) / sqrt(2 * pi) * h for x in s)
        quad_q = sum(x * exp(-(x - Q1)^2 / 2) / sqrt(2 * pi) * h for x in s)
        Cc, qq = Cl.gaussian_cloud(Q1)
        Test.@test Cc ≈ quad_C rtol = 1e-3
        Test.@test qq ≈ quad_q rtol = 1e-3
    end

    # the closure scales ql by sigma
    r = Cl.evaluate(Cl.SommeriaDeardorff(), (sbar = 0.0, sigma_s = 2.0e-4))
    Test.@test r.Q1 == 0.0
    Test.@test r.cloud_fraction ≈ 0.5
    Test.@test r.ql ≈ 2.0e-4 / sqrt(2 * pi)
    Test.@test r.skewness == 0.0
end

Test.@testset "The saturation-deficit coordinate" begin
    # the test supplies qsat and beta; the module holds no thermodynamic constant and no saturation curve
    qsat, beta, lv_over_cp = 0.0155, 1.0e-3, 2.5e6 / 1004.0
    s, a_L = Cl.saturation_deficit(0.016, qsat, beta, lv_over_cp)
    Test.@test a_L ≈ 1 / (1 + lv_over_cp * beta)
    Test.@test 0 < a_L < 1
    Test.@test s ≈ a_L * (0.016 - qsat)
    # exactly saturated in the mean gives a vanishing deficit; subsaturated gives a negative one
    Test.@test Cl.saturation_deficit(qsat, qsat, beta, lv_over_cp)[1] == 0.0
    Test.@test Cl.saturation_deficit(qsat - 0.002, qsat, beta, lv_over_cp)[1] < 0
    # a stronger Clausius-Clapeyron response damps the deficit
    Test.@test Cl.saturation_deficit(0.016, qsat, 2 * beta, lv_over_cp)[2] < a_L

    exner = 0.97
    Test.@test Cl.sigma_saturation_deficit(a_L, beta, exner, 0.0, 0.0, 0.0) == 0.0
    # qt variance alone is scaled by a_L
    Test.@test Cl.sigma_saturation_deficit(a_L, beta, exner, 4.0e-8, 0.0, 0.0) ≈ a_L * sqrt(4.0e-8)
    # a positive qt-thetali covariance cancels part of the spread
    hi = Cl.sigma_saturation_deficit(a_L, beta, exner, 4.0e-8, 0.0, 0.04)
    lo = Cl.sigma_saturation_deficit(a_L, beta, exner, 4.0e-8, 1.0e-5, 0.04)
    Test.@test lo < hi
    # moments that drive the linearised variance negative clamp to zero, never to NaN
    z = Cl.sigma_saturation_deficit(a_L, beta, exner, 0.0, 1.0, 0.0)
    Test.@test z == 0.0
    Test.@test !isnan(z)
end

Test.@testset "Double Gaussian reduces to the single Gaussian at zero skewness" begin
    for c in (Cl.Larson2001(), Cl.Naumann2013()), Q1 in (-2.0, -0.5, 0.0, 1.5)
        dg = Cl.evaluate(c, (sbar = Q1 * 1e-4, sigma_s = 1e-4, skewness_s = 0.0))
        sd = Cl.evaluate(Cl.SommeriaDeardorff(), (sbar = Q1 * 1e-4, sigma_s = 1e-4))
        Test.@test dg.cloud_fraction ≈ sd.cloud_fraction
        Test.@test dg.ql ≈ sd.ql
    end
end

Test.@testset "Double Gaussian width closures" begin
    # at zero skewness both components have the grid width
    for c in (Cl.Larson2001(), Cl.Naumann2013())
        r1, r2 = Cl.width_ratios(c, 0.0)
        Test.@test r1 ≈ 1.0
        Test.@test r2 ≈ 1.0
    end
    # positive skewness widens the upper component and narrows the lower
    for c in (Cl.Larson2001(), Cl.Naumann2013())
        r1, r2 = Cl.width_ratios(c, 1.5)
        Test.@test r1 > 1 > r2 > 0
    end
    # the two refits differ, which is the point of having both
    Test.@test Cl.width_ratios(Cl.Larson2001(), 1.5) != Cl.width_ratios(Cl.Naumann2013(), 1.5)
    # the coefficients are fields, so a refit needs no new type
    Test.@test Cl.width_ratios(Cl.Larson2001(gamma = 0.0), 1.5) == (1.0, 1.0)
    # and the element type follows them
    Test.@test Cl.Larson2001(alpha = 2.0f0, gamma = 0.6f0) isa Cl.Larson2001{Float32}
    Test.@test Cl.Naumann2013() isa Cl.Naumann2013{Float64}
    Test.@test Cl.Larson2001() isa Cl.AbstractDoubleGaussian
end

Test.@testset "Double Gaussian at finite skewness" begin
    for c in (Cl.Larson2001(), Cl.Naumann2013())
        r = Cl.evaluate(c, (sbar = -1e-4, sigma_s = 1e-4, skewness_s = 1.2))
        Test.@test 0 < r.weight < 1
        Test.@test 0 <= r.cloud_fraction <= 1
        Test.@test r.ql >= 0
        Test.@test r.s1 > r.s2                       # the convention is s1 above s2
        Test.@test r.sigma1 > 0 && r.sigma2 > 0
        # the solved weight satisfies the skewness constraint it was solved from
        ratios = Cl.width_ratios(c, 1.2)
        Test.@test abs(Cl._skew_residual(r.weight, 1.2, ratios...)) < 1e-5
    end

    # a skewed subsaturated box is cloudier than a symmetric one: the positive tail reaches saturation
    sym  = Cl.evaluate(Cl.Naumann2013(), (sbar = -2e-4, sigma_s = 1e-4, skewness_s = 0.0))
    skew = Cl.evaluate(Cl.Naumann2013(), (sbar = -2e-4, sigma_s = 1e-4, skewness_s = 2.0))
    Test.@test skew.cloud_fraction > sym.cloud_fraction
end

Test.@testset "Precision does not change which mixtures are admissible" begin
    # the weight domain carries the width ratios' own type
    Test.@test Cl._weight_domain(1.3f0, 0.7f0) isa Tuple{Float32,Float32}
    Test.@test Cl._weight_domain(1.3, 0.7) isa Tuple{Float64,Float64}

    g4 = (0.73, 0.46, 0.78, 0.73)
    pairs = ((Cl.Larson2001(alpha = 2.0, gamma = 0.6), Cl.Larson2001(alpha = 2.0f0, gamma = 0.6f0)),
             (Cl.Naumann2013(alpha = 2.0, gamma = g4),
              Cl.Naumann2013(alpha = 2.0f0, gamma = Float32.(g4))))
    for (c64, c32) in pairs, sk in (-2.0, -1.2, -0.4, 0.4, 0.8, 1.2, 2.0)
        w64 = Cl._solve_weight(sk, Cl.width_ratios(c64, sk)...)
        w32 = Cl._solve_weight(Float32(sk), Cl.width_ratios(c32, Float32(sk))...)
        Test.@test (w32 === nothing) == (w64 === nothing)
        w64 === nothing && continue
        Test.@test w32 ≈ w64 rtol = 1.0e-3
        # and the whole closure runs, at its own precision, on inputs of that precision
        r = Cl.evaluate(c32, (sbar = -1.0f-4, sigma_s = 1.0f-4, skewness_s = Float32(sk)))
        Test.@test 0 < r.weight < 1
        Test.@test 0 <= r.cloud_fraction <= 1
        Test.@test r.s1 > r.s2
    end
end

Test.@testset "Liquid water flux" begin
    cb, nf = Cl.CuijpersBechtoldFlux(), Cl.NaumannFlux()
    # unity factor on the saturated side, for both forms
    Test.@test Cl.flux_factor(cb, (Q1 = 0.5,)) == 1.0
    Test.@test Cl.flux_factor(nf, (Q1 = 0.5, skewness_s = 1.0)) == 1.0
    # and an enhancement on the subsaturated side
    Test.@test Cl.flux_factor(cb, (Q1 = -1.0,)) ≈ exp(1.4)
    Test.@test Cl.flux_factor(nf, (Q1 = -1.0, skewness_s = 0.0)) ≈ 1.5 + 1
    Test.@test Cl.flux_factor(nf, (Q1 = -2.0, skewness_s = 0.8)) ≈ 1.5 * exp(0.25 * 0.8) * 4 + 1
    # coefficients are fields
    Test.@test Cl.flux_factor(Cl.CuijpersBechtoldFlux(decay = 0.0), (Q1 = -1.0,)) == 1.0

    r = Cl.evaluate(cb, (Q1 = -1.0, cloud_fraction = 0.25, flux_ws = 2.0e-5))
    Test.@test r.F ≈ exp(1.4)
    Test.@test r.flux_wql ≈ exp(1.4) * 0.25 * 2.0e-5

    # below the floor the flux is taken as zero rather than extrapolated
    Test.@test Cl.evaluate(cb, (Q1 = -5.0, cloud_fraction = 0.1, flux_ws = 1.0)).flux_wql == 0.0

    # each form declares only what it reads, so cb95 never asks for a skewness
    Test.@test !(:skewness_s in Cl.required_inputs(cb))
    Test.@test :skewness_s in Cl.required_inputs(nf)
    # and the one that does read it refuses to run without it
    Test.@test_throws ArgumentError Cl.evaluate(nf, (Q1 = -1.0, cloud_fraction = 0.25, flux_ws = 2.0e-5))
end

Test.@testset "ADG1" begin
    adg = Cl.ADG1()
    Test.@test sort(Cl.required_inputs(adg)) ==
        sort([:m2_w_w, :m3_w_w_w, :m2_thetali_thetali, :m2_qt_qt, :m2_thetali_w, :m2_qt_w])

    # symmetric vertical velocity splits the mixture evenly
    Test.@test Cl.adg1_weight(0.0, 0.4) ≈ 0.5
    # and skewness drives the weight down, the updraught becoming the rarer, stronger component
    Test.@test Cl.adg1_weight(1.0, 0.4) < 0.5
    Test.@test Cl.adg1_weight(3.0, 0.4) < Cl.adg1_weight(1.0, 0.4)
    Test.@test 0 < Cl.adg1_weight(3.0, 0.4) < 1

    input = (m2_w_w = 0.36, m3_w_w_w = 0.0, m2_thetali_thetali = 0.04,
             m2_qt_qt = 4.0e-8, m2_thetali_w = -0.02, m2_qt_w = 1.0e-5)
    r = Cl.evaluate(adg, input)
    Test.@test r.Sk_w == 0.0
    Test.@test r.weight ≈ 0.5
    # at zero skewness the two components sit symmetrically about the mean
    Test.@test r.w1 ≈ -r.w2
    Test.@test r.w1 ≈ sqrt(1 - 0.4^2)
    # the qt skewness is the assumed multiple of the w skewness
    Test.@test r.Sk_qt ≈ 1.2 * r.Sk_w
    # tke is three halves the vertical velocity variance
    Test.@test r.tke ≈ 1.5 * 0.36

    # a positive w-thetal flux puts the warm air in the updraught component
    skewed = Cl.evaluate(adg, merge(input, (m3_w_w_w = 0.2,)))
    Test.@test skewed.weight < 0.5
    Test.@test skewed.w1 > 0 > skewed.w2
    Test.@test skewed.Sk_w ≈ 0.2 / 0.36^1.5

    Test.@test_throws ArgumentError Cl.evaluate(adg, merge(input, (m2_w_w = 0.0,)))
    Test.@test_throws ArgumentError Cl.evaluate(adg, merge(input, (m2_qt_qt = 0.0,)))
    Test.@test_throws ArgumentError Cl.ADG1(sigma_w_ratio = 1.5)
end

Test.@testset "Liquid fraction ramp" begin
    lmdz = Cl.lmdz_ramp()
    Test.@test Cl.evaluate(lmdz, (mean_ta = 273.15,)).liquid_fraction ≈ 1.0
    Test.@test Cl.evaluate(lmdz, (mean_ta = 243.15,)).liquid_fraction ≈ 0.0
    Test.@test Cl.evaluate(lmdz, (mean_ta = 300.0,)).liquid_fraction ≈ 1.0
    Test.@test Cl.evaluate(lmdz, (mean_ta = 200.0,)).liquid_fraction ≈ 0.0
    # the square root makes the LMDZ ramp convex: more liquid than linear at the midpoint
    Test.@test Cl.evaluate(lmdz, (mean_ta = 258.15,)).liquid_fraction ≈ sqrt(0.5)

    # the type is a generic ramp, so a linear one over the same interval is the midpoint value
    linear = Cl.LiquidFractionRamp(243.15, 273.15, 1.0)
    Test.@test Cl.evaluate(linear, (mean_ta = 258.15,)).liquid_fraction ≈ 0.5
    Test.@test Cl.evaluate(linear, (mean_ta = 263.0,)).liquid_fraction !=
               Cl.evaluate(lmdz, (mean_ta = 263.0,)).liquid_fraction

    Test.@test Cl.lmdz_ramp(Float32) isa Cl.LiquidFractionRamp{Float32}
    Test.@test_throws ArgumentError Cl.LiquidFractionRamp(273.15, 243.15, 1.0)
    Test.@test_throws ArgumentError Cl.evaluate(lmdz, (ta = 273.0,))
end

Test.@testset "Squires coefficient and activation ascent" begin
    a0 = Cl.squires_coefficient(g = 9.81, Lv = 2.5e6, cp = 1004.0, Rv = 461.5, Rd = 287.0, T = 263.0)
    Test.@test a0 > 0
    # colder air has a larger coefficient: the same ascent produces more supersaturation
    Test.@test a0 > Cl.squires_coefficient(g = 9.81, Lv = 2.5e6, cp = 1004.0, Rv = 461.5, Rd = 287.0, T = 283.0)

    # e_sw/e_si at constant latent heats, with this test's own constants
    Rv, Lv, Ls, T0 = 461.5, 2.5e6, 2.834e6, 273.16
    eta(T) = exp((Ls - Lv) / Rv * (1 / T - 1 / T0))
    # the ascent needed to reach water saturation from ice saturation grows as it gets colder
    dz(T) = Cl.activation_ascent(
        Cl.squires_coefficient(g = 9.81, Lv = Lv, cp = 1004.0, Rv = Rv, Rd = 287.0, T = T), eta(T))
    Test.@test dz(253.0) > dz(263.0) > dz(268.0) > 0
    # and vanishes at the crossing point, where the two saturations coincide
    Test.@test dz(273.16) ≈ 0 atol = 1e-9
end

Test.@testset "Lagrangian decorrelation time" begin
    tau = Cl.lagrangian_decorrelation_time(sigma_w = 0.5, dissipation = 1e-4, C0 = 3.0)
    Test.@test tau ≈ 4 * (1.5 * 0.25) / (3 * 1e-4 * 3.0)
    # stronger turbulence decorrelates faster; more energy decorrelates slower
    Test.@test Cl.lagrangian_decorrelation_time(sigma_w = 0.5, dissipation = 1e-3, C0 = 3.0) < tau
    Test.@test Cl.lagrangian_decorrelation_time(sigma_w = 1.0, dissipation = 1e-4, C0 = 3.0) > tau
    Test.@test Cl.lagrangian_decorrelation_time(sigma_w = 0.5, dissipation = 1e-4, C0 = 3.0, gamma = 2.0) ≈ 2 * tau
    Test.@test_throws ArgumentError Cl.lagrangian_decorrelation_time(sigma_w = 0.5, dissipation = 0.0, C0 = 3.0)
end

Test.@testset "Korolev-Field activation" begin
    kf = Cl.KorolevFieldActivation()
    # b_i_star has no default: this module does not derive it
    Test.@test :b_i_star in Cl.required_inputs(kf)
    Test.@test_throws ArgumentError Cl.evaluate(kf, (a0 = 1e-3, ni = 1e4, radius_i = 2e-5, w = 0.1, eta = 1.2))

    base = (a0 = 1.0e-3, b_i_star = 1.0e-4, ni = 1.0e4, radius_i = 2.0e-5, w = 0.5, eta = 1.15)
    r = Cl.evaluate(kf, base)
    Test.@test r.threshold_velocity ≈ 1.0e-4 * 1.0e4 * 2.0e-5 / 1.0e-3
    Test.@test r.activates == (0.5 > r.threshold_velocity)
    # more or larger ice raises the bar
    Test.@test Cl.evaluate(kf, merge(base, (ni = 1.0e5,))).threshold_velocity > r.threshold_velocity
    Test.@test Cl.evaluate(kf, merge(base, (radius_i = 1.0e-4,))).threshold_velocity > r.threshold_velocity
    # a weak updraught below the bar does not activate
    Test.@test !Cl.evaluate(kf, merge(base, (w = 1.0e-6,))).activates
end

Test.@testset "Field-Furtado Gaussian supersaturation" begin
    ff = Cl.FieldFurtado()
    base = (a0 = 1.0e-3, sigma_w = 0.4, w = 0.05, tau_p = 100.0, tau_d = 20.0,
            qsi = 1.0e-3, s_iw = 0.05)
    r = Cl.evaluate(ff, base)

    Test.@test r.sigma_supersaturation ≈ sqrt(1.0e-3^2 * 0.4^2 * 20.0 * 100.0 / 2)
    Test.@test r.mean_supersaturation ≈ 1.0e-3 * 0.05 * 100.0
    Test.@test 0 <= r.liquid_fraction <= 1
    Test.@test r.ql >= 0

    # a stronger mean updraught raises the mean supersaturation and so the liquid fraction
    up = Cl.evaluate(ff, merge(base, (w = 0.5,)))
    Test.@test up.mean_supersaturation > r.mean_supersaturation
    Test.@test up.liquid_fraction > r.liquid_fraction

    # more turbulence widens the distribution, which lets more of it exceed water saturation
    Test.@test Cl.evaluate(ff, merge(base, (sigma_w = 1.0,))).sigma_supersaturation > r.sigma_supersaturation
    Test.@test Cl.evaluate(ff, merge(base, (sigma_w = 1.0,))).liquid_fraction > r.liquid_fraction

    # faster deposition onto ice shortens tau_p, narrowing and lowering the distribution
    fast = Cl.evaluate(ff, merge(base, (tau_p = 10.0,)))
    Test.@test fast.mean_supersaturation < r.mean_supersaturation
    Test.@test fast.liquid_fraction < r.liquid_fraction

    # the liquid content is the Gaussian excess above the threshold, scaled by q_si
    Q = r.Q
    Test.@test r.ql ≈ 1.0e-3 * r.sigma_supersaturation * (Q * r.liquid_fraction + exp(-Q^2 / 2) / sqrt(2 * pi))

    # the homogenisation variant reads two more inputs and will not run without them
    hom = Cl.FieldFurtado(homogenisation = true)
    Test.@test :tau_E in Cl.required_inputs(hom)
    Test.@test :s_E in Cl.required_inputs(hom)
    Test.@test_throws ArgumentError Cl.evaluate(hom, base)
    # a fast exchange with a subsaturated environment pulls the mean down
    h = Cl.evaluate(hom, merge(base, (tau_E = 10.0, s_E = 0.0)))
    Test.@test h.mean_supersaturation < r.mean_supersaturation
    Test.@test h.sigma_supersaturation < r.sigma_supersaturation

    Test.@test_throws ArgumentError Cl.evaluate(ff, merge(base, (tau_p = 0.0,)))
end

"Every closure, so the parameter protocol cannot be complete for some and silently absent for others."
const ALL_CLOSURES = (Cl.SommeriaDeardorff(), Cl.Larson2001(), Cl.Naumann2013(),
                      Cl.CuijpersBechtoldFlux(), Cl.NaumannFlux(), Cl.ADG1(),
                      Cl.lmdz_ramp(), Cl.KorolevFieldActivation(), Cl.FieldFurtado())

Test.@testset "Free parameters round-trip through a flat vector" begin
    for c in ALL_CLOSURES
        Test.@test Cl.rebuild(c, Cl.parameter_vector(c)) == c
        Test.@test length(Cl.parameter_names(c)) == length(Cl.parameter_vector(c))
        Test.@test length(Cl.bounds_vector(c)) == length(Cl.parameter_vector(c))
        Test.@test Cl.is_calibratable(c) == !isempty(Cl.parameter_vector(c))
    end

    # the three with no constant to fit report so, which is what makes their error wholly structural
    Test.@test !Cl.is_calibratable(Cl.SommeriaDeardorff())
    Test.@test !Cl.is_calibratable(Cl.KorolevFieldActivation())
    Test.@test !Cl.is_calibratable(Cl.FieldFurtado())
    # FieldFurtado's Bool selects a form, so it is not a parameter, and it survives with_parameters
    Test.@test isempty(Cl.free_parameters(Cl.FieldFurtado(homogenisation = true)))
    Test.@test Cl.with_parameters(Cl.FieldFurtado(homogenisation = true), NamedTuple()).homogenisation

    # a tuple-valued constant expands in order and reassembles
    n13 = Cl.Naumann2013()
    Test.@test Cl.parameter_names(n13) ===
        (:alpha, Symbol("gamma[1]"), Symbol("gamma[2]"), Symbol("gamma[3]"), Symbol("gamma[4]"))
    Test.@test Cl.parameter_values(n13) === (2.0, 0.73, 0.46, 0.78, 0.73)
    Test.@test Cl.rebuild(n13, [3.0, 0.1, 0.2, 0.3, 0.4]).gamma === (0.1, 0.2, 0.3, 0.4)
    Test.@test Cl.rebuild(n13, [3.0, 0.1, 0.2, 0.3, 0.4]).alpha == 3.0
    # and rebuild takes the tuple form too, so the protocol needs no vector to round-trip
    Test.@test Cl.rebuild(n13, Cl.parameter_values(n13)) == n13

    # published values are the type's own defaults, so retyping one as a literal fails here
    Test.@test Cl.parameter_values(Cl.Larson2001()) === (2.0, 0.6)
    Test.@test Cl.parameter_values(Cl.CuijpersBechtoldFlux()) === (1.4,)
    Test.@test Cl.parameter_values(Cl.NaumannFlux()) === (1.5, 0.25)
    Test.@test Cl.parameter_values(Cl.ADG1()) === (0.4, 1.2)
    Test.@test Cl.parameter_values(Cl.lmdz_ramp()) === (243.15, 273.15, 0.5)
    # a closure with no constant yields an empty tuple, which raises no element-type question
    Test.@test Cl.parameter_values(Cl.SommeriaDeardorff()) === ()
    Test.@test Cl.parameter_names(Cl.SommeriaDeardorff()) === ()
    Test.@test Cl.parameter_bounds_flat(Cl.SommeriaDeardorff()) === ()
end

Test.@testset "The protocol keeps a closure's own precision" begin
    # most of the data is Float32, so a closure built at that precision must not be widened by
    # passing through the parameter protocol or by whatever an optimiser works in
    for c in (Cl.Larson2001(alpha = 2.0f0, gamma = 0.6f0),
              Cl.Naumann2013(alpha = 2.0f0, gamma = (0.73f0, 0.46f0, 0.78f0, 0.73f0)),
              Cl.CuijpersBechtoldFlux(decay = 1.4f0),
              Cl.NaumannFlux(scale = 1.5f0, skew_gain = 0.25f0),
              Cl.ADG1(sigma_w_ratio = 0.4f0, qt_skew_ratio = 1.2f0),
              Cl.lmdz_ramp(Float32))
        Test.@test eltype(Cl.parameter_values(c)) === Float32
        Test.@test all(b -> b isa Tuple{Float32,Float32}, Cl.parameter_bounds_flat(c))
        # rebuilt from Float64 numbers, it comes back at its own precision
        back = Cl.rebuild(c, collect(Float64, Cl.parameter_values(c)))
        Test.@test typeof(back) === typeof(c)
        Test.@test eltype(Cl.parameter_values(back)) === Float32
        Test.@test back == c
    end

    # and a Float64 closure stays Float64 when rebuilt from Float32 numbers
    l = Cl.Larson2001()
    Test.@test typeof(Cl.rebuild(l, Float32[2.0, 0.6])) === typeof(l)
end

Test.@testset "An inadmissible parameter set throws rather than being clamped" begin
    # the closure's own constructor is the gate, so a fit sees a throw and scores it as no fit at all
    Test.@test_throws ArgumentError Cl.rebuild(Cl.ADG1(), [1.5, 1.2])
    Test.@test_throws ArgumentError Cl.rebuild(Cl.ADG1(), [0.0, 1.2])
    Test.@test_throws ArgumentError Cl.rebuild(Cl.lmdz_ramp(), [280.0, 250.0, 0.5])
    Test.@test_throws DimensionMismatch Cl.rebuild(Cl.Larson2001(), [1.0])
    Test.@test_throws DimensionMismatch Cl.rebuild(Cl.Naumann2013(), [1.0, 2.0])

    # with_parameters replaces only what it is given
    l = Cl.with_parameters(Cl.Larson2001(), (gamma = 0.9,))
    Test.@test l.gamma == 0.9
    Test.@test l.alpha == Cl.Larson2001().alpha

    # every declared bound is a real interval
    for c in ALL_CLOSURES, (lo, hi) in Cl.bounds_vector(c)
        Test.@test lo < hi
    end
    # and the published values sit inside their own bounds
    for c in ALL_CLOSURES
        for (v, (lo, hi)) in zip(Cl.parameter_vector(c), Cl.bounds_vector(c))
            Test.@test lo <= v <= hi
        end
    end
end
