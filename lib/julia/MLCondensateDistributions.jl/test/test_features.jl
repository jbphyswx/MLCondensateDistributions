using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const F = MLCD.Features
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
CI.constant_provenance(::StubThermo) = Dict("source" => "test_features.jl")

"A row carrying every column the registered groups read."
function full_row(; mean_qc = 2.0e-5)
    p = 9.5e4
    thetali = 292.0
    Tl = CI.liquid_temperature(TP, thetali, p)
    qs = CI.qsat_liquid(TP, Tl, p)
    return (mean_p = p, mean_ta = Tl, mean_thetali = thetali, mean_qt = qs + 3.0e-4,
            mean_w = 0.05, mean_rho = 1.1,
            mean_qc = mean_qc, mean_ql = 0.75 * mean_qc, mean_qi = 0.25 * mean_qc,
            m2_qt_qt = 4.0e-8, m2_qt_thetali = 1.0e-5, m2_thetali_thetali = 0.04,
            m2_w_w = 0.36, m2_u_u = 0.5, m2_v_v = 0.4,
            m2_qt_w = 1.0e-5, m2_thetali_w = -0.02,
            m2_s_s = 2.5e-8, m3_s_s_s = 5.0e-13, m3_w_w_w = 0.12,
            z = 800.0, dz = 20.0, extent_x = 400.0, extent_y = 400.0,
            native_dx = 50.0, native_dy = 50.0, native_dz = 10.0,
            n = 1024, n__cloud = 300)
end

Test.@testset "A grid mean is admissible and a subgrid condensate relation is not" begin
    # decision: a host prognoses grid-mean condensate, so it is an input
    for col in (:mean_ql, :mean_qi, :mean_qc, :mean_qt, :mean_thetali, :mean_w, :mean_ta, :mean_p)
        Test.@test F.admissible_column(col)
    end
    # the moments of what a turbulence scheme prognoses are inputs too
    for col in (:m2_qt_qt, :m2_qt_thetali, :m2_w_w, :m2_qt_w, :m3_w_w_w, :m2_s_s, :m3_s_s_s)
        Test.@test F.admissible_column(col)
    end
    # a subgrid moment of condensate is the prediction
    for col in (:m2_ql_ql, :m2_qi_qi, :m2_ql_qi, :m2_ql_w, :m2_qi_w, :m2_qc_qc, :m2_qc_w,
                :m2_ql_qt, :m2_qi_thetali, :m3_ql_ql_ql)
        Test.@test !F.admissible_column(col)
        Test.@test occursin("subgrid condensate relation", F.refusal_reason(col))
    end
    # so is any conditional column, including the cloud fraction's numerator
    for col in (:n__cloud, :n__ice, :mean_qc__cloud, :mean_qt__cloud, :m2_w_w__cloud)
        Test.@test !F.admissible_column(col)
    end
    Test.@test occursin("cloud fraction", F.refusal_reason(:n__cloud))
    # geometry: extents and height yes, provenance and grouping labels no
    for col in (:z, :dz, :extent_x, :extent_y, :native_dz)
        Test.@test F.admissible_column(col)
    end
    for col in (:source, :case, :time_start, :lat, :lon,
                :column_x, :column_y, :column_track, :window_index, :n)
        Test.@test !F.admissible_column(col)
    end
    Test.@test occursin("sample size", F.refusal_reason(:n))
    Test.@test occursin("grouping label", F.refusal_reason(:column_x))
    # a condensate gradient is a condensate observation even though its kind is :derived
    Test.@test !F.admissible_column(:m2_dqldz_w)
    Test.@test !F.admissible_column(:nonsense)
end

Test.@testset "A group reading a refused column cannot be registered" begin
    err = try
        F.register_group!(F.FeatureGroup(name = :bad, reads = [:mean_qt, :m2_ql_w],
                                         fn = (row, tp, coord) -> 1.0))
    catch e
        e
    end
    Test.@test err isa ArgumentError
    Test.@test occursin("m2_ql_w", err.msg)
    Test.@test occursin(":bad", err.msg)
    Test.@test !(:bad in F.registered_groups())

    # and a name cannot be registered twice, so two definitions cannot silently disagree
    Test.@test_throws ArgumentError F.register_group!(
        F.FeatureGroup(name = :Q1, reads = [:mean_qt], fn = (row, tp, coord) -> 1.0))
end

Test.@testset "Every group matches a hand-computed value" begin
    row = full_row()
    coord = CI.saturation_coordinate(row, TP)
    Tl = CI.liquid_temperature(TP, row.mean_thetali, row.mean_p)
    qsl = CI.qsat_liquid(TP, Tl, row.mean_p)
    sigma_w = sqrt(row.m2_w_w)
    flux_ws = coord.a_L * (row.m2_qt_w - coord.beta * coord.exner * row.m2_thetali_w)

    val(name) = F.group(name).fn(row, TP, coord)

    Test.@test val(:Q1) ≈ coord.sbar / coord.sigma_s
    Test.@test val(:r_ws) ≈ flux_ws / (sigma_w * coord.sigma_s)
    Test.@test val(:w_over_sigmaw) ≈ 0.05 / sigma_w
    Test.@test val(:e_over_sigmaw2) ≈ ((0.5 + 0.4 + 0.36) / 2) / 0.36
    Test.@test val(:log_aspect) ≈ log(20.0 / 400.0)
    Test.@test val(:log_z_over_dx) ≈ log(800.0 / 400.0)
    Test.@test val(:log_sigmas_over_qsl) ≈ log(coord.sigma_s / qsl)
    Test.@test val(:rh) ≈ row.mean_qt / qsl
    Test.@test val(:s_iw) ≈ CI.eta_liquid_ice(TP, row.mean_ta) - 1
    Test.@test val(:log_p) ≈ log(9.5e4 / 1.0e5)
    Test.@test val(:log_dx) ≈ log(400.0 / 1.0e3)
    Test.@test val(:qc_over_sigmas) ≈ row.mean_qc / coord.sigma_s
    Test.@test val(:x_liq) ≈ 0.75
    Test.@test val(:sk_s) ≈ row.m3_s_s_s / row.m2_s_s^1.5
    Test.@test val(:sk_w) ≈ row.m3_w_w_w / row.m2_w_w^1.5

    # a correlation cannot leave [-1, 1]
    Test.@test abs(val(:r_ws)) <= 1

    # the group set is dimensionless: scaling the deficit moments leaves Q1 and the skewness alone
    Test.@test F.group(:sk_s).fn(merge(row, (m2_s_s = 4 * row.m2_s_s,
                                             m3_s_s_s = 8 * row.m3_s_s_s)), TP, coord) ≈ val(:sk_s)
end

Test.@testset "The equilibrium departure is zero exactly at saturation equilibrium" begin
    row0 = full_row()
    coord = CI.saturation_coordinate(row0, TP)
    # the condensate a Gaussian deficit of this Q1 would hold
    equilibrium_qc = Cl.gaussian_cloud(coord.Q1)[2] * coord.sigma_s
    row = full_row(mean_qc = equilibrium_qc)

    Test.@test F.group(:delta_eq).fn(row, TP, coord) ≈ 0 atol = 1e-12
    # more condensate than the resolved state explains is a positive departure, less a negative one
    Test.@test F.group(:delta_eq).fn(full_row(mean_qc = 2 * equilibrium_qc), TP, coord) > 0
    Test.@test F.group(:delta_eq).fn(full_row(mean_qc = 0.5 * equilibrium_qc), TP, coord) < 0
    # it is the departure of the single-Gaussian closure, so it agrees with that closure's own output
    Test.@test Cl.evaluate(Cl.SommeriaDeardorff(),
                           (sbar = coord.sbar, sigma_s = coord.sigma_s)).ql ≈ equilibrium_qc
end

Test.@testset "A spec sizes the input and names what it reads" begin
    spec = F.FeatureSpec(F.PROGNOSTIC_GROUPS)
    Test.@test length(spec.groups) == length(F.PROGNOSTIC_GROUPS)
    Test.@test F.feature_names(spec) == collect(F.PROGNOSTIC_GROUPS)

    # no tier field: a tier is which groups are listed
    wide = F.FeatureSpec((F.PROGNOSTIC_GROUPS..., F.THIRD_MOMENT_GROUPS...))
    Test.@test length(wide.groups) == length(spec.groups) + 2

    Test.@test_throws ArgumentError F.FeatureSpec(Symbol[])
    Test.@test_throws ArgumentError F.FeatureSpec([:Q1, :Q1])
    Test.@test_throws ArgumentError F.FeatureSpec([:Q1, :not_a_group])

    # every column the spec reads is admissible, which is the invariant registration enforces
    Test.@test all(F.admissible_column, F.group_reads(wide.groups))
end

Test.@testset "A missing column is masked, never imputed" begin
    spec = F.FeatureSpec((:Q1, :s_iw, :x_liq, :e_over_sigmaw2))
    full = full_row()
    # a source with no horizontal velocity and no phase information
    partial = Base.structdiff(full, NamedTuple{(:m2_u_u, :m2_v_v, :mean_ql)})

    X, observed, names = F.build_features([full, partial], spec, TP)
    Test.@test size(X) == (4, 2)
    Test.@test names == [:Q1, :s_iw, :x_liq, :e_over_sigmaw2]

    Test.@test all(observed[:, 1])
    Test.@test observed[:, 2] == [true, true, false, false]
    # the masked entries carry no value at all rather than a plausible one
    Test.@test X[3, 2] == 0.0
    Test.@test X[4, 2] == 0.0
    # and the observed entries are unaffected by what is missing beside them
    Test.@test X[1, 2] ≈ X[1, 1]
    Test.@test X[2, 2] ≈ X[2, 1]
end

Test.@testset "A row with no thermodynamics masks every saturation group" begin
    spec = F.FeatureSpec((:Q1, :delta_eq, :log_p, :log_dx))
    # the partial-feature case the plan is built for: no thetali, so no saturation coordinate
    bare = (mean_p = 9.5e4, extent_x = 400.0, mean_qc = 1.0e-5)

    X, observed, _ = F.build_features([bare], spec, TP)
    Test.@test observed[:, 1] == [false, false, true, true]
    Test.@test X[3, 1] ≈ log(9.5e4 / 1.0e5)
    Test.@test X[4, 1] ≈ log(400.0 / 1.0e3)
end
