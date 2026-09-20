using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const MS = MLCD.MultiSource
const CIm = MLCD.ClosureInputs

# Two providers with different constants, because two sources state their own and neither is corrected
# to the other.
struct MultiStubThermo{FT} <: CIm.AbstractThermodynamics
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    Ls::FT
    T0::FT
    e0::FT
    p0::FT
end

CIm.exner(t::MultiStubThermo, p) = (p / t.p0)^(t.Rd / t.cp)
CIm.liquid_temperature(t::MultiStubThermo, thetali, p) = thetali * CIm.exner(t, p)
_multi_esat(t::MultiStubThermo, L, T) = t.e0 * exp(-L / t.Rv * (1 / T - 1 / t.T0))
function _multi_qsat(t::MultiStubThermo, L, T, p)
    eps = t.Rd / t.Rv
    e = _multi_esat(t, L, T)
    return eps * e / (p - (1 - eps) * e)
end
CIm.qsat_liquid(t::MultiStubThermo, T, p) = _multi_qsat(t, t.Lv, T, p)
CIm.qsat_ice(t::MultiStubThermo, T, p) = _multi_qsat(t, t.Ls, T, p)
CIm.beta_liquid(t::MultiStubThermo, T, p) = t.Lv * CIm.qsat_liquid(t, T, p) / (t.Rv * T^2)
CIm.lv_over_cp(t::MultiStubThermo) = t.Lv / t.cp
CIm.eta_liquid_ice(t::MultiStubThermo, T) = exp((t.Ls - t.Lv) / t.Rv * (1 / T - 1 / t.T0))

const WARM = MultiStubThermo(287.0, 461.5, 1004.0, 2.5e6, 2.834e6, 273.16, 611.657, 1.0e5)
const OTHER = MultiStubThermo(287.0, 461.5, 1004.0, 2.4e6, 2.834e6, 273.16, 611.657, 1.0e5)

"Rows carrying everything the groups below read."
complete_row() = (mean_p = 9.0e4, mean_thetali = 290.0, mean_qt = 8.0e-3, mean_ta = 280.0,
                  mean_qc = 1.0e-5, m2_qt_qt = 1.0e-8, m2_qt_thetali = 0.0,
                  m2_thetali_thetali = 0.0, m2_w_w = 0.25, m2_qc_qc = 4.0e-12,
                  m2_qc_w = 1.0e-7, extent_x = 1000.0, n = 64, n__cloudfixed = 16)

"The same rows without the condensate a source may not carry."
sparse_row() = Base.structdiff(complete_row(), (mean_qc = nothing,))

fspec() = MLCD.Features.FeatureSpec((:Q1, :rh, :log_dx, :qc_over_sigmas))
tspec() = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :r_w_qc))

Test.@testset "Every source is built against the same specs" begin
    parts = [MS.SourcePart(; name = :a, rows = [complete_row() for _ in 1:5],
                           thermodynamics = WARM),
             MS.SourcePart(; name = :b, rows = [complete_row() for _ in 1:3],
                           thermodynamics = OTHER)]
    out = MS.combine(parts, fspec(), tspec())

    Test.@test size(out.features) == (4, 8)
    Test.@test size(out.targets) == (2, 8)
    Test.@test length(out.counts) == 8
    Test.@test out.source == [fill(:a, 5); fill(:b, 3)]
    Test.@test all(out.observed)
end

Test.@testset "A source keeps its own constants" begin
    # the same row through two providers is two different numbers, and neither is corrected to the
    # other: a saturation curve evaluated with the wrong latent heat is a quantity nobody simulated
    parts = [MS.SourcePart(; name = :a, rows = [complete_row()], thermodynamics = WARM),
             MS.SourcePart(; name = :b, rows = [complete_row()], thermodynamics = OTHER)]
    out = MS.combine(parts, fspec(), tspec())
    Test.@test out.features[1, 1] != out.features[1, 2]
end

Test.@testset "What a source cannot supply comes back unobserved, not dropped" begin
    # the sparse source lacks mean_qc, so qc_over_sigmas is unobservable for its rows -- and the
    # complete source still gets the benefit of that group, which is the point
    parts = [MS.SourcePart(; name = :full, rows = [complete_row() for _ in 1:4],
                           thermodynamics = WARM),
             MS.SourcePart(; name = :sparse, rows = [sparse_row() for _ in 1:6],
                           thermodynamics = WARM)]
    out = MS.combine(parts, fspec(), tspec())

    qc = findfirst(==(:qc_over_sigmas), collect(fspec().groups))
    Test.@test all(out.observed[qc, 1:4])
    Test.@test !any(out.observed[qc, 5:10])
    # every other group is observed for both
    others = setdiff(1:4, qc)
    Test.@test all(out.observed[others, :])
    # and the group is still in the spec, so the width is unchanged
    Test.@test size(out.features, 1) == 4
end

Test.@testset "A malformed set of sources is refused" begin
    Test.@test_throws ArgumentError MS.combine([], fspec(), tspec())
    Test.@test_throws ArgumentError MS.combine(
        [MS.SourcePart(; name = :a, rows = [complete_row()], thermodynamics = WARM),
         MS.SourcePart(; name = :a, rows = [complete_row()], thermodynamics = WARM)],
        fspec(), tspec())
    Test.@test_throws ArgumentError MS.combine(
        [MS.SourcePart(; name = :a, rows = NamedTuple[], thermodynamics = WARM)],
        fspec(), tspec())
end

Test.@testset "Weighting by source is stated, not inferred from row counts" begin
    source = [fill(:big, 900); fill(:small, 100)]

    balanced = MS.balanced_weights(source)
    w = MS.source_weights(source, balanced)
    # each source totals the same, so volume does not decide what trust should
    Test.@test sum(w[source .== :big]) ≈ sum(w[source .== :small]) rtol = 1e-12

    chosen = MS.source_weights(source, Dict(:big => 1.0, :small => 4.0))
    Test.@test chosen[1] == 1.0
    Test.@test chosen[end] == 4.0

    # a source with no weight is an error rather than a silent default
    Test.@test_throws ArgumentError MS.source_weights(source, Dict(:big => 1.0))
end
