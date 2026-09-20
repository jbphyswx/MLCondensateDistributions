using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Cx = MLCD.Columns
const CIx = MLCD.ClosureInputs

# This file's own constants, as the other test files carry theirs. The assembly does not depend on
# which are used; it needs a provider only because the feature groups do.
struct ColumnStubThermo{FT} <: CIx.AbstractThermodynamics
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    Ls::FT
    T0::FT
    e0::FT
    p0::FT
end

const COLUMN_TP = ColumnStubThermo(287.0, 461.5, 1004.0, 2.5e6, 2.834e6, 273.16, 611.657, 1.0e5)

CIx.exner(t::ColumnStubThermo, p) = (p / t.p0)^(t.Rd / t.cp)
CIx.liquid_temperature(t::ColumnStubThermo, thetali, p) = thetali * CIx.exner(t, p)
_column_esat(t::ColumnStubThermo, L, T) = t.e0 * exp(-L / t.Rv * (1 / T - 1 / t.T0))
function _column_qsat(t::ColumnStubThermo, L, T, p)
    eps = t.Rd / t.Rv
    e = _column_esat(t, L, T)
    return eps * e / (p - (1 - eps) * e)
end
CIx.qsat_liquid(t::ColumnStubThermo, T, p) = _column_qsat(t, t.Lv, T, p)
CIx.qsat_ice(t::ColumnStubThermo, T, p) = _column_qsat(t, t.Ls, T, p)
CIx.beta_liquid(t::ColumnStubThermo, T, p) = t.Lv * CIx.qsat_liquid(t, T, p) / (t.Rv * T^2)
CIx.lv_over_cp(t::ColumnStubThermo) = t.Lv / t.cp
CIx.eta_liquid_ice(t::ColumnStubThermo, T) =
    exp((t.Ls - t.Lv) / t.Rv * (1 / T - 1 / t.T0))

"""
Rows of two columns at one case and time, shuffled in height and of different lengths.

The second column is shorter, which is what a cloud screen produces: a column kept over its cloudy span
is not a broken column, and the assembly has to carry that rather than square it away.
"""
function scattered_rows()
    base = (source = "s", case = "c", time_start = 0.0, time_end = 1.0, window_index = 1,
            column_track = 0.0)
    rows = Any[]
    for (x, heights) in ((100.0, [300.0, 100.0, 200.0]), (200.0, [150.0, 50.0]))
        for z in heights
            push!(rows, merge(base, (column_x = x, column_y = 0.0, z = z, dz = 50.0,
                                     extent_x = 1000.0, extent_y = 1000.0, n = 64,
                                     mean_p = 9.0e4, mean_thetali = 290.0, mean_qt = 8.0e-3,
                                     mean_ta = 280.0, mean_qc = 1.0e-5,
                                     m2_qt_qt = 1.0e-8, m2_qt_thetali = 0.0,
                                     m2_thetali_thetali = 0.0, m2_w_w = 0.25,
                                     m2_qc_qc = 4.0e-12, m2_qc_w = 1.0e-7,
                                     n__cloudfixed = 16)))
        end
    end
    return rows
end

Test.@testset "Rows become columns, ordered by height" begin
    rows = scattered_rows()
    ix = Cx.column_index(rows)

    Test.@test Cx.n_columns(ix) == 2
    Test.@test Cx.max_levels(ix) == 3
    # every row lands in exactly one column, and none is lost
    Test.@test sum(length, ix.rows) == length(rows)
    Test.@test sort(vcat(ix.rows...)) == collect(1:length(rows))

    # within a column the levels ascend in height, whatever order the table held them in
    for members in ix.rows
        Test.@test issorted([rows[j][:z] for j in members])
    end
end

Test.@testset "Two rows are one column only when their key matches" begin
    rows = scattered_rows()
    ix = Cx.column_index(rows)
    # the two groups differ only in horizontal position, which is what the key exists to separate
    Test.@test length(unique(ix.keys)) == 2
    Test.@test sort([length(m) for m in ix.rows]) == [2, 3]

    Test.@test_throws ArgumentError Cx.column_index([(source = "s", case = "c")])
    Test.@test_throws ArgumentError Cx.column_index([])
end

Test.@testset "A short column is padded and masked, never invented" begin
    rows = scattered_rows()
    fspec = MLCD.Features.FeatureSpec((:Q1, :rh, :log_dx))
    tspec = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :r_w_qc))

    out = Cx.assemble(rows, fspec, tspec, COLUMN_TP)
    Test.@test size(out.features) == (3, 3, 2)
    Test.@test size(out.targets) == (2, 3, 2)
    Test.@test size(out.level) == (3, 2)
    Test.@test length(out.keys) == 2

    short = findfirst(c -> count(view(out.level, :, c)) == 2, 1:2)
    long = short == 1 ? 2 : 1
    Test.@test count(view(out.level, :, long)) == 3

    # the padded slot holds no feature, no target and no samples: nothing was interpolated to fill it
    Test.@test all(iszero, out.features[:, 3, short])
    Test.@test all(iszero, out.targets[:, 3, short])
    Test.@test !any(out.observed[:, 3, short])
    Test.@test !any(out.valid[:, 3, short])
    Test.@test out.counts[3, short] == 0

    # and a real slot does carry them
    Test.@test out.counts[1, long] == 64
    Test.@test any(out.observed[:, 1, long])
end

Test.@testset "The assembly reads the specs, not a fixed set of quantities" begin
    # nothing about a column fixes which groups or targets it carries: the specs size the arrays, so a
    # different choice of inputs or outputs needs no change here
    rows = scattered_rows()
    wide = Cx.assemble(rows, MLCD.Features.FeatureSpec((:Q1, :rh, :log_dx, :log_p, :s_iw)),
                       MLCD.Targets.TargetSpec((:cloud_fraction_fixed,)), COLUMN_TP)
    narrow = Cx.assemble(rows, MLCD.Features.FeatureSpec((:log_dx,)),
                         MLCD.Targets.TargetSpec((:r_w_qc, :sigma_qc)), COLUMN_TP)

    Test.@test size(wide.features, 1) == 5
    Test.@test size(wide.targets, 1) == 1
    Test.@test size(narrow.features, 1) == 1
    Test.@test size(narrow.targets, 1) == 2
    # the column geometry is the same either way
    Test.@test wide.level == narrow.level
    Test.@test wide.keys == narrow.keys
end
