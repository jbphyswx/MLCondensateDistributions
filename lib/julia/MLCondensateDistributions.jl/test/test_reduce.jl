using MLCondensateDistributions: MLCondensateDistributions as MLCD
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Statistics: Statistics
using Test: Test
using DataFrames: nrow, eachrow, groupby

const Q = MLCD.Quantities
const C = MLCD.Conditions
const R = MLCD.Reduce
const S = MLCD.Schema

"The `(fields, grid)` pair of a sub-block, in the form `reduce_fields` takes."
sliced(fields::NamedTuple, g, ranges) = (map(a -> a[ranges...], fields), MLCD.Grids.slice(g, ranges))

# This file's own thermodynamic constants. The reduction engine takes a derivation, never a constant.
const TEST_THERMO = (Rd = 287.0, Rv = 461.5, cp = 1004.0, Lv = 2.5e6, T0 = 273.16,
                     e0 = 611.657, p0 = 1.0e5)

"Saturation deficit at the liquid water temperature, with the constants declared above."
function test_deficit(qt, thetali, p)
    t = TEST_THERMO
    eps = t.Rd / t.Rv
    Tl = thetali * (p / t.p0)^(t.Rd / t.cp)
    esat = t.e0 * exp(-t.Lv / t.Rv * (1 / Tl - 1 / t.T0))
    qsat = eps * esat / (p - (1 - eps) * esat)
    beta = t.Lv * qsat / (t.Rv * Tl^2)
    return MLCD.Closures.saturation_deficit(qt, qsat, beta, t.Lv / t.cp)[1]
end

Test.@testset "Quantity to BSR statistic" begin
    Test.@test R.bsr_stat(Q.SampleCount())[1] === BSR.Count()
    Test.@test R.bsr_stat(Q.Mean(:qt))[1] === BSR.Mean(:qt)
    Test.@test R.bsr_stat(Q.Extremum(:w, :max))[1] === BSR.Max(:w)
    Test.@test R.bsr_stat(Q.Extremum(:w, :min))[1] === BSR.Min(:w)

    # population convention: variance and covariance are uncorrected
    Test.@test R.bsr_stat(Q.Variance(:w))[1] === BSR.Var(:w; corrected = false)
    Test.@test R.bsr_stat(Q.Covariance(:w, :qt))[1] === BSR.Cov(:qt, :w; corrected = false)

    # a single field's third moment comes from CentralMoments, extracted by order
    tag, extract = R.bsr_stat(Q.Moment(:w, :w, :w))
    Test.@test tag === BSR.CentralMoments(3, :w)
    Test.@test extract((11.0, 22.0)) == 22.0
    tag4, extract4 = R.bsr_stat(Q.Moment(:w, :w, :w, :w))
    Test.@test tag4 === BSR.CentralMoments(4, :w)
    Test.@test extract4((11.0, 22.0, 33.0)) == 33.0

    # order five has no BSR accumulator
    Test.@test_throws ArgumentError R.bsr_stat(Q.Moment(:w, :w, :w, :w, :w))
end

Test.@testset "Mixed cross-moments go to CoMoment" begin
    # exponents are each field's repeat count, so a repeated factor raises a power
    tag, extract = R.bsr_stat(Q.Moment(:w, :w, :thetali))
    Test.@test tag === BSR.CoMoment((:thetali, :w), (1, 2))
    Test.@test extract(0.5) == 0.5

    Test.@test R.bsr_stat(Q.Moment(:w, :qt, :ql))[1] === BSR.CoMoment((:ql, :qt, :w), (1, 1, 1))
    Test.@test R.bsr_stat(Q.Moment(:w, :thetali, :thetali))[1] === BSR.CoMoment((:thetali, :w), (2, 1))

    # a request naming one is now buildable rather than refused
    Test.@test R.ReductionRequest(quantities = [Q.Moment(:w, :w, :qt)],
                                  horizontal_extents = [100.0]) isa R.ReductionRequest

    # second order still routes to Var and Cov, which is what CoMoment's own docstring asks for
    Test.@test R.bsr_stat(Q.Moment(:w, :w))[1] === BSR.Var(:w; corrected = false)
    Test.@test R.bsr_stat(Q.Moment(:w, :qt))[1] === BSR.Cov(:qt, :w; corrected = false)
    # and a single field's third moment still goes to CentralMoments
    Test.@test R.bsr_stat(Q.Moment(:w, :w, :w))[1] === BSR.CentralMoments(3, :w)
end

Test.@testset "Translation fuses and deduplicates" begin
    qs = [Q.SampleCount(), Q.Mean(:w), Q.Variance(:w), Q.Moment(:w, :w, :w), Q.Variance(:w)]
    stats, extract = R.bsr_translation(qs)
    Test.@test keys(stats) == (:n, :mean_w, :m2_w_w, :m3_w_w_w)
    Test.@test length(extract) == 4

    # BSR stores one accumulator for all four: CentralMoments subsumes Var, Mean and Count
    composite, routing, names, _ = BSR.assemble(values(stats), (:w,), Float64, Float64)
    Test.@test composite === BSR.Composite{Tuple{BSR.CentralMomentsAcc{Float64}},((1,),)}
    Test.@test all(r -> r === Val(1), routing)
end

Test.@testset "ReductionRequest validation" begin
    ok = R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [100.0, 200.0])
    Test.@test length(ok.sample_sets) == 1
    Test.@test ok.sample_sets[1].name === :all
    Test.@test ok.accumulate_in === Float64

    # :all is implicit and is not duplicated when listed
    cloud = C.SampleSet(:cloud, C.Threshold(:qc, >=(1e-10)))
    withsets = R.ReductionRequest(quantities = [Q.Mean(:qt)], sample_sets = [C.ALL_SET, cloud],
                                  horizontal_extents = [100.0])
    Test.@test [s.name for s in withsets.sample_sets] == [:all, :cloud]

    Test.@test_throws ArgumentError R.ReductionRequest(quantities = Q.AbstractQuantity[], horizontal_extents = [1.0])
    Test.@test_throws ArgumentError R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = Float64[])
    Test.@test_throws ArgumentError R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [-1.0])
    Test.@test_throws ArgumentError R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [1.0],
                                                       vertical_extent = 0)
    Test.@test_throws ArgumentError R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [1.0],
                                                       sample_sets = [cloud, cloud])
end

Test.@testset "request_fields covers quantities and conditions" begin
    r = R.ReductionRequest(
        quantities = [Q.Mean(:qt), Q.Covariance(:w, :thetali), Q.SampleCount()],
        sample_sets = [C.SampleSet(:cloud, C.AllOf(C.Threshold(:qc, >=(1e-10)), C.Threshold(:ta, <(273.15))))],
        horizontal_extents = [100.0])
    Test.@test sort(R.request_fields(r)) == [:qc, :qt, :ta, :thetali, :w]
end

Test.@testset "Masking" begin
    qc = [0.0 2e-10; 5e-10 0.0]
    fields = (qc = qc,)
    keep = Array{Bool}(undef, 2, 2)

    n = R.mask!(keep, C.Threshold(:qc, >=(1e-10)), fields)
    Test.@test n == 2
    Test.@test keep == [false true; true false]

    Test.@test R.mask!(keep, C.Everything(), fields) == 4
    Test.@test all(keep)

    R.mask!(keep, C.Negate(C.Threshold(:qc, >=(1e-10))), fields)
    Test.@test keep == [true false; false true]

    ta = [270.0 280.0; 260.0 250.0]
    both = C.AllOf(C.Threshold(:qc, >=(1e-10)), C.Threshold(:ta, <(273.15)))
    Test.@test R.mask!(keep, both, (qc = qc, ta = ta)) == 1
    Test.@test keep == [false false; true false]

    either = C.AnyOf(C.Threshold(:qc, >=(1e-10)), C.Threshold(:ta, <(260.0)))
    Test.@test R.mask!(keep, either, (qc = qc, ta = ta)) == 3

    # a condition over a field that was not loaded says so
    err = try R.mask!(keep, C.Threshold(:ql, >(0.0)), fields) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("ql", err.msg)
end

Test.@testset "apply_mask produces NaN outside the set" begin
    fields = (qt = [1.0 2.0; 3.0 4.0], w = [5.0 6.0; 7.0 8.0])
    keep = [true false; false true]
    masked = R.apply_mask(fields, keep)

    Test.@test keys(masked) == (:qt, :w)
    Test.@test masked.qt[1, 1] == 1.0
    Test.@test isnan(masked.qt[1, 2])
    Test.@test isnan(masked.w[2, 1])
    Test.@test masked.w[2, 2] == 8.0
    # the input is untouched
    Test.@test fields.qt == [1.0 2.0; 3.0 4.0]

    # an integer field widens to float so NaN is representable
    Test.@test eltype(R.apply_mask((qt = [1 2; 3 4],), keep).qt) <: AbstractFloat
end

Test.@testset "Implicit sample count and the Float32 mask guard" begin
    # n is always produced: sample_fraction and every conditional count depend on it
    r = R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [100.0])
    Test.@test any(q -> q isa Q.SampleCount, r.quantities)
    Test.@test count(q -> q isa Q.SampleCount, r.quantities) == 1

    cloud = C.SampleSet(:cloud, C.Threshold(:qc, >=(1e-10)))
    # masking a Float32 input without explicit shifts loses shifted accumulation, so it is refused
    err = try R.ReductionRequest(quantities = [Q.Mean(:thetali)], sample_sets = [cloud],
                                 horizontal_extents = [100.0], accumulate_in = Float32) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("shift", err.msg)
    # ...and accepted once shifts are given
    Test.@test R.ReductionRequest(quantities = [Q.Mean(:thetali)], sample_sets = [cloud],
                                  horizontal_extents = [100.0], accumulate_in = Float32,
                                  shift = Dict(:thetali => 300.0, :qc => 0.0)) isa R.ReductionRequest
    # Float64 needs no shift: BSR leaves a well-conditioned input alone
    Test.@test R.ReductionRequest(quantities = [Q.Mean(:thetali)], sample_sets = [cloud],
                                  horizontal_extents = [100.0]) isa R.ReductionRequest
end

Test.@testset "window_sizes resolves each axis against its own spacing" begin
    g = MLCD.Grids.Grid(MLCD.Grids.Axis(:x, 8, BSR.Regular(50.0)),
                        MLCD.Grids.Axis(:y, 8, BSR.Regular(25.0)),
                        MLCD.Grids.Axis(:z, 4, BSR.Regular(10.0)),
                        MLCD.Grids.Axis(:time, 3, BSR.Regular(1.0)))
    r = R.ReductionRequest(quantities = [Q.Mean(:qt)],
                           horizontal_extents = [100.0, 200.0], vertical_extent = 25.0)
    sizes = R.window_sizes(r, g)
    # 100 m is 2 cells in x but 4 in y: anisotropy is honoured, not assumed away
    Test.@test sizes[1] == (2, 4, 2, 1)
    Test.@test sizes[2] == (4, 8, 2, 1)
    # time is never tiled: it is the sample axis
    Test.@test all(s -> s[4] == 1, sizes)

    # an extent larger than the axis clamps rather than erroring inside BSR
    big = R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [1e6])
    Test.@test R.window_sizes(big, g)[1][1] == 8

    # two extents landing on the same cell count collapse to one window
    dup = R.ReductionRequest(quantities = [Q.Mean(:qt)], horizontal_extents = [100.0, 101.0])
    Test.@test length(R.window_sizes(dup, g)) == 1
end

Test.@testset "reduce_fields against a brute-force reference" begin
    Gr = MLCD.Grids
    nx, ny, nz = 4, 4, 2
    g = Gr.Grid(Gr.Axis(:x, nx, BSR.Regular(50.0)),
                Gr.Axis(:y, ny, BSR.Regular(25.0)),
                Gr.Axis(:z, nz, BSR.Edges([0.0, 10.0, 30.0])))

    rng = 1:(nx * ny * nz)
    w   = reshape(Float64[sin(3i) * 2 + 0.1i for i in rng], nx, ny, nz)
    qt  = reshape(Float64[0.01 + 1e-4 * cos(i) for i in rng], nx, ny, nz)
    qc  = reshape(Float64[iseven(i) ? 5e-10 : 0.0 for i in rng], nx, ny, nz)

    cloud = C.SampleSet(:cloud, C.Threshold(:qc, >=(1e-10)))
    req = R.ReductionRequest(
        quantities = [Q.Mean(:qt), Q.Mean(:w), Q.Variance(:w), Q.Moment(:w, :w, :w), Q.Covariance(:w, :qt)],
        sample_sets = [cloud], horizontal_extents = [100.0])

    df = R.reduce_fields(req, (w = w, qt = qt, qc = qc), g; source = "probe", case = "c0")

    # 100 m is 2 x-cells and 4 y-cells; z is unreduced by extent so the whole column is one window
    Test.@test nrow(df) == 2
    Test.@test df.source == ["probe", "probe"]
    Test.@test df.case == ["c0", "c0"]

    # geometry is measured from the true cell bounds
    Test.@test all(df.extent_x .== 100.0)
    Test.@test all(df.extent_y .== 100.0)
    Test.@test all(df.dz .== 30.0)
    Test.@test all(df.z .== 15.0)
    Test.@test all(df.native_dx .== 50.0)
    Test.@test all(df.native_dy .== 25.0)
    Test.@test all(ismissing, df.extent_track)

    # brute force, computed independently from the arrays
    for (row, xr) in zip(eachrow(df), (1:2, 3:4))
        blk_w  = vec(w[xr, :, :])
        blk_qt = vec(qt[xr, :, :])
        blk_qc = vec(qc[xr, :, :])
        n = length(blk_w)
        mw, mqt = sum(blk_w) / n, sum(blk_qt) / n

        Test.@test row.n == n
        Test.@test row.mean_w ≈ mw
        Test.@test row.mean_qt ≈ mqt
        Test.@test row.m2_w_w ≈ sum((blk_w .- mw) .^ 2) / n
        Test.@test row.m3_w_w_w ≈ sum((blk_w .- mw) .^ 3) / n
        Test.@test row.m2_qt_w ≈ sum((blk_w .- mw) .* (blk_qt .- mqt)) / n

        # the conditional set restricted to the same samples
        sel = blk_qc .>= 1e-10
        cw, cqt = blk_w[sel], blk_qt[sel]
        cn = length(cw)
        cmw, cmqt = sum(cw) / cn, sum(cqt) / cn

        Test.@test row.n__cloud == cn
        Test.@test cn < n
        Test.@test row.mean_w__cloud ≈ cmw
        Test.@test row.m2_w_w__cloud ≈ sum((cw .- cmw) .^ 2) / cn
        Test.@test row.m3_w_w_w__cloud ≈ sum((cw .- cmw) .^ 3) / cn
        Test.@test row.m2_qt_w__cloud ≈ sum((cw .- cmw) .* (cqt .- cmqt)) / cn

        # and the derived accessors read the row through the same grammar
        Test.@test S.variance(row, :w) ≈ row.m2_w_w
        Test.@test S.skewness(row, :w) ≈ row.m3_w_w_w / row.m2_w_w^1.5
        Test.@test S.sample_fraction(row, :cloud) ≈ cn / n
    end
end

Test.@testset "reduce_fields over multiple scales and a partial block" begin
    Gr = MLCD.Grids
    g = Gr.Grid(Gr.Axis(:x, 8, BSR.Regular(50.0)), Gr.Axis(:z, 4, BSR.Regular(10.0)))
    w = reshape(Float64[i + 0.5 for i in 1:32], 8, 4)
    fields = (w = w,)

    req = R.ReductionRequest(quantities = [Q.Mean(:w), Q.Variance(:w)],
                             horizontal_extents = [100.0, 200.0, 400.0], vertical_extent = 20.0)
    df = R.reduce_fields(req, fields, g)

    # three horizontal scales x two vertical levels: 4+2+1 windows across x, times 2 in z
    Test.@test sort(unique(df.extent_x)) == [100.0, 200.0, 400.0]
    Test.@test sort(unique(df.dz)) == [20.0]
    Test.@test nrow(df) == (4 + 2 + 1) * 2

    # variance grows with the averaging window, which is the curve the experiment plots
    means = [sum(df.m2_w_w[df.extent_x .== e]) / count(df.extent_x .== e) for e in (100.0, 200.0, 400.0)]
    Test.@test issorted(means)

    # a partial block reduces only that window
    df2 = R.reduce_fields(req, sliced(fields, g, (1:4, 1:4))...)
    Test.@test maximum(df2.extent_x) == 200.0
end

Test.@testset "Rows carry which vertical column they belong to" begin
    Gr = MLCD.Grids
    g = Gr.Grid(Gr.Axis(:x, 4, BSR.Regular(50.0)), Gr.Axis(:y, 4, BSR.Regular(50.0)),
                Gr.Axis(:z, 6, BSR.Regular(10.0)))
    fields = (w = reshape(Float64[i for i in 1:(4 * 4 * 6)], 4, 4, 6),)
    req = R.ReductionRequest(quantities = [Q.Mean(:w)],
                             horizontal_extents = [100.0, 200.0], vertical_extent = 20.0)
    df = R.reduce_fields(req, fields, g; source = "s", case = "c")

    # the 100 m window gives 2x2 horizontal cells, the 200 m window one, each over 3 levels
    Test.@test nrow(df) == 2 * 2 * 3 + 3
    groups = groupby(df, collect(S.COLUMN_KEY_COLUMNS))
    Test.@test length(groups) == 5
    Test.@test all(sub -> nrow(sub) == 3, groups)
    Test.@test all(sub -> length(unique(sub.z)) == 3, groups)
    Test.@test length(unique(S.column_key(r) for r in eachrow(df))) == 5

    # without the column label these four rows are indistinguishable: same height, same extent,
    # same time, different part of the domain
    lo = let fine = df[df.extent_x .== 100.0, :]
        fine[fine.z .== minimum(fine.z), :]
    end
    Test.@test nrow(lo) == 4
    Test.@test length(unique(zip(lo.column_x, lo.column_y))) == 4

    # an axis with no such role stays empty rather than being filled in
    Test.@test all(ismissing, df.column_track)

    # the label is the cell's absolute centre, so a slab names the same column as the whole case:
    # x cells 3:4 are the second 100 m window, centred at 150 either way
    slab = R.reduce_fields(req, sliced(fields, g, (3:4, 1:2, 1:6))...)
    Test.@test unique(slab.column_x) == [150.0]
    Test.@test 150.0 in df.column_x
end

Test.@testset "Derivation declares what it reads and produces" begin
    d = R.Derivation(produces = [:s], reads = [:qt, :thetali, :p],
                     fn = f -> (s = f.qt .- 0.01,))
    Test.@test d.produces == [:s]
    Test.@test sort(d.reads) == [:p, :qt, :thetali]

    # both lists must name registered fields, and cannot overlap
    Test.@test_throws ArgumentError R.Derivation(produces = [:nope], reads = [:qt], fn = identity)
    Test.@test_throws ArgumentError R.Derivation(produces = [:s], reads = [:nope], fn = identity)
    Test.@test_throws ArgumentError R.Derivation(produces = [:s], reads = [:s], fn = identity)
    Test.@test_throws ArgumentError R.Derivation(produces = Symbol[], reads = [:qt], fn = identity)

    # a request asks the source only for what no derivation produces, plus what they read
    req = R.ReductionRequest(quantities = [Q.Mean(:s), Q.Moment(:s, :s, :s), Q.Mean(:w)],
                             horizontal_extents = [100.0], derivations = [d])
    Test.@test :s in R.request_fields(req)
    Test.@test !(:s in R.source_fields(req))          # produced, not read
    Test.@test sort(R.source_fields(req)) == [:p, :qt, :thetali, :w]

    Test.@test_throws ArgumentError R.ReductionRequest(
        quantities = [Q.Mean(:s)], horizontal_extents = [100.0], derivations = [d, d])
end

Test.@testset "apply_derivations, and its guards" begin
    d = R.Derivation(produces = [:s], reads = [:qt], fn = f -> (s = f.qt .* 2,))
    req = R.ReductionRequest(quantities = [Q.Mean(:s)], horizontal_extents = [100.0], derivations = [d])

    out = R.apply_derivations((qt = [1.0 2.0; 3.0 4.0], w = zeros(2, 2)), req)
    Test.@test out.s == [2.0 4.0; 6.0 8.0]
    Test.@test haskey(out, :qt) && haskey(out, :w)     # the loaded fields survive

    # reading a field that was not loaded says so
    err = try R.apply_derivations((w = zeros(2, 2),), req) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("qt", err.msg)

    # producing something other than what was declared is an error, not silently accepted
    liar = R.Derivation(produces = [:s], reads = [:qt], fn = f -> (qsl = f.qt,))
    lreq = R.ReductionRequest(quantities = [Q.Mean(:s)], horizontal_extents = [100.0], derivations = [liar])
    Test.@test_throws ArgumentError R.apply_derivations((qt = zeros(2, 2),), lreq)

    # a wrong shape is an error too
    wrong = R.Derivation(produces = [:s], reads = [:qt], fn = f -> (s = zeros(3, 3),))
    wreq = R.ReductionRequest(quantities = [Q.Mean(:s)], horizontal_extents = [100.0], derivations = [wrong])
    Test.@test_throws DimensionMismatch R.apply_derivations((qt = zeros(2, 2),), wreq)
end

Test.@testset "A derived saturation deficit gives a clean third moment" begin
    Gr = MLCD.Grids
    nx, nz = 8, 2
    g = Gr.Grid(Gr.Axis(:x, nx, BSR.Regular(50.0)), Gr.Axis(:z, nz, BSR.Regular(10.0)))
    n = nx * nz
    qt = reshape(Float64[0.012 + 2e-4 * sin(i) for i in 1:n], nx, nz)
    thetali = reshape(Float64[292.0 + 0.4 * cos(i) for i in 1:n], nx, nz)
    pr = fill(9.5e4, nx, nz)

    deficit = R.Derivation(produces = [:s], reads = [:qt, :thetali, :p],
                           fn = f -> (s = test_deficit.(f.qt, f.thetali, f.p),))

    # Deriving s is still the right route even though the mixed moments it would otherwise need are
    # now available: s'^3 reconstructed from the third moments of qt and thetali is a signed sum of
    # four terms of similar size, while the third moment of a derived s is a single-field moment with
    # no cancellation in it.
    Test.@test R.ReductionRequest(quantities = [Q.Moment(:qt, :qt, :thetali)],
                                  horizontal_extents = [400.0]) isa R.ReductionRequest
    req = R.ReductionRequest(
        quantities = [Q.Mean(:s), Q.Variance(:s), Q.Moment(:s, :s, :s)],
        horizontal_extents = [400.0], vertical_extent = 10.0, derivations = [deficit])
    df = R.reduce_fields(req, (qt = qt, thetali = thetali, p = pr), g)

    Test.@test "m3_s_s_s" in String.(propertynames(df))
    # the whole x extent is one window; each 10 m level is its own
    Test.@test nrow(df) == nz
    Test.@test all(df.extent_x .== 400.0)
    Test.@test all(df.dz .== 10.0)

    # against a brute-force reference over the same block
    for (row, k) in zip(eachrow(df), 1:nz)
        sblk = [test_deficit(qt[i, k], thetali[i, k], pr[i, k]) for i in 1:nx]
        m = sum(sblk) / length(sblk)
        Test.@test row.mean_s ≈ m
        Test.@test row.m2_s_s ≈ sum((sblk .- m) .^ 2) / length(sblk)
        Test.@test row.m3_s_s_s ≈ sum((sblk .- m) .^ 3) / length(sblk)
        # and the skewness accessor reads it back through the grammar
        Test.@test S.skewness(row, :s) ≈ row.m3_s_s_s / row.m2_s_s^1.5
    end
end

Test.@testset "One requested scale gives exactly one extent" begin
    Gr = MLCD.Grids
    # 48.8 m cells: `first + offset * step` differences do not land on the same float for every window
    g = Gr.Grid(Gr.Axis(:x, 32, BSR.Regular(48.8)), Gr.Axis(:z, 2, BSR.Regular(12.5)))
    req = R.ReductionRequest(quantities = [Q.Variance(:w)],
                             horizontal_extents = [195.2, 390.4], vertical_extent = 12.5)
    df = R.reduce_fields(req, (w = randn(32, 2),), g)

    # grouping by scale must see one value per requested scale, not several almost-equal ones
    Test.@test length(unique(df.extent_x)) == 2
    Test.@test sort(unique(df.extent_x)) ≈ [4 * 48.8, 8 * 48.8]
    Test.@test length(unique(df.dz)) == 1

    # a stretched axis reports the true varying thickness, which is the whole point of measuring it
    gs = Gr.Grid(Gr.Axis(:x, 4, BSR.Regular(50.0)),
                 Gr.Axis(:z, 4, BSR.Edges([0.0, 10.0, 30.0, 70.0, 150.0])))
    fs = (w = randn(4, 4),)
    # the mean step is 150/4 = 37.5 m, so a request in physical units floors against that, and the
    # realised thickness then varies with height — which is why dz is measured and not assumed
    one = R.reduce_fields(R.ReductionRequest(quantities = [Q.Variance(:w)],
                                             horizontal_extents = [200.0], vertical_extent = 45.0),
                          fs, gs)
    Test.@test sort(unique(one.dz)) == [10.0, 20.0, 40.0, 80.0]   # one cell each, four thicknesses

    two = R.reduce_fields(R.ReductionRequest(quantities = [Q.Variance(:w)],
                                             horizontal_extents = [200.0], vertical_extent = 80.0),
                          fs, gs)
    Test.@test sort(unique(two.dz)) == [30.0, 120.0]              # 0-30 and 30-150, two cells each
end

Test.@testset "A mixed third-order moment against a brute-force reference" begin
    Gr = MLCD.Grids
    nx, nz = 8, 2
    g = Gr.Grid(Gr.Axis(:x, nx, BSR.Regular(50.0)), Gr.Axis(:z, nz, BSR.Regular(10.0)))
    n = nx * nz
    w   = reshape(Float64[sin(2i) + 0.1i for i in 1:n], nx, nz)
    thl = reshape(Float64[292.0 + 0.3 * cos(3i) for i in 1:n], nx, nz)
    qt  = reshape(Float64[0.012 + 2e-4 * sin(5i) for i in 1:n], nx, nz)
    fields = (w = w, thetali = thl, qt = qt)

    req = R.ReductionRequest(
        quantities = [Q.Moment(:w, :w, :thetali), Q.Moment(:w, :thetali, :qt),
                      Q.Moment(:w, :qt, :qt), Q.Moment(:w, :w, :w)],
        horizontal_extents = [400.0], vertical_extent = 10.0)
    df = R.reduce_fields(req, fields, g)

    cols = String.(propertynames(df))
    for c in ("m3_thetali_w_w", "m3_qt_thetali_w", "m3_qt_qt_w", "m3_w_w_w")
        Test.@test c in cols
    end

    for (row, k) in zip(eachrow(df), 1:nz)
        bw, bt, bq = w[:, k], thl[:, k], qt[:, k]
        m = length(bw)
        dw, dt, dq = bw .- sum(bw) / m, bt .- sum(bt) / m, bq .- sum(bq) / m
        Test.@test row.m3_thetali_w_w ≈ sum(dw .* dw .* dt) / m
        Test.@test row.m3_qt_thetali_w ≈ sum(dw .* dt .* dq) / m
        Test.@test row.m3_qt_qt_w ≈ sum(dw .* dq .* dq) / m
        Test.@test row.m3_w_w_w ≈ sum(dw .^ 3) / m
    end

    # the conditional form works too, over the same masked samples
    cloudy = C.SampleSet(:cloud, C.Threshold(:qt, >=(0.012)))
    req2 = R.ReductionRequest(quantities = [Q.Moment(:w, :w, :thetali)], sample_sets = [cloudy],
                              horizontal_extents = [400.0], vertical_extent = 10.0)
    df2 = R.reduce_fields(req2, fields, g)
    Test.@test "m3_thetali_w_w__cloud" in String.(propertynames(df2))
    for (row, k) in zip(eachrow(df2), 1:nz)
        sel = qt[:, k] .>= 0.012
        bw, bt = w[sel, k], thl[sel, k]
        m = length(bw)
        dw, dt = bw .- sum(bw) / m, bt .- sum(bt) / m
        Test.@test row.n__cloud == m
        Test.@test row.m3_thetali_w_w__cloud ≈ sum(dw .* dw .* dt) / m
    end
end

Test.@testset "A slab of a stretched axis carries its own spacing" begin
    Gr = MLCD.Grids
    # a long non-uniform vertical axis, reduced over part of itself — the case a real store presents
    edges = cumsum(vcat(0.0, [10.0 + 0.05 * k for k in 1:40]))
    g = Gr.Grid(Gr.Axis(:x, 8, BSR.Regular(50.0)), Gr.Axis(:z, 40, BSR.Edges(edges)))
    fields = (w = randn(8, 40),)
    req = R.ReductionRequest(quantities = [Q.Variance(:w)],
                             horizontal_extents = [400.0], vertical_extent = 25.0)

    # the whole axis works, and so does a block of it: handing a 41-edge list to a request over 12
    # levels is a dimension error, which is what a full-axis spacing would do
    Test.@test size(R.reduce_fields(req, fields, g), 1) > 0
    df = R.reduce_fields(req, sliced(fields, g, (1:8, 15:26))...)
    Test.@test size(df, 1) > 0

    # and the geometry is the slab's own, not the full axis'
    lo = edges[15]
    Test.@test minimum(df.z) > lo
    Test.@test maximum(df.z) < edges[27]
    # thicknesses are sums of the slab's own cell widths
    w = diff(edges)[15:26]
    Test.@test all(dz -> any(k -> isapprox(dz, sum(w[k:min(k + 1, length(w))]); rtol = 1e-9),
                             1:length(w)), df.dz)

    # Regular carries an origin, so a slab's coordinates are offset rather than restarting at zero
    gr = Gr.Grid(Gr.Axis(:x, 8, BSR.Regular(50.0)), Gr.Axis(:z, 20, BSR.Regular(10.0)))
    fieldsr = (w = randn(8, 20),)
    reqr = R.ReductionRequest(quantities = [Q.Variance(:w)],
                              horizontal_extents = [400.0], vertical_extent = 10.0)
    full = R.reduce_fields(reqr, fieldsr, gr)
    part = R.reduce_fields(reqr, sliced(fieldsr, gr, (1:8, 11:20))...)
    Test.@test minimum(part.z) ≈ 105.0            # eleventh 10 m cell, centred at 105 m
    Test.@test minimum(full.z) ≈ 5.0
end
