using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using SwirlLMCloudBench: Catalog, Simulation
using Zarr: Zarr
using Test: Test

const Gr = MLCD.Grids

# Extents differ from one another on purpose: a mistaken axis order cannot survive the coordinate check.
const NZ, NY, NX, NT = 8, 5, 4, 2

"Nanoseconds per output interval, the unit the published store writes its time coordinate in."
const NS_PER_STEP = Simulation.CLOUDBENCH_OUTPUT_INTERVAL * 1.0e9

"""
Build a local store laid out the way the published one is: arrays indexed by Julia as (z, y, x, t),
carrying an `_ARRAY_DIMENSIONS` attribute written in store order, which is the reverse, and a time
coordinate in nanoseconds.
"""
function build_store(dir; dims = ["t", "x", "y", "z"], cloudy_levels = 3:5)
    mkpath(dirname(dir))
    g = Zarr.zgroup(Zarr.DirectoryStore(dir), "")
    for (name, values) in ("z" => collect(0.0:12.5:12.5 * (NZ - 1)),
                           "y" => collect(0.0:48.8:48.8 * (NY - 1)),
                           "x" => collect(0.0:48.8:48.8 * (NX - 1)),
                           "t" => collect(0.0:NS_PER_STEP:NS_PER_STEP * (NT - 1)))
        a = Zarr.zcreate(Float64, g, name, length(values); attrs = Dict("_ARRAY_DIMENSIONS" => [name]))
        a[:] = values
    end

    shape = (NZ, NY, NX, NT)
    attrs = Dict("_ARRAY_DIMENSIONS" => dims)
    for name in ("q_c", "T", "q_t", "w", "p_ref", "rho", "theta_li")
        a = Zarr.zcreate(Float32, g, name, shape...; attrs = attrs)
        if name == "q_c"
            field = zeros(Float32, shape)
            field[cloudy_levels, :, :, :] .= 5.0f-6
            a[:, :, :, :] = field
        elseif name == "T"
            # spans the phase ramp so the split gives both phases
            a[:, :, :, :] = Float32[240 + 5 * k for k in 1:NZ, _ in 1:NY, _ in 1:NX, _ in 1:NT]
        else
            a[:, :, :, :] = Float32[k + 10 * j for k in 1:NZ, j in 1:NY, _ in 1:NX, _ in 1:NT]
        end
    end
    return Zarr.zopen(Zarr.DirectoryStore(dir), "r")
end

Test.@testset "The case key is the upstream instance type" begin
    c = SL.CloudBenchInstance(10, 1, :amip)
    Test.@test c isa Simulation.CloudBenchInstance
    Test.@test c.site_id == 10 && c.month == 1 && Symbol(c.experiment) === :amip
    Test.@test SL.case_string(c) == "site10_m1_amip"
    Test.@test MLCD.Sources.case_string(SL.SwirlLMSource(), c) == "site10_m1_amip"
end

Test.@testset "The source registers itself on import" begin
    Test.@test :swirl_lm in MLCD.Sources.registered_sources()
    src = MLCD.Sources.source(:swirl_lm)
    Test.@test src isa SL.SwirlLMSource
    Test.@test MLCD.Sources.source_id(src) === :swirl_lm
end

Test.@testset "cases enumerates the requested slice of the catalogue" begin
    src = SL.SwirlLMSource()
    cs = MLCD.Sources.cases(src; sites = 0:2, months = (1, 4), experiments = (:amip,))
    Test.@test length(cs) == 6
    Test.@test all(c -> c isa Simulation.CloudBenchInstance, cs)
    Test.@test all(c -> Symbol(c.experiment) === :amip, cs)
    Test.@test Set(c.site_id for c in cs) == Set(0:2)
    # the default is the whole catalogue
    Test.@test length(MLCD.Sources.cases(src)) ==
        length(Catalog.CLOUDBENCH_CASE_INDICES) * length(Catalog.CLOUDBENCH_MONTHS) * length(Catalog.EXPERIMENTS)
end

Test.@testset "julia_dim_names reverses the store order" begin
    mktempdir() do dir
        g = build_store(dir)
        a = g.arrays["q_c"]
        # the store says (t, x, y, z); Julia indexes (z, y, x, t)
        Test.@test a.attrs["_ARRAY_DIMENSIONS"] == ["t", "x", "y", "z"]
        Test.@test SL.julia_dim_names(a) == (:z, :y, :x, :t)
        Test.@test size(a) == (NZ, NY, NX, NT)
        # the bug this prevents: the attribute's own position points at the wrong axis
        Test.@test findfirst(==("z"), a.attrs["_ARRAY_DIMENSIONS"]) == 4
        Test.@test size(a, 4) == NT                 # ...which is time, not z
        Test.@test size(a, 1) == NZ                 # z is axis 1 in Julia
    end
end

Test.@testset "grid_from_store, and the guard against a wrong axis order" begin
    mktempdir() do dir
        g = build_store(dir)
        grid = SL.grid_from_store(g)
        Test.@test Gr.roles(grid) === (:z, :y, :x, :time)
        Test.@test size(grid) === (NZ, NY, NX, NT)
        Test.@test Gr.axis(grid, :z).length == NZ
        Test.@test Gr.mean_step(Gr.axis(grid, :z)) ≈ 12.5
        Test.@test Gr.mean_step(Gr.axis(grid, :x)) ≈ 48.8
        # the store writes time in nanoseconds; the grid carries seconds
        Test.@test Gr.mean_step(Gr.axis(grid, :time)) ≈ Simulation.CLOUDBENCH_OUTPUT_INTERVAL
        # the horizontal axes are periodic, the vertical is not
        Test.@test Gr.axis(grid, :x).periodic
        Test.@test Gr.axis(grid, :y).periodic
        Test.@test !Gr.axis(grid, :z).periodic
    end

    mktempdir() do dir
        # an attribute written in Julia order rather than store order mislabels every axis
        g = build_store(dir; dims = ["z", "y", "x", "t"])
        err = try SL.grid_from_store(g) catch e; e end
        Test.@test err isa DimensionMismatch
        Test.@test occursin("axis order is wrong", err.msg)
    end
end

Test.@testset "available_fields, including the derived phase split" begin
    mktempdir() do dir
        g = build_store(dir)
        have = SL.available_from_store(g)
        for f in (:qc, :ta, :qt, :w, :p, :rho, :thetali)
            Test.@test f in have
        end
        # ql and qi are derived from qc and ta, not read
        Test.@test :ql in have
        Test.@test :qi in have
        # u and v are absent from this store, so they are absent from the list
        Test.@test !(:u in have)
    end
end

Test.@testset "load_slab_from_store! reads locally and splits the condensate" begin
    mktempdir() do dir
        g = build_store(dir)
        slab = MLCD.Sources.Slab(1:NZ, 1:NY, 1:NX, 1:1)
        shape = (NZ, NY, NX, 1)

        dest = (qt = zeros(Float64, shape), ta = zeros(Float64, shape),
                ql = zeros(Float64, shape), qi = zeros(Float64, shape))
        SL.load_slab_from_store!(dest, g, slab)

        # nothing lazy survives the call
        Test.@test dest.qt isa Array
        Test.@test all(isfinite, dest.ta)

        # the phase split is the dataset's own ramp, and the two parts add back to total condensate
        qc = Float64.(g.arrays["q_c"][1:NZ, 1:NY, 1:NX, 1:1])
        Test.@test dest.ql .+ dest.qi ≈ qc
        # warm levels are all liquid, cold levels all ice
        f = Simulation.condensate_liquid_fraction.(dest.ta)
        Test.@test dest.ql ≈ qc .* f
        # exact, because the split runs in the destination's own type
        Test.@test dest.ql == qc .* f
        Test.@test any(>(0), dest.ql)
        Test.@test any(>(0), dest.qi)

        # a partial slab reads exactly that window
        sub = MLCD.Sources.Slab(3:5, 1:NY, 1:NX, 2:2)
        d2 = (qc = zeros(Float64, (3, NY, NX, 1)),)
        SL.load_slab_from_store!(d2, g, sub)
        Test.@test d2.qc ≈ Float64.(g.arrays["q_c"][3:5, 1:NY, 1:NX, 2:2])

        # asking for a field the store cannot supply names what it can
        err = try SL.load_slab_from_store!((u = zeros(shape),), g, slab) catch e; e end
        Test.@test err isa ArgumentError
        Test.@test occursin("u", err.msg)
    end
end

Test.@testset "Constants come from the model, not from this package" begin
    c = SL.swirl_lm_constants()
    up = Simulation.SWIRL_LM_CONSTANTS
    # each is the model's own value, so retyping any of them as a literal fails here
    Test.@test c.Rd == up.R_D
    Test.@test c.cp == up.CP
    Test.@test c.cv == up.CV
    Test.@test c.g == up.G
    Test.@test c.Rv ≈ up.R_UNIVERSAL / up.WATER_MOL_MASS
    # Swirl-LM states no latent heat or vapour-pressure reference, so none is offered
    for absent in (:Lv, :Ls, :T0, :e0)
        Test.@test !hasproperty(c, absent)
    end
end

Test.@testset "The dataset's own phase ramp" begin
    ramp = SL.PhaseRamp()
    Test.@test MLCD.Closures.required_inputs(ramp) == [:mean_ta]
    # equality, not approximation: this must be the model's function and not a copy of its formula
    for T in (Simulation.CONDENSATE_T_ICENUC, 250.0, Simulation.CONDENSATE_T_FREEZE, 300.0)
        Test.@test MLCD.Closures.evaluate(ramp, (mean_ta = T,)).liquid_fraction ==
                   Simulation.condensate_liquid_fraction(T)
    end
    Test.@test_throws ArgumentError MLCD.Closures.evaluate(ramp, (ta = 260.0,))
end

Test.@testset "End to end: a mirrored case reduces and stores" begin
    mktempdir() do root
        case = SL.CloudBenchInstance(10, 1, :amip)
        src = SL.SwirlLMSource(; root = root)
        build_store(SL.local_store_path(src, case))

        Test.@test MLCD.Sources.case_string(src, case) == "site10_m1_amip"
        grid = MLCD.Sources.grid(src, case)
        Test.@test Gr.roles(grid) === (:z, :y, :x, :time)

        have = MLCD.Sources.available_fields(src, case)
        Test.@test :ql in have && :qi in have && :thetali in have

        # only the levels worth reading, decided from the screening field alone, at the published
        # threshold for a cloudy cell
        zr = SL.cloudy_z_range(src, case; timestep = 1)
        Test.@test zr == 2:6                       # cloud at 3:5, widened by one either side
        Test.@test SL.cloudy_z_range(src, case; threshold = 1.0, timestep = 1) === nothing

        cloud = MLCD.Conditions.SampleSet(:cloud,
            MLCD.Conditions.Threshold(:qc, >=(Simulation.CLOUDBENCH_CLOUD_THRESHOLD)))
        req = MLCD.Reduce.ReductionRequest(
            quantities = [MLCD.Quantities.Mean(:qt), MLCD.Quantities.Mean(:ql),
                          MLCD.Quantities.Variance(:w), MLCD.Quantities.Moment(:w, :w, :w),
                          MLCD.Quantities.Covariance(:w, :qt)],
            sample_sets = [cloud],
            horizontal_extents = [100.0, 200.0])

        slab = MLCD.Sources.Slab(zr, 1:NY, 1:NX, 1:1)
        df = MLCD.Reduce.reduce_case(req, src, case; slab = slab)

        Test.@test size(df, 1) > 0
        Test.@test all(df.source .== "swirl_lm")
        Test.@test all(df.case .== "site10_m1_amip")
        # geometry comes from the store's own coordinates
        Test.@test all(x -> isapprox(x, 12.5; rtol = 1e-9), df.native_dz)
        Test.@test all(x -> isapprox(x, 48.8; rtol = 1e-9), df.native_dx)
        # exactly one extent per requested scale, which is what grouping by scale depends on
        Test.@test length(unique(df.extent_x)) == 2
        Test.@test sort(unique(df.extent_x)) ≈ [2 * 48.8, 4 * 48.8]
        # the conditional set is a strict subset
        Test.@test all(df.n__cloud .<= df.n)
        Test.@test any(df.n__cloud .> 0)
        Test.@test "m3_w_w_w__cloud" in String.(propertynames(df))

        # and it stores and reads back
        depot = MLCD.Depot.DataDepot(joinpath(root, "depot"))
        meta = MLCD.Store.StoreMetadata(
            source = "swirl_lm", quantities = req.quantities, sample_sets = req.sample_sets,
            request = "mirrored end to end",
            extra = Dict("pressure_convention" => "p_ref", "phase_split" => "temperature ramp"))
        MLCD.Store.write_partition(depot, "swirl_lm", "blocks", "site10_m1_amip", df, meta)
        back, backmeta = MLCD.Store.read_partition(depot, "swirl_lm", "blocks", "site10_m1_amip")
        Test.@test size(back, 1) == size(df, 1)
        Test.@test backmeta.extra["pressure_convention"] == "p_ref"
        Test.@test backmeta.source == "swirl_lm"
    end
end

Test.@testset "Spacing is declared uniform, not inferred" begin
    # this grid is uniform by construction, so the step is the span over the intervals and no
    # tolerance is involved
    x32 = Float32.(collect(0.0:48.78:48.78 * 123))
    sp = SL.uniform_spacing(:x, x32)
    Test.@test sp isa BSR.Regular
    Test.@test sp.step ≈ 48.78 rtol = 1e-6
    Test.@test sp.first ≈ -48.78 / 2 rtol = 1e-6

    # the span-based step is unaffected by the neighbour-differencing noise a tolerance would see
    steps = diff(Float64.(x32))
    Test.@test (maximum(steps) - minimum(steps)) / (sum(steps) / length(steps)) > 1e-6
    Test.@test sp.step ≈ (Float64(x32[end]) - Float64(x32[1])) / 123

    # a time coordinate in nanoseconds becomes seconds
    t = collect(0.0:NS_PER_STEP:NS_PER_STEP * 3)
    Test.@test SL.uniform_spacing(:time, t).step ≈ Simulation.CLOUDBENCH_OUTPUT_INTERVAL

    # a one-point axis needs no differencing at all
    Test.@test SL.uniform_spacing(:x, Float32[7.0]) isa BSR.Regular
    Test.@test_throws ArgumentError SL.uniform_spacing(:x, Float32[5.0, 5.0, 5.0])
end
