using MLCondensateDistributions: MLCondensateDistributions as MLCD
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Test: Test

const G = MLCD.Grids
const Src = MLCD.Sources

struct Probe{G,F<:NamedTuple} <: Src.AbstractFieldSource
    id::Symbol
    grid::G
    fields::F
end

Src.source_id(s::Probe) = s.id
Src.cases(::Probe; kwargs...) = ["c1"]
Src.case_string(::Probe, case) = String(case)
Src.grid(s::Probe, case) = s.grid
Src.available_fields(s::Probe, case) = collect(keys(s.fields))

function Src.load_slab!(dest::NamedTuple, s::Probe, case, slab::Src.Slab)
    for (name, out) in pairs(dest)
        haskey(s.fields, name) || throw(ArgumentError(
            "source :$(s.id) has no field :$name; it has $(join(keys(s.fields), ", "))"))
        want = view(s.fields[name], slab.ranges...)
        size(out) == size(want) || throw(DimensionMismatch(
            "destination for :$name is $(size(out)) but the slab is $(size(want))"))
        copyto!(out, want)
    end
    return nothing
end

probe_grid() = G.Grid(G.Axis(:x, 4, BSR.Regular(50.0)), G.Axis(:z, 3, BSR.Regular(10.0)))

Test.@testset "A slab is one index range per axis" begin
    g = probe_grid()
    slab = Src.SLAB_ALL(g)
    Test.@test size(slab) === (4, 3)
    Test.@test slab.ranges === (1:4, 1:3)

    sub = Src.Slab(2:3, 1:2)
    Test.@test size(sub) === (2, 2)
    Test.@test Src.Slab([2:3, 1:2]).ranges === sub.ranges
end

Test.@testset "load_slab! fills caller-owned buffers" begin
    g = probe_grid()
    qt = reshape(collect(1.0:12.0), 4, 3)
    w = reshape(collect(101.0:112.0), 4, 3)
    s = Probe(:probe, g, (qt = qt, w = w))

    Test.@test Src.source_id(s) === :probe
    Test.@test sort(Src.available_fields(s, "c1")) == [:qt, :w]
    Test.@test size(Src.grid(s, "c1")) === (4, 3)

    dest = (qt = zeros(4, 3), w = zeros(4, 3))
    Src.load_slab!(dest, s, "c1", Src.SLAB_ALL(g))
    Test.@test dest.qt == qt
    Test.@test dest.w == w

    sub = Src.Slab(2:3, 1:2)
    d2 = (qt = zeros(2, 2),)
    Src.load_slab!(d2, s, "c1", sub)
    Test.@test d2.qt == qt[2:3, 1:2]

    # a destination of the wrong shape is an error, not a silent partial fill
    Test.@test_throws DimensionMismatch Src.load_slab!((qt = zeros(3, 3),), s, "c1", sub)
    Test.@test_throws ArgumentError Src.load_slab!((ql = zeros(2, 2),), s, "c1", sub)
end

Test.@testset "reduce_case drives reduce_fields over a slab" begin
    g = G.Grid(G.Axis(:x, 8, BSR.Regular(50.0)), G.Axis(:z, 6, BSR.Regular(10.0)))
    w = [1.0 * i + 10.0 * j for i in 1:8, j in 1:6]
    s = Probe(:probe, g, (w = w,))

    req = MLCD.Reduce.ReductionRequest(quantities = [MLCD.Quantities.Mean(:w)],
                                       horizontal_extents = [400.0], vertical_extent = 30.0)
    df = MLCD.Reduce.reduce_case(req, s, "c1"; slab = Src.Slab(1:8, 4:6))

    Test.@test size(df, 1) == 1
    Test.@test df.source[1] == "probe"
    Test.@test df.case[1] == "c1"
    Test.@test df.mean_w[1] ≈ sum(w[1:8, 4:6]) / 24
    # the slab's z coordinates keep their absolute position rather than restarting at zero
    Test.@test df.z[1] ≈ 45.0
    Test.@test df.dz[1] == 30.0
end

Test.@testset "Field validation happens before any read" begin
    s = Probe(:probe, probe_grid(), (ql = zeros(4, 3),))

    Test.@test Src.validate_fields(s, "c1", [:ql]) == [:ql]

    # requesting a field the source does not have names both the field and the source
    err = try Src.validate_fields(s, "c1", [:ql, :qi]) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("qi", err.msg)
    Test.@test occursin("probe", err.msg)
    Test.@test occursin("ql", err.msg)

    # an unregistered name fails on the vocabulary, before availability is consulted
    Test.@test_throws ArgumentError Src.validate_fields(s, "c1", [:notafield])
end

Test.@testset "Source registry" begin
    s = Probe(:regprobe, G.Grid(G.Axis(:x, 2, BSR.Regular(1.0))), (qt = zeros(2),))
    Test.@test Src.register!(s) === s
    Test.@test :regprobe in Src.registered_sources()
    Test.@test Src.source(:regprobe) === s

    err = try Src.source(:absent) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("Import the package", err.msg)
end

Test.@testset "Unimplemented source methods throw" begin
    struct Bare <: Src.AbstractFieldSource end
    Test.@test_throws MethodError Src.source_id(Bare())
    Test.@test_throws MethodError Src.available_fields(Bare(), "c")
    Test.@test_throws MethodError Src.grid(Bare(), "c")
end
