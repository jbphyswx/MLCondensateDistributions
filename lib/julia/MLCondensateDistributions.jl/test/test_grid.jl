using MLCondensateDistributions: MLCondensateDistributions as MLCD
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using Test: Test

const G = MLCD.Grids

Test.@testset "Grid axes carry BSR spacing" begin
    ax = G.Axis(:x, 8, BSR.Regular(50.0); periodic = true)
    Test.@test ax.length == 8
    Test.@test ax.spacing isa BSR.AxisSpacing
    Test.@test G.mean_step(ax) == 50.0
    Test.@test G.extent_of(ax) == 400.0
    Test.@test ax.periodic
    Test.@test !ax.staggered

    # an axis is parametric in its spacing, so a Float32 grid stays Float32
    a32 = G.Axis(:z, 4, BSR.Regular(12.5f0))
    Test.@test typeof(a32.spacing.step) === Float32
    Test.@test isconcretetype(typeof(a32))

    z = G.Axis(:z, 3, BSR.Edges([0.0, 10.0, 30.0, 70.0]))
    Test.@test G.extent_of(z) == 70.0

    Test.@test_throws ArgumentError G.Axis(:nonsense, 4, BSR.Regular(1.0))
    Test.@test_throws ArgumentError G.Axis(:x, 0, BSR.Regular(1.0))
    # edges must describe exactly as many cells as there are samples
    Test.@test_throws DimensionMismatch G.Axis(:z, 5, BSR.Edges([0.0, 1.0, 2.0]))
end

Test.@testset "A window extent is exact" begin
    z = BSR.Edges([0.0, 10.0, 30.0, 70.0])
    Test.@test G.extent_of(z, 1:2) == 30.0
    Test.@test G.extent_of(z, 2:3) == 60.0

    # every equal-length window of a regular axis reports one identical extent, so a requested
    # scale cannot split into several values differing in the last digits
    sp = BSR.Regular(48.8)
    Test.@test length(unique([G.extent_of(sp, o:(o + 3)) for o in 1:40])) == 1
    Test.@test G.extent_of(sp, 1:4) == 4 * 48.8
end

Test.@testset "Grid roles" begin
    g = G.Grid(G.Axis(:x, 4, BSR.Regular(50.0)),
               G.Axis(:y, 6, BSR.Regular(25.0)),
               G.Axis(:z, 3, BSR.Edges([0.0, 10.0, 30.0, 70.0])))
    Test.@test G.rank(g) == 3
    Test.@test G.roles(g) === (:x, :y, :z)
    Test.@test size(g) === (4, 6, 3)
    Test.@test G.hasrole(g, :z)
    Test.@test !G.hasrole(g, :time)
    Test.@test G.axis(g, :y).length == 6
    # roles are a tuple of the grid's own type, so reading them allocates nothing
    Test.@test @allocated(G.roles(g)) == 0
    # extents are measured per axis, never assumed square
    Test.@test G.extent_of(G.axis(g, :x)) == 200.0
    Test.@test G.extent_of(G.axis(g, :y)) == 150.0

    err = try G.axis(g, :track) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin(":x", err.msg)

    Test.@test_throws ArgumentError G.Grid(G.Axis(:x, 2, BSR.Regular(1.0)),
                                           G.Axis(:x, 2, BSR.Regular(1.0)))
    # a curtain is parameterised by :track OR by (:x, :y), never both
    Test.@test_throws ArgumentError G.Grid(G.Axis(:track, 2, BSR.Regular(1.0)),
                                           G.Axis(:x, 2, BSR.Regular(1.0)))

    # a 2-D curtain is the same object with different roles present
    curtain = G.Grid(G.Axis(:track, 100, BSR.Regular(1000.0)), G.Axis(:z, 20, BSR.Regular(100.0)))
    Test.@test G.rank(curtain) == 2
    Test.@test G.hasrole(curtain, :track)
    Test.@test !G.hasrole(curtain, :x)
end

Test.@testset "Slicing a grid keeps absolute coordinates" begin
    g = G.Grid(G.Axis(:x, 4, BSR.Regular(50.0); periodic = true),
               G.Axis(:z, 3, BSR.Edges([0.0, 10.0, 30.0, 70.0])))

    sub = G.slice(g, (2:3, 2:3))
    Test.@test size(sub) === (2, 2)
    Test.@test G.spacing_of(sub, :x).first == 50.0
    Test.@test G.spacing_of(sub, :z).edges == [10.0, 30.0, 70.0]
    # a strict sub-block of a periodic axis is no longer periodic
    Test.@test !G.axis(sub, :x).periodic

    whole = G.slice(g, (1:4, 1:3))
    Test.@test G.axis(whole, :x).periodic
    Test.@test G.spacing_of(whole, :x).first == 0.0

    Test.@test_throws DimensionMismatch G.slice(g, (1:2,))
end
