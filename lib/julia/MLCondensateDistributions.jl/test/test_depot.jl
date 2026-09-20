using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Depot = MLCD.Depot

Test.@testset "Depot" begin
    d = Depot.DataDepot("/tmp/mlcd_depot_probe")
    Test.@test d.root == "/tmp/mlcd_depot_probe"
    Test.@test Depot.resolve(d, :processed) == "/tmp/mlcd_depot_probe/processed"
    Test.@test Depot.resolve(d, :processed, "swirl_lm", "202601") ==
        "/tmp/mlcd_depot_probe/processed/swirl_lm/202601"
    Test.@test Depot.resolve(d, :models) == "/tmp/mlcd_depot_probe/models"

    # relative roots are made absolute
    Test.@test isabspath(Depot.DataDepot("relative/bit").root)

    # unknown kind names the known ones
    err = try Depot.resolve(d, :nope); catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("processed", err.msg)

    # env var route
    withenv(Depot.ROOT_ENV_VAR => "/tmp/mlcd_from_env") do
        Test.@test Depot.DataDepot().root == "/tmp/mlcd_from_env"
    end
    # explicit root beats the env var
    withenv(Depot.ROOT_ENV_VAR => "/tmp/mlcd_from_env") do
        Test.@test Depot.DataDepot(; root = "/tmp/explicit").root == "/tmp/explicit"
    end

    # config route
    cfg = tempname() * ".toml"
    write(cfg, "data_root = \"/tmp/mlcd_from_toml\"\n")
    withenv(Depot.ROOT_ENV_VAR => nothing) do
        Test.@test Depot.DataDepot(; config = cfg).root == "/tmp/mlcd_from_toml"
        # NO DEFAULT: nothing supplied must throw, never silently pick a root
        Test.@test_throws ArgumentError Depot.DataDepot()
        bad = tempname() * ".toml"; write(bad, "other = 1\n")
        Test.@test_throws ArgumentError Depot.DataDepot(; config = bad)
        Test.@test_throws ArgumentError Depot.DataDepot(; config = tempname() * ".toml")
    end

    # Depot.prepare! creates
    tmp = mktempdir()
    p = Depot.prepare!(Depot.DataDepot(tmp), :figures, "poc")
    Test.@test isdir(p)
    rm(tmp; recursive = true)
end

Test.@testset "A relative root in a config resolves against the config, not the caller" begin
    mktempdir() do dir
        sub = joinpath(dir, "experiment")
        mkpath(sub)
        cfg = joinpath(sub, "config.toml")
        write(cfg, "data_root = \"../shared\"\n")
        expected = abspath(joinpath(dir, "shared"))

        withenv(Depot.ROOT_ENV_VAR => nothing) do
            # the same config gives the same root regardless of where the process is running
            here = pwd()
            try
                cd(dir);   Test.@test Depot.DataDepot(; config = cfg).root == expected
                cd(sub);   Test.@test Depot.DataDepot(; config = cfg).root == expected
                cd(tempdir()); Test.@test Depot.DataDepot(; config = cfg).root == expected
            finally
                cd(here)
            end
        end

        # an absolute root is taken as given
        write(cfg, "data_root = \"/tmp/absolute_depot\"\n")
        withenv(Depot.ROOT_ENV_VAR => nothing) do
            Test.@test Depot.DataDepot(; config = cfg).root == "/tmp/absolute_depot"
        end
    end
end
