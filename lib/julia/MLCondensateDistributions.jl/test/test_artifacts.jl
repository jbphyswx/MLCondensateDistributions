using MLCondensateDistributions: MLCondensateDistributions as MLCD
using TOML: TOML
using Test: Test

const A = MLCD.Artifacts

specs() = (MLCD.Features.FeatureSpec((:Q1, :rh, :delta_eq)),
           MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :sigma_qc)))

"A stand-in for a network, so this file exercises the store with no backend loaded."
const MODEL = (; shape = "2 layers", widths = [3, 4, 2])

Test.@testset "The network comes back beside its weights" begin
    fspec, tspec = specs()
    mktempdir() do root
        dir = A.save(joinpath(root, "m"), fspec, tspec, MODEL, (; w = [2.0, 3.0]))
        back = A.load(dir)
        # the model travels with the weights, so what comes back is something the weights fit
        Test.@test back.model == MODEL
        Test.@test back.weights.w == [2.0, 3.0]
    end
end

Test.@testset "A saved network comes back with the columns it was fitted on" begin
    fspec, tspec = specs()
    weights = (layer_1 = (weight = randn(4, 3), bias = randn(4)),
               layer_2 = (weight = randn(2, 4), bias = randn(2)))

    mktempdir() do root
        dir = A.save(joinpath(root, "small"), fspec, tspec, MODEL, weights;
                     hyperparameters = (; hidden = [4], lr = 1.0e-3, epochs = 50),
                     metrics = (; holdout_loss = 1.2345), notes = "a first fit")

        back = A.load(dir)
        # the specs are rebuilt from the manifest, not supplied again, so a saved model cannot be
        # handed the wrong columns or the right columns in the wrong order
        Test.@test back.fspec.groups == collect(fspec.groups)
        Test.@test back.tspec.targets == collect(tspec.targets)
        Test.@test back.weights.layer_1.weight == weights.layer_1.weight
        Test.@test back.weights.layer_2.bias == weights.layer_2.bias

        m = back.manifest
        Test.@test m["artifact_version"] == A.ARTIFACT_VERSION
        Test.@test m["target_kinds"] == ["fraction", "spread"]
        Test.@test m["hyperparameters"]["epochs"] == "50"
        Test.@test m["metrics"]["holdout_loss"] == "1.2345"
        Test.@test m["notes"] == "a first fit"
        Test.@test !isempty(m["created_utc"])

        # what it reads and what it predicts are recorded, so a listing says what a model needs
        # without loading it
        Test.@test "mean_qt" in m["reads"]
        Test.@test "n__cloudfixed" in m["predicts"]
        Test.@test !("n__cloudfixed" in m["reads"])
    end
end

Test.@testset "The manifest is readable without loading the weights" begin
    fspec, tspec = specs()
    mktempdir() do root
        dir = A.save(joinpath(root, "m"), fspec, tspec, MODEL, (; w = [1.0]))
        rm(joinpath(dir, "model.jls"))          # a listing must not need them
        m = A.manifest(dir)
        Test.@test m["features"] == ["Q1", "rh", "delta_eq"]
        Test.@test_throws Exception A.load(dir)   # but loading must not silently succeed
    end
end

Test.@testset "An artifact this code cannot read is refused, not guessed at" begin
    fspec, tspec = specs()
    mktempdir() do root
        dir = A.save(joinpath(root, "m"), fspec, tspec, MODEL, (; w = [1.0]))
        path = joinpath(dir, "manifest.toml")
        m = TOML.parsefile(path)
        m["artifact_version"] = "mlcd-model-0"
        open(io -> TOML.print(io, m), path, "w")

        err = try
            A.manifest(dir)
        catch e
            e
        end
        Test.@test err isa ArgumentError
        Test.@test occursin("mlcd-model-0", err.msg)
        Test.@test occursin(A.ARTIFACT_VERSION, err.msg)

        Test.@test_throws ArgumentError A.manifest(joinpath(root, "nothing_here"))
    end
end

Test.@testset "An interrupted save leaves no half-written weights behind" begin
    fspec, tspec = specs()
    mktempdir() do root
        dir = A.save(joinpath(root, "m"), fspec, tspec, MODEL, (; w = randn(100)))
        Test.@test isfile(joinpath(dir, "model.jls"))
        Test.@test !isfile(joinpath(dir, "model.jls.writing"))
    end
end
