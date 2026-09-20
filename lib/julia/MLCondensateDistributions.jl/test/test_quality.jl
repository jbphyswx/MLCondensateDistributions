using Aqua: Aqua
using ExplicitImports: ExplicitImports
using MLCondensateDistributions: MLCondensateDistributions
using Test: Test

# `ambiguities` and `piracies` are dominated by upstream packages here.
Test.@testset "Aqua" begin
    Aqua.test_all(MLCondensateDistributions; ambiguities = false, piracies = false)
end

Test.@testset "ExplicitImports" begin
    Test.@test ExplicitImports.check_no_implicit_imports(MLCondensateDistributions) === nothing
    Test.@test ExplicitImports.check_no_stale_explicit_imports(MLCondensateDistributions) === nothing
end
