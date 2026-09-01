using Aqua
using ExplicitImports
using MLCondensateDistributions: MLCondensateDistributions

# MLCondensateDistributions is an application with many heavy dependencies and submodules, so
# `ambiguities`/`piracies` are dominated by upstream packages and are not meaningful here; we check
# the invariants that matter for an app: no stale/missing-compat deps, consistent project files,
# no undefined exports, and clean explicit imports.
@testset "Aqua quality" begin
    Aqua.test_all(MLCondensateDistributions; ambiguities = false, piracies = false)
end

@testset "ExplicitImports" begin
    @test ExplicitImports.check_no_implicit_imports(MLCondensateDistributions) === nothing
    @test ExplicitImports.check_no_stale_explicit_imports(MLCondensateDistributions) === nothing
end
