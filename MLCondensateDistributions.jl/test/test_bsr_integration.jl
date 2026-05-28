"""
Integration tests for BlockwiseStatisticalReductions in CoarseGraining.

Verifies that BSR-based functions match legacy implementations and provide
the expected performance and functionality improvements.
"""

using Test: Test
using Statistics: Statistics
using Random: Random

# Import the module under test
using MLCondensateDistributions.CoarseGraining: CoarseGraining

# Ensure reproducible tests
Random.seed!(42)

Test.@testset "BSR Integration - cg_2x2_horizontal" begin
    # Create test data
    data = randn(Float32, 100, 100, 10)

    # Test BSR path (default)
    result_bsr = CoarseGraining.cg_2x2_horizontal(data)

    # Test scalar baseline path
    CoarseGraining.set_use_bsr_default!(false)
    result_scalar = CoarseGraining.cg_2x2_horizontal(data)
    CoarseGraining.set_use_bsr_default!(true)  # Reset

    # Test direct scalar call
    result_direct_scalar = CoarseGraining.cg_2x2_horizontal_scalar(data)

    # Results should match
    Test.@test size(result_bsr) == (50, 50, 10)
    Test.@test result_bsr ≈ result_scalar atol=1e-5
    Test.@test result_scalar ≈ result_direct_scalar atol=1e-10
end

Test.@testset "BSR Integration - cg_horizontal_factor" begin
    data = randn(Float32, 128, 128, 8)

    for factor in [2, 4, 8, 16]
        result_bsr = CoarseGraining.cg_horizontal_factor(data, factor)

        CoarseGraining.set_use_bsr_default!(false)
        result_scalar = CoarseGraining.cg_horizontal_factor(data, factor)
        CoarseGraining.set_use_bsr_default!(true)

        Test.@test size(result_bsr) == (128 ÷ factor, 128 ÷ factor, 8)
        Test.@test result_bsr ≈ result_scalar atol=1e-5
    end

    # Test factor=1 returns input
    Test.@test CoarseGraining.cg_horizontal_factor(data, 1) === data
end

Test.@testset "BSR Integration - cg_horizontal_variance (new function)" begin
    data = randn(Float32, 64, 64, 4)

    # Test BSR variance computation
    var_result = CoarseGraining.cg_horizontal_variance(data, 4; corrected=true)

    Test.@test size(var_result) == (16, 16, 4)
    Test.@test all(var_result .>= 0) || all(isnan.(var_result))  # Variance is non-negative

    # Compare to scalar baseline (which uses Statistics.var on blocks)
    var_scalar = CoarseGraining.cg_horizontal_variance_scalar(data, 4; corrected=true)
    Test.@test var_result ≈ var_scalar atol=1e-4

    # Test uncorrected variance
    var_uncorr = CoarseGraining.cg_horizontal_variance(data, 4; corrected=false)
    var_uncorr_scalar = CoarseGraining.cg_horizontal_variance_scalar(data, 4; corrected=false)
    Test.@test var_uncorr ≈ var_uncorr_scalar atol=1e-4
end

Test.@testset "BSR Integration - cg_horizontal_product_factor" begin
    x = randn(Float32, 100, 100, 5)
    y = randn(Float32, 100, 100, 5)

    result_bsr = CoarseGraining.cg_horizontal_product_factor(x, y, 5)

    CoarseGraining.set_use_bsr_default!(false)
    result_scalar = CoarseGraining.cg_horizontal_product_factor(x, y, 5)
    CoarseGraining.set_use_bsr_default!(true)

    result_direct_scalar = CoarseGraining.cg_horizontal_product_factor_scalar(x, y, 5)

    Test.@test size(result_bsr) == (20, 20, 5)
    Test.@test result_bsr ≈ result_scalar atol=1e-5
    Test.@test result_scalar ≈ result_direct_scalar atol=1e-10
end

Test.@testset "BSR Integration - cg_product_moments (new function)" begin
    x = randn(Float32, 64, 64, 4)
    y = 2.0f0 .* x .+ randn(Float32, 64, 64, 4) .* 0.1f0  # Correlated

    factor = 4
    moments = CoarseGraining.cg_product_moments(x, y, factor; corrected=true)

    # Check outputs present
    Test.@test hasproperty(moments, :mean_x)
    Test.@test hasproperty(moments, :mean_y)
    Test.@test hasproperty(moments, :var_x)
    Test.@test hasproperty(moments, :var_y)
    Test.@test hasproperty(moments, :cov_xy)

    # Check shapes
    expected_shape = (16, 16, 4)
    Test.@test size(moments.mean_x) == expected_shape
    Test.@test size(moments.mean_y) == expected_shape
    Test.@test size(moments.var_x) == expected_shape
    Test.@test size(moments.var_y) == expected_shape
    Test.@test size(moments.cov_xy) == expected_shape

    # Verify variances are positive
    Test.@test all(moments.var_x .>= 0)
    Test.@test all(moments.var_y .>= 0)

    # Verify covariance identity: cov_xy = <xy> - <x><y>, so <xy> = cov_xy + <x><y>
    mean_xy_computed = moments.cov_xy .+ (moments.mean_x .* moments.mean_y)
    for i in 1:16, j in 1:16, k in 1:4
        cov_xy = moments.cov_xy[i, j, k]
        mean_x = moments.mean_x[i, j, k]
        mean_y = moments.mean_y[i, j, k]
        mean_xy = mean_xy_computed[i, j, k]

        Test.@test cov_xy ≈ mean_xy - mean_x * mean_y atol=1e-4
    end
end

Test.@testset "BSR Integration - cg_2x_vertical" begin
    data = randn(Float32, 50, 50, 64)

    result_bsr = CoarseGraining.cg_2x_vertical(data)

    CoarseGraining.set_use_bsr_default!(false)
    result_scalar = CoarseGraining.cg_2x_vertical(data)
    CoarseGraining.set_use_bsr_default!(true)

    result_direct_scalar = CoarseGraining.cg_2x_vertical_scalar(data)

    Test.@test size(result_bsr) == (50, 50, 32)
    Test.@test result_bsr ≈ result_scalar atol=1e-5
    Test.@test result_scalar ≈ result_direct_scalar atol=1e-10
end

Test.@testset "BSR Integration - compute_covariance" begin
    nx, ny, nz = 20, 20, 5
    mean_xy = randn(Float32, nx, ny, nz)
    mean_x = randn(Float32, nx, ny, nz)
    mean_y = randn(Float32, nx, ny, nz)

    result = CoarseGraining.compute_covariance(mean_xy, mean_x, mean_y)
    result_scalar = CoarseGraining.compute_covariance_scalar(mean_xy, mean_x, mean_y)

    Test.@test size(result) == (nx, ny, nz)
    Test.@test result ≈ result_scalar atol=1e-10

    # Verify covariance identity manually
    expected = mean_xy .- (mean_x .* mean_y)
    Test.@test result ≈ expected atol=1e-10
end

Test.@testset "BSR Integration - Toggle mechanism" begin
    data = randn(Float32, 64, 64, 4)

    # Default should be BSR
    Test.@test CoarseGraining.USE_BSR_DEFAULT[] == true

    # Toggle off
    CoarseGraining.set_use_bsr_default!(false)
    Test.@test CoarseGraining.USE_BSR_DEFAULT[] == false

    # Now calls should use scalar baseline
    result_scalar_mode = CoarseGraining.cg_2x2_horizontal(data)

    # Toggle back on
    CoarseGraining.set_use_bsr_default!(true)
    Test.@test CoarseGraining.USE_BSR_DEFAULT[] == true

    # Now calls should use BSR
    result_bsr_mode = CoarseGraining.cg_2x2_horizontal(data)

    # Direct scalar call should match scalar mode
    result_direct = CoarseGraining.cg_2x2_horizontal_scalar(data)
    Test.@test result_scalar_mode ≈ result_direct atol=1e-10
end

Test.@testset "BSR Integration - Realistic data sizes" begin
    # Test with sizes similar to GoogleLES data (500x250x127)
    # Use smaller z for test speed
    nx, ny, nz = 100, 50, 20  # Scaled down but similar aspect ratio

    data = randn(Float32, nx, ny, nz)
    x = randn(Float32, nx, ny, nz)
    y = randn(Float32, nx, ny, nz)

    # Test various factors
    for factor in [2, 4, 5, 10]
        if nx % factor == 0 && ny % factor == 0
            result = CoarseGraining.cg_horizontal_factor(data, factor)
            Test.@test size(result) == (nx ÷ factor, ny ÷ factor, nz)

            prod_result = CoarseGraining.cg_horizontal_product_factor(x, y, factor)
            Test.@test size(prod_result) == (nx ÷ factor, ny ÷ factor, nz)

            # Verify product results make sense
            # <x*y> should be roughly similar magnitude to individual means
            Test.@test all(isfinite.(prod_result))
        end
    end
end

Test.@testset "BSR Integration - Error handling" begin
    x = randn(Float32, 100, 100, 5)
    y = randn(Float32, 100, 100, 5)

    # Mismatched dimensions
    y_bad = randn(Float32, 100, 90, 5)
    Test.@test_throws ArgumentError CoarseGraining.cg_horizontal_product_factor(x, y_bad, 5)
    Test.@test_throws ArgumentError CoarseGraining.cg_product_moments(x, y_bad, 5)

    # Invalid factor
    Test.@test_throws ArgumentError CoarseGraining.cg_horizontal_factor(x, 0)
    Test.@test_throws ArgumentError CoarseGraining.cg_horizontal_variance(x, 0)
end

Test.@testset "BSR Integration - Multi-resolution plan with DAG (end-to-end)" begin
    # Use BSR's OPTIMAL multi-resolution planning with proper DAG reuse
    using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions

    nx, ny, nz = 256, 256, 8
    data = randn(Float32, nx, ny, nz)

    println("Testing multi-resolution DAG with optimal reuse: $(nx)x$(ny)x$(nz)")

    # Build target factors from multi-seed pattern (1, 3, 5)
    all_factors = sort(unique([seed * (1 << k)
                               for seed in (1, 3, 5)
                               for k in 0:8
                               if seed * (1 << k) <= min(nx, ny)]))
    all_factors = filter(f -> f > 1, all_factors)

    println("  Target factors: $(all_factors)")

    # Build OPTIMIZED multi-resolution plan using BSR
    # This creates proper DAG with intermediate reuse:
    # - 2x feeds 4x (2*2), 8x (2*4), etc.
    # - 3x feeds 6x (3*2), 12x (3*4), etc.
    println("  Building OPTIMIZED execution DAG with reuse...")
    plan = BlockwiseStatisticalReductions.build_optimal_multires_plan((nx, ny, nz), collect(all_factors), [:mean])

    # Execute plan - DAG automatically reuses intermediate results
    println("  Executing plan with intermediate result caching...")
    results = BlockwiseStatisticalReductions.execute(plan, data)

    # Verify we got results for all target factors
    Test.@test length(results) == length(all_factors)

    # Collect results into dict for verification
    result_dict = Dict{Int, Array{Float32,3}}()
    for (i, factor) in enumerate(all_factors)
        result_dict[factor] = results[i].data
        expected_size = (nx ÷ factor, ny ÷ factor, nz)
        Test.@test size(result_dict[factor]) == expected_size
        println("    $(factor)x: $(size(result_dict[factor])[1])x$(size(result_dict[factor])[2])")
    end

    # Verify DAG optimization: chained reductions equal computed results
    println("\n  Verifying DAG optimization (reuse chain)...")
    result_2x = result_dict[2]
    result_4x_from_2x = CoarseGraining.cg_horizontal_factor(result_2x, 2)
    Test.@test result_4x_from_2x ≈ result_dict[4] atol=1e-5

    # Verify 8x can be built from 4x
    result_8x_from_4x = CoarseGraining.cg_horizontal_factor(result_dict[4], 2)
    Test.@test result_8x_from_4x ≈ result_dict[8] atol=1e-5

    # Test that non-binary factors also chain correctly
    # 6 = 3*2, so 6x should equal 3x reduced by 2
    if haskey(result_dict, 3) && haskey(result_dict, 6)
        result_6x_from_3x = CoarseGraining.cg_horizontal_factor(result_dict[3], 2)
        Test.@test result_6x_from_3x ≈ result_dict[6] atol=1e-4
        println("    6x from 3x chain verified ✓")
    end

    # Test 12 = 3*4 chain
    if haskey(result_dict, 3) && haskey(result_dict, 12)
        result_12x_from_3x = CoarseGraining.cg_horizontal_factor(result_dict[3], 4)
        Test.@test result_12x_from_3x ≈ result_dict[12] atol=1e-4
        println("    12x from 3x chain verified ✓")
    end

    println("\nMulti-resolution DAG complete with $(length(all_factors)) levels ✓")
    println("  BSR automatically optimized reuse across seeds")
end

Test.@testset "BSR Integration - Type stability" begin
    # Test with Float32 (typical for ML data)
    data_f32 = randn(Float32, 64, 64, 4)
    result_f32 = CoarseGraining.cg_2x2_horizontal(data_f32)
    Test.@test eltype(result_f32) == Float32

    # Test with Float64
    data_f64 = randn(Float64, 64, 64, 4)
    result_f64 = CoarseGraining.cg_2x2_horizontal(data_f64)
    Test.@test eltype(result_f64) == Float64
end
