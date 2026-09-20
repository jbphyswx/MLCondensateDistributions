using ChainRulesCore: ChainRulesCore
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Cl = MLCD.Closures

"Points where the weight constraint has a root, so the derivative exists to be checked."
function solvable_points()
    points = Tuple{Float64,Float64,Float64,Float64}[]
    for c in (Cl.Larson2001(), Cl.Naumann2013()), sk in (-4.0, -2.0, -0.7, -0.2, 0.2, 0.7, 2.0, 4.0)
        r1, r2 = Cl.width_ratios(c, sk)
        w = Cl._solve_weight(sk, r1, r2)
        w === nothing || push!(points, (w, sk, r1, r2))
    end
    return points
end

Test.@testset "The residual's partials match a central difference" begin
    points = solvable_points()
    Test.@test !isempty(points)

    for (w, sk, r1, r2) in points
        F_w, F_r1, F_r2 = Cl._skew_residual_partials(w, r1, r2)
        h = 1e-6
        num_w = (Cl._skew_residual(w + h, sk, r1, r2) - Cl._skew_residual(w - h, sk, r1, r2)) / 2h
        num_r1 = (Cl._skew_residual(w, sk, r1 + h, r2) - Cl._skew_residual(w, sk, r1 - h, r2)) / 2h
        num_r2 = (Cl._skew_residual(w, sk, r1, r2 + h) - Cl._skew_residual(w, sk, r1, r2 - h)) / 2h

        Test.@test F_w ≈ num_w rtol = 1e-5
        Test.@test F_r1 ≈ num_r1 rtol = 1e-5
        Test.@test F_r2 ≈ num_r2 rtol = 1e-5
    end
end

Test.@testset "The solved weight's derivative matches a finite difference of the solve" begin
    # the point of the rule: differentiating the bisection itself gives a piecewise-constant iterate,
    # so the derivative has to come from the equation rather than from the iteration
    for c in (Cl.Larson2001(), Cl.Naumann2013()), sk in (-4.0, -2.0, -0.7, 0.7, 2.0, 4.0)
        r1, r2 = Cl.width_ratios(c, sk)
        w, pullback = ChainRulesCore.rrule(Cl._solve_weight, sk, r1, r2)
        w === nothing && continue
        _, dsk, dr1, dr2 = pullback(1.0)

        h = 1e-5
        up, dn = Cl._solve_weight(sk, r1, r2 + h), Cl._solve_weight(sk, r1, r2 - h)
        (up === nothing || dn === nothing) && continue
        Test.@test dr2 ≈ (up - dn) / 2h rtol = 1e-4

        up, dn = Cl._solve_weight(sk, r1 + h, r2), Cl._solve_weight(sk, r1 - h, r2)
        (up === nothing || dn === nothing) && continue
        Test.@test dr1 ≈ (up - dn) / 2h rtol = 1e-4

        # sk at fixed widths, which is the partial the implicit rule states directly
        up, dn = Cl._solve_weight(sk + h, r1, r2), Cl._solve_weight(sk - h, r1, r2)
        (up === nothing || dn === nothing) && continue
        Test.@test dsk ≈ (up - dn) / 2h rtol = 1e-4
    end
end

Test.@testset "A skewness with no admissible weight yields no gradient rather than a wrong one" begin
    # the constraint has no root where the component spread cannot be real; the rule must say so
    # instead of returning a number from a failed solve
    r1, r2 = 3.0, 3.0                    # both components wider than the grid variance
    Test.@test Cl._solve_weight(1.0, r1, r2) === nothing

    w, pullback = ChainRulesCore.rrule(Cl._solve_weight, 1.0, r1, r2)
    Test.@test w === nothing
    _, dsk, dr1, dr2 = pullback(1.0)
    Test.@test all(iszero, (dsk, dr1, dr2))
end
