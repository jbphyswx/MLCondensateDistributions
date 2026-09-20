using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Sp = MLCD.Split

"Rows for `ncases` cases, each at several window sizes and heights, as one case's rows really look."
function case_rows(; ncases = 40, nscales = 3, nz = 4)
    rows = NamedTuple[]
    for c in 1:ncases, w in 1:nscales, k in 1:nz
        push!(rows, (source = "s", case = "c$c", extent_x = 100.0 * 2^w, z = 100.0 * k))
    end
    return rows
end

Test.@testset "A case goes to one part entire" begin
    rows = case_rows()
    labels = Sp.assign_split(rows, Sp.SplitSpec(:train => 0.8, :test => 0.2))

    Test.@test length(labels) == length(rows)
    Test.@test all(l -> l in (:train, :test), labels)

    # the point of the module: no case has rows in two parts, so no window is scored against a
    # window over the same air in the other part
    parts_of = Dict{String,Set{Symbol}}()
    for (row, l) in zip(rows, labels)
        push!(get!(parts_of, Sp.case_key(row), Set{Symbol}()), l)
    end
    Test.@test all(p -> length(p) == 1, values(parts_of))
    Test.@test length(parts_of) == 40
    # both parts got cases
    Test.@test length(unique(labels)) == 2
end

Test.@testset "A case stays where it was when more cases arrive, or the rows are reordered" begin
    spec = Sp.SplitSpec(:train => 0.8, :test => 0.2)
    small = case_rows(ncases = 10)
    big = case_rows(ncases = 50)
    by_case(rows, labels) = Dict(r.case => l for (r, l) in zip(rows, labels))

    a = by_case(small, Sp.assign_split(small, spec))
    b = by_case(big, Sp.assign_split(big, spec))
    for c in keys(a)
        Test.@test a[c] == b[c]
    end

    perm = reverse(eachindex(small))
    Test.@test by_case(small[perm], Sp.assign_split(small[perm], spec)) == a
end

Test.@testset "Asking for a fraction of the cases gets roughly that fraction" begin
    rows = case_rows(ncases = 2000, nscales = 1, nz = 1)
    labels = Sp.assign_split(rows, Sp.SplitSpec(:train => 0.7, :val => 0.15, :test => 0.15))
    share(l) = count(==(l), labels) / length(labels)

    Test.@test share(:train) ≈ 0.7 atol = 0.04
    Test.@test share(:val) ≈ 0.15 atol = 0.04
    Test.@test share(:test) ≈ 0.15 atol = 0.04
end

Test.@testset "A malformed split is refused rather than normalised" begin
    Test.@test_throws ArgumentError Sp.SplitSpec()
    Test.@test_throws ArgumentError Sp.SplitSpec(:train => 0.7, :test => 0.2)
    Test.@test_throws ArgumentError Sp.SplitSpec(:train => 0.7, :test => 0.7)
    Test.@test_throws ArgumentError Sp.SplitSpec(:train => 1.5, :test => -0.5)
    Test.@test_throws ArgumentError Sp.SplitSpec(:train => 0.5, :train => 0.5)

    err = try
        Sp.assign_split([(z = 1.0,)], Sp.SplitSpec(:train => 1.0))
    catch e
        e
    end
    Test.@test err isa ArgumentError
    Test.@test occursin("source", err.msg)
end
