using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const FIGHERE = @__DIR__

# guarded so this file runs on its own as well as through runtests.jl, which has already included
# these; re-including a module would replace the binding the earlier testsets are still using
for (name, path) in ((:Substitutions, "../src/substitutions.jl"), (:Catalog, "../src/catalog.jl"),
                     (:Evaluate, "../src/evaluate.jl"), (:Calibrate, "../src/calibrate.jl"),
                     (:Sensitivity, "../src/sensitivity.jl"), (:Skill, "../src/skill.jl"),
                     (:Figures, "../src/figures.jl"), (:MakeFixture, "make_fixture.jl"))
    isdefined(Main, name) || include(joinpath(FIGHERE, path))
end

using .Catalog: Catalog
using .Evaluate: Evaluate
using .Calibrate: Calibrate
using .Sensitivity: Sensitivity
using .Skill: Skill
using .Figures: Figures
using .MakeFixture: MakeFixture

if !isdefined(Main, :TP)
    TP = MakeFixture.stub_provider()
end
if !isdefined(Main, :TRUTH)
    TRUTH = Evaluate.truth
end

"""
Every table the figures consume, built from the fixture: predictions at both modes for every catalogue
closure the fixture can feed, plus the skill, sensitivity and parameter tables derived from them.
"""
function figure_tables()
    gen = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = copy(MakeFixture.synthetic_rows(gen, TP))
    # a flux truth from constants that are not the published ones, so retuning has something to find
    tflux = MLCD.Closures.CuijpersBechtoldFlux(decay = 2.3)
    rows[!, :m2_ql_w] = [MLCD.Closures.evaluate(tflux,
                             MLCD.ClosureInputs.closure_inputs(r, tflux, TP)).flux_wql
                         for r in DataFrames.eachrow(rows)]

    pred, sens, pars = DataFrames.DataFrame(), DataFrames.DataFrame(), DataFrames.DataFrame()
    verdicts = Dict{Symbol,Symbol}()
    for e in Catalog.entries()
        c0 = Catalog.published(e)
        probe = MLCD.ClosureInputs.closure_inputs(first(DataFrames.eachrow(rows)), c0, TP)
        MLCD.Closures.can_evaluate(c0, probe) || continue
        target = first(e.targets)
        f = Calibrate.fit_closure(c0, rows, target, TP, TRUTH)
        for (mode, c) in ((:published, f.published), (:calibrated, f.calibrated))
            t = Evaluate.evaluate_rows(rows, e, c, mode, TP; source = "fixture")
            pred = DataFrames.nrow(pred) == 0 ? t : vcat(pred, t; cols = :union)
        end
        st = Sensitivity.sensitivity_rows(c0, rows, target, TP, TRUTH; closure_id = e.id)
        DataFrames.nrow(st) > 0 &&
            (sens = DataFrames.nrow(sens) == 0 ? st : vcat(sens, st; cols = :union))
        pt = Calibrate.parameter_rows(f; closure_id = e.id, citation = e.citation)
        DataFrames.nrow(pt) > 0 &&
            (pars = DataFrames.nrow(pars) == 0 ? pt : vcat(pars, pt; cols = :union))
        verdicts[e.id] = Skill.verdict(
            skill_published = 1 - f.loss_published, skill_calibrated = 1 - f.loss_calibrated,
            parametric_gain = Calibrate.parametric_gain(f),
            max_dskill = Sensitivity.max_abs_dskill(c0, st),
            width_fraction_max = Sensitivity.max_width_fraction(c0, st))
    end
    return (; rows, pred, skill = Skill.skill_rows(pred), sens, pars, verdicts)
end

Test.@testset "Every figure renders from the fixture tables" begin
    t = figure_tables()
    Test.@test DataFrames.nrow(t.pred) > 0
    Test.@test DataFrames.nrow(t.skill) > 0
    Test.@test DataFrames.nrow(t.sens) > 0
    Test.@test DataFrames.nrow(t.pars) > 0

    mktempdir() do dir
        made = [Figures.closure_scatter(t.pred, joinpath(dir, "scatter.png")),
                Figures.skill_matrix(t.skill, joinpath(dir, "skill.png")),
                Figures.published_vs_calibrated(t.skill, joinpath(dir, "pubcal.png");
                                                verdicts = t.verdicts),
                Figures.skill_profiles(t.pred, joinpath(dir, "profiles.png")),
                Figures.elasticity_tornado(t.sens, joinpath(dir, "tornado.png")),
                Figures.parameter_displacement(t.pars, joinpath(dir, "displacement.png")),
                Figures.coverage_matrix(t.skill, joinpath(dir, "coverage.png"))]
        Test.@test length(made) == 7
        for p in made
            Test.@test isfile(p)
            # a Makie figure that drew nothing still writes a file, so the size is the real check
            Test.@test filesize(p) > 2000
        end
    end
end

Test.@testset "A figure refuses an unusable table rather than writing an empty one" begin
    t = figure_tables()
    empty = DataFrames.DataFrame()
    mktempdir() do dir
        p = joinpath(dir, "x.png")
        # every figure refuses the same way, rather than one of them failing on whichever column a
        # dependency happened to reach first
        Test.@test_throws ArgumentError Figures.closure_scatter(empty, p)
        Test.@test_throws ArgumentError Figures.skill_matrix(empty, p)
        Test.@test_throws ArgumentError Figures.coverage_matrix(empty, p)
        Test.@test_throws ArgumentError Figures.published_vs_calibrated(empty, p)
        Test.@test_throws ArgumentError Figures.skill_profiles(empty, p)
        Test.@test_throws ArgumentError Figures.elasticity_tornado(empty, p)
        Test.@test_throws ArgumentError Figures.parameter_displacement(empty, p)
        # a target no closure predicts leaves nothing to scatter
        Test.@test_throws ArgumentError Figures.closure_scatter(t.pred, p; target = :nonsense)
        Test.@test_throws ArgumentError Figures.skill_profiles(t.pred, p; target = :nonsense)
        # and no file is left behind by a refusal
        Test.@test !isfile(p)
    end
end
