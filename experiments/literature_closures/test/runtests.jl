using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const HERE = @__DIR__

include(joinpath(HERE, "..", "src", "substitutions.jl"))
include(joinpath(HERE, "..", "src", "catalog.jl"))
include(joinpath(HERE, "..", "src", "evaluate.jl"))
include(joinpath(HERE, "..", "src", "calibrate.jl"))
include(joinpath(HERE, "..", "src", "sensitivity.jl"))
include(joinpath(HERE, "..", "src", "skill.jl"))
include(joinpath(HERE, "make_fixture.jl"))

using .Substitutions: Substitutions
using .Catalog: Catalog
using .Evaluate: Evaluate
using .Calibrate: Calibrate
using .Sensitivity: Sensitivity
using .Skill: Skill
using .MakeFixture: MakeFixture

const TP = MakeFixture.stub_provider()
const TRUTH = Evaluate.truth

Test.@testset "Undecided constants block, and never default" begin
    Test.@test !isempty(Substitutions.unresolved())
    for s in Substitutions.unresolved()
        Test.@test_throws ArgumentError Substitutions.substituted(s.key)
    end
    for s in Substitutions.registry()
        Substitutions.isdecided(s) || continue
        Test.@test Substitutions.substituted(s.key) !== nothing
        Test.@test !isempty(s.origin)
    end
    Test.@test_throws ArgumentError Substitutions.substituted(:not_a_constant)
end

Test.@testset "The catalogue and the constants registry cannot drift apart" begin
    keys_ = Set(s.key for s in Substitutions.registry())
    for e in Catalog.entries()
        for k in e.needs
            Test.@test k in keys_
        end
        Test.@test !isempty(e.citation)
        Test.@test !isempty(e.targets)
        Test.@test Catalog.entry(e.id) === e
    end
    Test.@test_throws ArgumentError Catalog.entry(:not_a_closure)

    # the published instance is the closure type's own default, so a value retyped here would differ
    Test.@test MLCD.Closures.parameter_values(Catalog.published(Catalog.entry(:dg_larson))) ===
               MLCD.Closures.parameter_values(MLCD.Closures.Larson2001())
    Test.@test MLCD.Closures.parameter_values(Catalog.published(Catalog.entry(:ramp_lmdz))) ===
               MLCD.Closures.parameter_values(MLCD.Closures.lmdz_ramp())

    # everything the closures need that is still undecided is reported as blocking those closures
    open_ = [s.key for s in Substitutions.unresolved()]
    Test.@test :dg_larson in Catalog.blocked_by(open_)
    Test.@test :field_furtado in Catalog.blocked_by(open_)
end

Test.@testset "A fit recovers the constants that generated the rows" begin
    # two constants, from rows whose truth IS Larson2001 at alpha = 3, gamma = 0.4
    true_dg = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = MakeFixture.synthetic_rows(true_dg, TP)
    Test.@test size(rows, 1) == 65

    f = Calibrate.fit_closure(MLCD.Closures.Larson2001(), rows, :cloud_fraction, TP, TRUTH)
    want = MLCD.Closures.parameter_values(true_dg)
    Test.@test all(abs.(f.theta_calibrated .- want) ./ abs.(want) .< 0.02)
    Test.@test f.names === (:alpha, :gamma)
    Test.@test f.loss_calibrated < f.loss_published
    Test.@test Calibrate.structural_fraction(f) < 1.0e-4
    Test.@test f.n_used == f.n_total

    # one constant, where Brent finds the exact value
    true_flux = MLCD.Closures.CuijpersBechtoldFlux(decay = 2.3)
    fr = copy(MakeFixture.synthetic_rows(MLCD.Closures.Larson2001(), TP))
    fr[!, :m2_ql_w] = [MLCD.Closures.evaluate(true_flux,
                                   MLCD.ClosureInputs.closure_inputs(row, true_flux, TP)).flux_wql
                       for row in eachrow(fr)]
    ff = Calibrate.fit_closure(MLCD.Closures.CuijpersBechtoldFlux(), fr, :flux_wql, TP, TRUTH)
    Test.@test abs(ff.theta_calibrated[1] - 2.3) / 2.3 < 0.02
    Test.@test Calibrate.parametric_gain(ff) > 0.99
end

Test.@testset "Structural error is distinguished from a mistuned constant" begin
    rows = MakeFixture.synthetic_rows(MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4), TP)

    # a closure with no constant to turn carries all of its error in its structure
    fs = Calibrate.fit_closure(MLCD.Closures.SommeriaDeardorff(), rows, :cloud_fraction, TP, TRUTH)
    Test.@test Calibrate.structural_fraction(fs) == 1.0
    Test.@test Calibrate.parametric_gain(fs) == 0.0
    Test.@test fs.calibrated == fs.published
    # and being the wrong family for a skewed truth, it is much worse than the right one retuned
    fd = Calibrate.fit_closure(MLCD.Closures.Larson2001(), rows, :cloud_fraction, TP, TRUTH)
    Test.@test fs.loss_published > 1.0e4 * fd.loss_calibrated

    # a constant that does not enter the prediction cannot rescue it: ADG1's tke is (3/2) w'^2,
    # which neither of its constants touches, so a non-zero error with no leverage is structural
    fa = Calibrate.fit_closure(MLCD.Closures.ADG1(), rows, :tke, TP, TRUTH)
    Test.@test isfinite(fa.loss_published)
    Test.@test fa.loss_published > 0
    Test.@test Calibrate.structural_fraction(fa) == 1.0
    Test.@test fa.theta_calibrated == fa.theta_published
end

Test.@testset "The objective is scale free" begin
    rows = MakeFixture.synthetic_rows(MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4), TP)
    # a raw mean squared error against a flux of order 1e-6 is of order 1e-12, which optimiser
    # tolerances read as converged before starting; normalising by the observed variance fixes it
    s_cf = Calibrate.observed_scale(rows, :cloud_fraction, TRUTH)
    Test.@test s_cf > 0
    l, n = Calibrate.loss_on(MLCD.Closures.Larson2001(), rows, :cloud_fraction, TP, TRUTH; scale = s_cf)
    Test.@test n == size(rows, 1)
    Test.@test 0 < l < 1.0e3
    # at the generating constants the closure explains the rows exactly
    l0, _ = Calibrate.loss_on(MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4), rows, :cloud_fraction, TP,
                              TRUTH; scale = s_cf)
    Test.@test l0 == 0.0
    # a target the rows do not carry yields no usable sample rather than a plausible number
    Test.@test Calibrate.loss_on(MLCD.Closures.SommeriaDeardorff(), rows, :nonsense, TP, TRUTH)[2] == 0
end

Test.@testset "Predictions are tabulated with their status and parameter set" begin
    rows = MakeFixture.synthetic_rows(MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4), TP)
    e = Catalog.entry(:dg_larson)
    t = Evaluate.evaluate_rows(rows, e, MLCD.Closures.Larson2001(), :published, TP; source = "fixture")

    Test.@test size(t, 1) == size(rows, 1) * length(e.targets)
    Test.@test all(t.closure .== :dg_larson)
    Test.@test all(t.mode .== :published)
    Test.@test all(occursin("Larson2001", s) for s in t.param_set_id)
    Test.@test all(s in Evaluate.STATUSES for s in t.status)
    Test.@test all(t.status .== :ok)
    Test.@test Set(t.target) == Set(e.targets)
    # the coordinate block travels with the prediction so a figure needs no join back
    Test.@test all(!ismissing, t.Q1)
    Test.@test all(!ismissing, t.extent_x)

    # a closure the rows cannot feed is still reported, with the reason
    tf = Evaluate.evaluate_rows(rows, Catalog.entry(:field_furtado), MLCD.Closures.FieldFurtado(),
                                :published, TP; source = "fixture")
    Test.@test all(tf.status .== :missing_input)
    Test.@test all(ismissing, tf.predicted)

    # the parameter set id changes with the constants, so no prediction is unattributable
    Test.@test Evaluate.param_set_id(MLCD.Closures.Larson2001(), :published) !=
               Evaluate.param_set_id(MLCD.Closures.Larson2001(alpha = 3.0), :published)
    Test.@test Evaluate.param_set_id(MLCD.Closures.SommeriaDeardorff(), :published) !=
               Evaluate.param_set_id(MLCD.Closures.SommeriaDeardorff(), :calibrated)

    # an empty table would give a frame with no columns and no types, which would only fail later
    Test.@test_throws ArgumentError Evaluate.evaluate_rows(
        DataFrames.DataFrame(), e, MLCD.Closures.Larson2001(), :published, TP)
    Test.@test_throws ArgumentError Evaluate.evaluate_rows(
        rows, e, MLCD.Closures.Larson2001(), :not_a_mode, TP)
end

Test.@testset "Float32 rows and Float32 constants are carried, not widened" begin
    gen = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = MakeFixture.retype(MakeFixture.synthetic_rows(gen, TP), Float32)
    Test.@test eltype(rows.m2_s_s) === Float32

    # the truth read off a row, and the scale built from those truths, keep the row's own precision
    Test.@test TRUTH(first(DataFrames.eachrow(rows)), :cloud_fraction) isa Float32
    Test.@test Calibrate.observed_scale(rows, :cloud_fraction, TRUTH) isa Float32

    # a Float32 closure stays one through a fit, and still recovers the generating constants
    c32 = MLCD.Closures.Larson2001(alpha = 2.0f0, gamma = 0.6f0)
    Test.@test eltype(MLCD.Closures.parameter_values(c32)) === Float32
    g = Calibrate.fit_closure(c32, rows, :cloud_fraction, TP, TRUTH)
    Test.@test typeof(g.calibrated) === typeof(c32)
    Test.@test eltype(g.theta_calibrated) === Float32
    Test.@test g.scale isa Float32
    # every row must be usable: a fit that skips rows wins by shrinking its own sample
    Test.@test g.n_used == g.n_total
    Test.@test all(abs.(g.theta_calibrated .- (3.0f0, 0.4f0)) ./ (3.0f0, 0.4f0) .< 0.02)

    # the table takes its column types from the data rather than declaring them
    t = Evaluate.evaluate_rows(rows, Catalog.entry(:dg_larson), c32, :published, TP; source = "fx")
    Test.@test all(t.status .== :ok)
    Test.@test Base.nonmissingtype(eltype(t.observed)) === Float32
    Test.@test Base.nonmissingtype(eltype(t.n)) === Float32

    # the perturbation probe and the profile both stay in the constant's own type
    st = Sensitivity.sensitivity_rows(c32, rows, :cloud_fraction, TP, TRUTH)
    Test.@test eltype(st.value_perturbed) === Float32
    Test.@test Base.nonmissingtype(eltype(st.profile_lo)) === Float32
end

Test.@testset "Moving a constant is measured, and a constant with no leverage shows none" begin
    gen = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = MakeFixture.synthetic_rows(gen, TP)
    scale = Calibrate.observed_scale(rows, :cloud_fraction, TRUTH)

    # the rows were generated from this closure, so it explains them exactly
    sk, n = Sensitivity.skill_of(gen, rows, :cloud_fraction, TP, TRUTH; scale = scale)
    Test.@test sk ≈ 1 atol = 1.0e-9
    Test.@test n == size(rows, 1)

    t = Sensitivity.sensitivity_rows(gen, rows, :cloud_fraction, TP, TRUTH; closure_id = :dg_larson)
    Test.@test size(t, 1) == 2 * length(Sensitivity.DELTAS)
    Test.@test all(t.status .== :ok)
    Test.@test all(t.admissible)
    Test.@test all(t.in_bounds)
    # the base is the optimum here, so no perturbation of it can raise the skill
    Test.@test all(x -> x <= 1.0e-9, skipmissing(t.dskill))
    Test.@test all(s in Sensitivity.STATUSES for s in t.status)
    # the threshold the profile width is read at travels with the row
    Test.@test all(t.profile_rise .== 1 / 100)

    # ADG1's tke is (3/2) w'^2, which neither of its constants enters and which omits the horizontal
    # variances the truth carries: real error, none of it reachable by retuning
    ta = Sensitivity.sensitivity_rows(MLCD.Closures.ADG1(), rows, :tke, TP, TRUTH)
    Test.@test size(ta, 1) == 2 * length(Sensitivity.DELTAS)
    Test.@test all(iszero, skipmissing(ta.dskill))
    Test.@test isfinite(first(ta.skill_base))
    Test.@test first(ta.skill_base) < 1
    Test.@test Sensitivity.max_abs_dskill(ta) == 0

    # a closure with no constant has no parametric sensitivity, which is zero and not unknown
    sd = MLCD.Closures.SommeriaDeardorff()
    ts = Sensitivity.sensitivity_rows(sd, rows, :cloud_fraction, TP, TRUTH)
    Test.@test isempty(ts)
    Test.@test Sensitivity.max_abs_dskill(ts) === missing
    Test.@test Sensitivity.max_abs_dskill(sd, ts) == 0
    Test.@test Sensitivity.max_width_fraction(sd, ts) == 0
    Test.@test isempty(Sensitivity.underdetermined(ts))
end

Test.@testset "Skill is scored per target kind, with coverage on the same row" begin
    Test.@test Skill.target_kind(:cloud_fraction) === :bounded
    Test.@test Skill.target_kind(:ql) === :positive
    Test.@test Skill.target_kind(:nonsense) === :unclassified
    Test.@test_throws ArgumentError Skill.Thresholds(skill_hi = 0.1, skill_lo = 0.9)
    Test.@test_throws ArgumentError Skill.skill_rows(DataFrames.DataFrame())

    gen = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = MakeFixture.synthetic_rows(gen, TP)
    e = Catalog.entry(:dg_larson)

    # a closure scored against its own truth is exact on every metric
    s = Skill.skill_rows(Evaluate.evaluate_rows(rows, e, gen, :published, TP; source = "fixture"))
    cf = only(filter(r -> r.target === :cloud_fraction, eachrow(s)))
    Test.@test cf.skill ≈ 1 atol = 1.0e-9
    Test.@test cf.slope ≈ 1 atol = 1.0e-6
    Test.@test cf.spearman ≈ 1 atol = 1.0e-9
    Test.@test cf.coverage == 1
    Test.@test cf.w1 < 1.0e-9 && cf.ks < 1.0e-9
    Test.@test cf.skill_reference === :observed_mean

    # the bounded and positive targets take different metric blocks
    ql = only(filter(r -> r.target === :ql, eachrow(s)))
    Test.@test ql.target_kind === :positive
    Test.@test ql.w1 === missing
    Test.@test ql.zero_agreement == 1
    Test.@test ql.n_both_positive == size(rows, 1)

    # a closure at the wrong constants scores lower while still covering every row
    sw = Skill.skill_rows(Evaluate.evaluate_rows(rows, e, MLCD.Closures.Larson2001(), :published, TP))
    cfw = only(filter(r -> r.target === :cloud_fraction, eachrow(sw)))
    Test.@test cfw.skill < cf.skill
    Test.@test cfw.coverage == 1

    # a closure that cannot be fed scores nothing and says so through coverage, not a number
    sb = Skill.skill_rows(Evaluate.evaluate_rows(rows, Catalog.entry(:field_furtado),
                                                 MLCD.Closures.FieldFurtado(), :published, TP))
    Test.@test all(sb.n_pairs .== 0)
    Test.@test all(sb.coverage .== 0)
    Test.@test all(ismissing, sb.skill)

    # every threshold the verdict is read at is on the row, so a reader can recompute it
    for c in (:skill_hi, :skill_lo, :dskill_sound, :dskill_artefact, :gain_artefact,
              :gain_failure, :width_underdetermined)
        Test.@test c in DataFrames.propertynames(s)
    end
end

Test.@testset "The verdict separates structural error from a mistuned constant" begin
    gen = MLCD.Closures.Larson2001(alpha = 3.0, gamma = 0.4)
    rows = MakeFixture.synthetic_rows(gen, TP)

    # generated from this closure at these constants: right structure, nothing to gain by retuning
    fg = Calibrate.fit_closure(gen, rows, :cloud_fraction, TP, TRUTH)
    sg = Sensitivity.sensitivity_rows(gen, rows, :cloud_fraction, TP, TRUTH)
    Test.@test Skill.verdict(skill_published = 1 - fg.loss_published,
                             skill_calibrated = 1 - fg.loss_calibrated,
                             parametric_gain = Calibrate.parametric_gain(fg),
                             max_dskill = Sensitivity.max_abs_dskill(gen, sg),
                             width_fraction_max =
                                 Sensitivity.max_width_fraction(gen, sg)) === :structurally_sound

    # a closure whose skill only appears after retuning, and moves when a constant moves
    Test.@test Skill.verdict(skill_published = 0.1, skill_calibrated = 0.9,
                             parametric_gain = 0.8, max_dskill = 0.4) === :parametric_artefact
    # unskilful even retuned, so its constants were never the problem
    Test.@test Skill.verdict(skill_published = 0.05, skill_calibrated = 0.1,
                             parametric_gain = 0.02, max_dskill = 0.01) === :structural_failure
    # a constant the data does not pin down earns no verdict either way
    Test.@test Skill.verdict(skill_published = 0.5, skill_calibrated = 0.55,
                             parametric_gain = 0.1, max_dskill = 0.06,
                             width_fraction_max = 0.9) === :underdetermined
    Test.@test Skill.verdict(skill_published = 0.5, skill_calibrated = 0.55,
                             parametric_gain = 0.1, max_dskill = 0.06) === :inconclusive
    # an unmeasured input never produces a confident verdict
    Test.@test Skill.verdict(skill_published = missing, skill_calibrated = missing,
                             parametric_gain = missing, max_dskill = missing) === :inconclusive
    Test.@test all(v in Skill.VERDICTS for v in (:structurally_sound, :inconclusive))
end

# the figures load CairoMakie, so they sit in their own file and come last
include(joinpath(HERE, "test_figures.jl"))
