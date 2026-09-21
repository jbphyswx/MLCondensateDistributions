"""
Train a pointwise condensate closure on Swirl-LM blocks.

Defines functions and runs nothing on include. From a REPL with this project active:

```julia
include("experiment.jl")
using .PointwiseMLP

rows = reduce_cases([(10, 1, :amip), (11, 1, :amip)]; max_timesteps = 2)
out  = train(rows)
```

`reduce_cases` is the expensive half and returns a plain `DataFrame`, so it is worth keeping in a
REPL variable and re-running `train` against it with different settings.
"""
module PointwiseMLP

using DataFrames: DataFrames
using Lux: Lux
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL
using Random: Random
using Statistics: Statistics
using SwirlLMCloudBench: Simulation
using Zygote: Zygote

export reduce_cases, train, request

include(joinpath(@__DIR__, "thermodynamics.jl"))
using .Thermodynamics: provider, deficit_only, provenance

const Q = MLCD.Quantities
const C = MLCD.Conditions

"Feature groups a host prognosing first and second moments can supply."
const GROUPS = (:Q1, :rh, :log_sigmas_over_qsl, :qc_over_sigmas, :delta_eq, :r_ws,
                :w_over_sigmaw, :log_aspect, :log_z_over_dx, :log_p, :log_dx, :s_iw)

"Targets whose physics Swirl-LM really has: total condensate, not the temperature-ramp phase split."
const TARGETS = (:cloud_fraction_fixed, :sigma_qc, :r_w_qc, :r_qc_qt)

"""
    request(tp; extents, vertical_extent, threshold)

The reduction this experiment needs: the inputs of the feature groups and the subgrid condensate
targets, in one pass, plus the saturation deficit as a derived field so its moments are available.
"""
function request(tp; extents = [200.0, 400.0, 800.0, 1600.0, 3200.0, 6000.0],
                 vertical_extent = 400.0, threshold = Simulation.CLOUDBENCH_CLOUD_THRESHOLD)
    deficit = MLCD.Reduce.Derivation(
        produces = [:s], reads = [:qt, :thetali, :p],
        fn = f -> (s = deficit_only.(Ref(tp), f.qt, f.thetali, f.p),))
    return MLCD.Reduce.ReductionRequest(
        quantities = MLCD.Quantities.AbstractQuantity[
            Q.Mean(:qt), Q.Mean(:thetali), Q.Mean(:ta), Q.Mean(:p), Q.Mean(:rho), Q.Mean(:w),
            Q.Mean(:qc), Q.Mean(:ql), Q.Mean(:qi), Q.Mean(:s),
            Q.Variance(:qt), Q.Variance(:thetali), Q.Variance(:w), Q.Variance(:s),
            Q.Covariance(:qt, :thetali), Q.Covariance(:qt, :w), Q.Covariance(:thetali, :w),
            Q.Variance(:qc), Q.Covariance(:qc, :w), Q.Covariance(:qc, :qt),
            # the third-moment tier. Reduced always: which groups a model reads is the feature spec's
            # business, and a tier that was never produced cannot be compared against one that was
            Q.Moment(:s, :s, :s), Q.Moment(:w, :w, :w),
        ],
        sample_sets = [C.SampleSet(:cloudfixed, C.Threshold(:qc, >=(threshold)))],
        horizontal_extents = extents, vertical_extent = vertical_extent,
        derivations = [deficit],
    )
end

"""
    reduce_cases(cases; mirror = nothing, max_timesteps = 0, kwargs...) -> DataFrame

Block statistics for every cloudy timestep of each case, stacked.

`cases` is a list of `(site_id, month, experiment)`. `mirror` reads a local copy instead of the
network. `max_timesteps = 0` takes every timestep. Remaining keywords go to [`request`](@ref).
"""
function reduce_cases(cases; mirror = nothing, max_timesteps::Int = 0, kwargs...)
    tp = provider()
    req = request(tp; kwargs...)
    threshold = get(kwargs, :threshold, Simulation.CLOUDBENCH_CLOUD_THRESHOLD)
    src = SL.SwirlLMSource(; root = mirror)
    frames = DataFrames.DataFrame[]

    for (site, month, experiment) in cases
        case = SL.CloudBenchInstance(site, month, experiment)
        grid = MLCD.Sources.grid(src, case)
        roles = MLCD.Grids.roles(grid)
        td = findfirst(==(:time), roles)
        zd = findfirst(==(:z), roles)
        ntimes = MLCD.Grids.axis(grid, :time).length
        steps = max_timesteps > 0 ? (1:min(max_timesteps, ntimes)) : (1:ntimes)

        kept = 0
        for t in steps
            span = SL.cloudy_z_range(src, case; threshold = threshold, timestep = t)
            span === nothing && continue
            ranges = ntuple(length(roles)) do d
                d == td ? (t:t) :
                d == zd ? span : Base.OneTo(MLCD.Grids.axis(grid, roles[d]).length)
            end
            df = MLCD.Reduce.reduce_case(req, src, case; slab = MLCD.Sources.Slab(ranges))
            df[!, :timestep] .= t
            push!(frames, df)
            kept += 1
        end
        @info "reduced" case = MLCD.Sources.case_string(src, case) cloudy_timesteps = kept
    end

    isempty(frames) && error("every requested timestep was cloud free; nothing to train on")
    return reduce(vcat, frames)
end

"""
    train(rows; groups = GROUPS, targets = TARGETS, hidden = [64, 64], epochs = 200,
          batchsize = 4096, lr = 1e-3, seed = 1, split = nothing) -> NamedTuple

Build the feature groups and targets from `rows`, split by case, fit, and score the holdout.

`split` defaults to 80/20 over whole cases. Rows from one case are not independent — the widest window
contains the narrowest — so a case goes to one side entire.
"""
function train(rows::DataFrames.DataFrame; groups = GROUPS, targets = TARGETS,
               hidden = [64, 64], activation = Lux.relu, epochs::Int = 200,
               batchsize::Int = 4096, lr::Real = 1.0f-3, seed::Int = 1, split = nothing,
               name = nothing)
    tp = provider()
    fspec = MLCD.Features.FeatureSpec(groups)
    tspec = MLCD.Targets.TargetSpec(targets)
    kinds = MLCD.Targets.target_kinds(tspec)
    rs = collect(DataFrames.eachrow(rows))

    X, observed, _ = MLCD.Features.build_features(rs, fspec, tp)
    Y, valid, counts = MLCD.Targets.build_targets(rs, tspec, tp)
    @info "built" features = size(X) targets = size(Y) fraction_observed =
        round(Statistics.mean(observed); digits = 3) fraction_valid =
        round(Statistics.mean(valid); digits = 3)

    spec = split === nothing ? MLCD.Split.SplitSpec(:train => 0.8, :test => 0.2) : split
    labels = MLCD.Split.assign_split(rs, spec)
    tr = labels .== :train
    te = labels .== :test
    (count(tr) > 0 && count(te) > 0) || error(
        "one side of the split is empty; $(length(unique(MLCD.Split.case_key.(rs)))) case(s) cannot " *
        "be divided 80/20, so give `reduce_cases` more than one case")
    @info "split by case" ntrain = count(tr) ntest = count(te) cases =
        length(unique(MLCD.Split.case_key.(rs)))

    model = MLCD.build_model(fspec, tspec; hidden = collect(Int, hidden), activation = activation)
    out = MLCD.train_model(model, X[:, tr], Y[:, tr], valid[:, tr], kinds, counts[tr];
                           ad = Lux.AutoZygote(), epochs = epochs, batchsize = batchsize,
                           lr = lr, rng = Random.MersenneTwister(seed))
    @info "trained" epochs = length(out.history) first_loss = out.history[1] last_loss =
        out.history[end]

    Yhat, _ = model(X[:, te], out.parameters, out.states)
    plan = MLCD.Training.LossPlan(kinds)
    score = MLCD.Training.breakdown(plan, Yhat, Y[:, te], valid[:, te], counts[te])
    report(tspec, score, Y[:, te], Yhat, valid[:, te])

    dir = nothing
    if name !== nothing
        dir = MLCD.Artifacts.save(
            normpath(joinpath(@__DIR__, "..", "..", "architectures", String(name))),
            fspec, tspec, model, (; out.parameters, out.states);
            hyperparameters = (; hidden, activation, epochs, batchsize, lr, seed),
            metrics = merge((; holdout_loss = score.loss, train_loss = out.history[end]),
                            NamedTuple(Symbol(n) => p for (n, p) in
                                       zip(MLCD.Targets.target_names(tspec), score.per_target))),
            notes = "SwirlLM blocks, $(length(unique(MLCD.Split.case_key.(rs)))) case(s), " *
                    "$(count(tr)) training rows")
        @info "saved" dir
    end
    return (; model, out, score, fspec, tspec, split = labels, dir)
end

"Per-target skill on the holdout, beside the loss each target contributed."
function report(tspec, score, Y, Yhat, valid)
    println("\n", "="^72)
    println(rpad("target", 24), rpad("loss", 13), rpad("r2", 11), rpad("rmse", 11), "n")
    println("-"^72)
    for (i, name) in enumerate(MLCD.Targets.target_names(tspec))
        keep = view(valid, i, :)
        m = MLCD.Training.target_metrics(Float64.(Y[i, keep]), Float64.(Yhat[i, keep]))
        println(rpad(string(name), 24), rpad(round(score.per_target[i]; digits = 4), 13),
                rpad(round(m.r2; digits = 4), 11), rpad(round(m.rmse; sigdigits = 3), 11), m.n)
    end
    println("-"^72)
    println("holdout loss: ", round(score.loss; digits = 4))
    return nothing
end

end # module
