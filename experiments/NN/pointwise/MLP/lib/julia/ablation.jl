"""
Does training on rows that observe fewer features help, and which way of doing it?

The question the pointwise README leaves open: given one dataset with `(a, b, c) -> z` and another with
`(b, c) -> z`, learn `f(a, b, c)` with neither an imputation tax nor a zero-bias tax. This runs the
alternatives against each other and reports the numbers.

It is run on **generated** rows, whose generating function is known, rather than on reduced rows. The
comparison needs whole cases held out complete against a disjoint ablated half, and three SwirlLM cases
— one of which is the entire holdout — would make every number below a statement about one case. Here
the answer is known independently, so the table says whether the machinery works at all, which is the
prior question. Re-run it on reduced rows when there are cases enough for the result to mean something.

From a REPL with this project active:

```julia
include("ablation.jl")
using .Ablation
table = compare()
```
"""
module Ablation

using Lux: Lux
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Printf: Printf
using Random: Random
using Statistics: Statistics
using Zygote: Zygote

export generate, compare

"Targets of the generated problem: one of each likelihood family."
const KINDS = [:fraction, :spread, :correlation]

"""
    generate(; n, nfeat, seed) -> (X, Y, valid, counts)

Rows whose targets are a known smooth function of the features.

The first feature is the one an incomplete source will be missing, and it is given a real influence on
every target: if it did not matter, every variant below would tie and the comparison would say nothing.
It is also correlated with the others, so its conditional distribution given them is informative — which
is what the marginalisation has to exploit.
"""
function generate(; n::Int = 6000, nfeat::Int = 4, seed::Int = 11)
    rng = Random.MersenneTwister(seed)
    latent = randn(rng, Float32, nfeat, n)
    X = similar(latent)
    X[1, :] .= latent[1, :]
    for i in 2:nfeat
        # each feature shares part of the first, so the absent one is partly predictable from the rest
        X[i, :] .= 0.6f0 .* latent[1, :] .+ 0.8f0 .* latent[i, :]
    end

    w = Float32[1.1, -0.7, 0.5, 0.3][1:nfeat]
    drive = vec(w' * X) ./ sqrt(Float32(nfeat))
    counts = Float32.(rand(rng, 200:4000, n))

    fraction = 1.0f0 ./ (1.0f0 .+ exp.(-drive))
    fraction = round.(fraction .* counts) ./ counts          # a whole number of samples out of n
    spread = 0.4f0 .+ 0.3f0 .* abs.(drive)
    correlation = tanh.(0.8f0 .* drive)

    Y = vcat(fraction', spread', correlation')
    return (X, Y, trues(size(Y)...), counts)
end

"Holdout loss of a fitted model, on rows that observe every feature."
function _score(model, ps, st, X, Y, valid, counts; observed = nothing)
    pred = observed === nothing ? first(model(X, ps, st)) :
           first(model((X, observed), ps, st))
    return MLCD.Training.breakdown(MLCD.Training.LossPlan(KINDS), pred, Y, valid, counts)
end

"""
    compare(; n, hidden, epochs, batchsize, lr, seed) -> Vector{NamedTuple}

Fit every way of handling an incomplete source and score them on identical complete-feature rows.

The ablated half is missing feature one. Half the training rows are complete and half are ablated; the
holdout observes everything, because at run time every feature is present.
"""
function compare(; n::Int = 6000, hidden = [32, 32], epochs::Int = 120, batchsize::Int = 256,
                 lr::Real = 3.0f-3, seed::Int = 11)
    X, Y, valid, counts = generate(; n = n, seed = seed)
    nfeat = size(X, 1)

    holdout = 1:(n ÷ 3)
    rest = (n ÷ 3 + 1):n
    complete = rest[1:2:end]                    # the half that observes everything
    ablated = rest[2:2:end]                     # the half missing feature one
    train = vcat(complete, ablated)

    observed = trues(nfeat, length(train))
    observed[1, (length(complete) + 1):end] .= false

    fit(model, cols, obs) = MLCD.train_model(
        model, X[:, cols], Y[:, cols], valid[:, cols], KINDS, counts[cols];
        ad = Lux.AutoZygote(), epochs = epochs, batchsize = batchsize, lr = lr,
        rng = Random.MersenneTwister(seed), observed = obs)

    spec_in = MLCD.Features.FeatureSpec((:Q1, :rh, :log_dx, :s_iw)[1:nfeat])
    spec_out = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))
    plain() = MLCD.build_model(spec_in, spec_out; hidden = hidden)

    results = NamedTuple[]

    # 1. drop the ablated half: the baseline the incomplete rows have to beat
    out = fit(plain(), complete, nothing)
    push!(results, (variant = "drop the ablated half",
                    loss = _score(out.model, out.parameters, out.states,
                                  X[:, holdout], Y[:, holdout], valid[:, holdout],
                                  counts[holdout]).loss))

    # 2. fill the absent feature with its mean over the rows that have it: the imputation tax
    imputed = copy(X[:, train])
    imputed[1, (length(complete) + 1):end] .= Statistics.mean(X[1, complete])
    out = MLCD.train_model(plain(), imputed, Y[:, train], valid[:, train], KINDS, counts[train];
                           ad = Lux.AutoZygote(), epochs = epochs, batchsize = batchsize, lr = lr,
                           rng = Random.MersenneTwister(seed))
    push!(results, (variant = "impute its mean",
                    loss = _score(out.model, out.parameters, out.states,
                                  X[:, holdout], Y[:, holdout], valid[:, holdout],
                                  counts[holdout]).loss))

    # 3. use only the features every row shares: the zero-bias tax
    shared_in = MLCD.Features.FeatureSpec((:rh, :log_dx, :s_iw)[1:(nfeat - 1)])
    out = MLCD.train_model(MLCD.build_model(shared_in, spec_out; hidden = hidden),
                           X[2:end, train], Y[:, train], valid[:, train], KINDS, counts[train];
                           ad = Lux.AutoZygote(), epochs = epochs, batchsize = batchsize, lr = lr,
                           rng = Random.MersenneTwister(seed))
    push!(results, (variant = "shared features only",
                    loss = _score(out.model, out.parameters, out.states,
                                  X[2:end, holdout], Y[:, holdout], valid[:, holdout],
                                  counts[holdout]).loss))

    # 4. the masked path: a learned placeholder and the mask, no value invented
    masked = MLCD.build_masked_model(spec_in, spec_out; hidden = hidden)
    out = fit(masked, train, observed)
    push!(results, (variant = "masked path",
                    loss = _score(out.model, out.parameters, out.states,
                                  X[:, holdout], Y[:, holdout], valid[:, holdout],
                                  counts[holdout];
                                  observed = trues(nfeat, length(holdout))).loss))

    report(results)
    return results
end

"The table, worst last."
function report(results)
    println("\n", "="^56)
    println(rpad("variant", 30), "holdout loss")
    println("-"^56)
    for r in sort(results; by = x -> x.loss)
        Printf.@printf("%-30s%.4f\n", r.variant, r.loss)
    end
    println("-"^56)
    return nothing
end

end # module
