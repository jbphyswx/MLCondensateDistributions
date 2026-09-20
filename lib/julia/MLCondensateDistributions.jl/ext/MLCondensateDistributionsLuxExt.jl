module MLCondensateDistributionsLuxExt

using ChainRulesCore: ChainRulesCore
using Lux: Lux
using Random: Random

using MLCondensateDistributions: MLCondensateDistributions as MLCD

"The activation that holds each target kind inside the range [`MLCD.Targets`](@ref) gives it."
const KIND_ACTIVATIONS = (fraction = Lux.sigmoid, spread = Lux.softplus, correlation = Lux.tanh)

"""
Apply each target's own output activation to its row of the network's raw output.

Built from the kinds alone and captures no array, so the layer carries nothing that has to agree with
the data's element type or live on the data's device.

Indexed with `selectdim` so the rank of what follows the target dimension is free: the same head bounds
`targets x rows` for a pointwise model and `targets x levels x columns` for a columnwise one.
"""
function _bounded_outputs(kinds)
    rows = Tuple(map(enumerate(kinds)) do (i, k)
        haskey(KIND_ACTIVATIONS, k) ||
            throw(ArgumentError("target kind $k has no output activation; " *
                                "the kinds with one are $(keys(KIND_ACTIVATIONS))"))
        (i, KIND_ACTIVATIONS[k])
    end)
    return raw -> reduce(vcat, map(((i, act),) -> act.(selectdim(raw, 1, i:i)), rows))
end

"""
    CondensateMLP(input_dim, kinds; hidden = [64, 64], activation = Lux.relu)

A feed-forward network whose every output is bounded by the range its target's kind allows: a fraction
through a sigmoid into `[0, 1]`, a spread through a softplus into `[0, ∞)`, a correlation through a
tanh into `[-1, 1]`.

Prefer [`MLCD.build_model`](@ref), which reads both widths and the kinds off the specs.
"""
function MLCD.CondensateMLP(input_dim::Int, kinds::AbstractVector{Symbol};
                            hidden = [64, 64], activation = Lux.relu)
    dims = vcat(input_dim, collect(Int, hidden))
    # the output layer is linear and is followed by the bounding layer, so the vector holds more than
    # one layer type and cannot be concrete
    layers = Any[Lux.Dense(dims[i] => dims[i + 1], activation) for i in 1:(length(dims) - 1)]
    push!(layers, Lux.Dense(dims[end] => length(kinds)))
    push!(layers, Lux.WrappedFunction(_bounded_outputs(kinds)))
    return Lux.Chain(layers...)
end

"""
    AbsentFeature(n_features)

Replace each unobserved feature with a learned placeholder, and tell the network which were replaced.

Sources observe different subsets of the inputs, and a source that cannot supply a feature must still
constrain the rest. Two things this is not: it substitutes no value taken from the data, so an
incomplete row is not placed on a measure-zero slice that biases the fit near it; and it does not drop
the feature, so a complete row still gets the benefit of it.

The placeholder is a parameter, learned alongside everything else. The mask is concatenated, so the
network can tell a placeholder from a real value that happens to equal one.
"""
struct AbsentFeature <: Lux.AbstractLuxLayer
    n_features::Int
end

Lux.initialparameters(::Random.AbstractRNG, l::AbsentFeature) =
    (; absent = zeros(Float32, l.n_features))
Lux.initialstates(::Random.AbstractRNG, ::AbsentFeature) = NamedTuple()

function (::AbsentFeature)((x, observed), ps, st)
    mask = convert.(eltype(x), observed)
    return (vcat(x .* mask .+ ps.absent .* (1 .- mask), mask), st)
end

"""
    MLCD.build_masked_model(spec_in, spec_out; hidden = [64, 64], activation = Lux.relu)

A network taking `(features, observed)` rather than features alone, so a row missing a feature trains
the rest of the network instead of being dropped or imputed.

The first layer is twice the feature width: the features with placeholders substituted, and the mask
saying which those were.
"""
function MLCD.build_masked_model(spec_in::MLCD.Features.FeatureSpec,
                                 spec_out::MLCD.Targets.TargetSpec;
                                 hidden = [64, 64], activation = Lux.relu)
    n = length(spec_in.groups)
    kinds = MLCD.Targets.target_kinds(spec_out)
    dims = vcat(2 * n, collect(Int, hidden))
    layers = Any[AbsentFeature(n)]
    append!(layers, [Lux.Dense(dims[i] => dims[i + 1], activation) for i in 1:(length(dims) - 1)])
    push!(layers, Lux.Dense(dims[end] => length(kinds)))
    push!(layers, Lux.WrappedFunction(_bounded_outputs(kinds)))
    return Lux.Chain(layers...)
end

"""
    MLCD.build_model(spec_in, spec_out; hidden = [64, 64], activation = Lux.relu)

A network whose input width is the number of feature groups and whose outputs are the targets, each
bounded by its kind — so a spec sizes the layers and states the bounds, and neither is written down
twice.
"""
function MLCD.build_model(spec_in::MLCD.Features.FeatureSpec, spec_out::MLCD.Targets.TargetSpec;
                          hidden = [64, 64], activation = Lux.relu)
    return MLCD.CondensateMLP(length(spec_in.groups), MLCD.Targets.target_kinds(spec_out);
                              hidden = hidden, activation = activation)
end

"""
    attention_mask(level, causal) -> Array{Bool,4}

Which levels may be attended to: those that hold a row, and — when `causal` — only at or below the
query.

Columns are ragged, so a padded level is not a level of zero cloud; it is a level that was never
reduced, and attending to one would let a short column's answer depend on slots invented to square the
block. Causality is folded in here rather than left to the attention's own `is_causal`, which cannot be
combined with a mask: one mask expresses both, and a ragged causal column needs both at once.

Shaped `keys x queries x heads x columns`, broadcast over heads.
"""
function attention_mask(level::AbstractMatrix{Bool}, causal::Bool)
    levels, columns = size(level)
    attendable = repeat(reshape(level, levels, 1, 1, columns), 1, levels, 1, 1)
    causal || return attendable
    below = [key <= query for key in 1:levels, query in 1:levels]
    return attendable .& reshape(below, levels, levels, 1, 1)
end

"""
One transformer block: attention and a feedforward, each residual and layer-normalised.

Carries the mask through unchanged so that a stack is an ordinary `Lux.Chain` rather than something
that has to thread a second argument itself.
"""
struct TransformerBlock{A, N1, F, N2} <:
       Lux.AbstractLuxContainerLayer{(:attention, :norm1, :feedforward, :norm2)}
    attention::A
    norm1::N1
    feedforward::F
    norm2::N2
end

function (b::TransformerBlock)(input, ps, st)
    x, mask = input
    attended, s_att = b.attention((x, x, x, mask), ps.attention, st.attention)
    normed, s_n1 = b.norm1(x .+ first(attended), ps.norm1, st.norm1)
    fed, s_ff = b.feedforward(normed, ps.feedforward, st.feedforward)
    out, s_n2 = b.norm2(normed .+ fed, ps.norm2, st.norm2)
    return ((out, mask),
            (; attention = s_att, norm1 = s_n1, feedforward = s_ff, norm2 = s_n2))
end

"""
A transformer over the levels of a column.

Takes `(features, level)` where `features` is `groups x levels x columns` and `level` says which slots
hold a row, and returns `targets x levels x columns`.

Position comes from the tokens themselves: the feature groups include height and pressure coordinates
when the spec lists them, and those are physical, so a model trained on one vertical grid is not
reading an index that means something else on another. No index-based encoding is added.
"""
struct ColumnTransformer{T, B, H} <:
       Lux.AbstractLuxContainerLayer{(:tokenise, :blocks, :head)}
    tokenise::T
    blocks::B
    head::H
    causal::Bool
end

function (m::ColumnTransformer)(input, ps, st)
    features, level = input
    tokens, s_tok = m.tokenise(features, ps.tokenise, st.tokenise)
    stacked, s_blk = m.blocks((tokens, attention_mask(level, m.causal)), ps.blocks, st.blocks)
    out, s_head = m.head(first(stacked), ps.head, st.head)
    return (out, (; tokenise = s_tok, blocks = s_blk, head = s_head))
end

"""
One decoder block: causal self-attention over the subgrid states, then cross-attention to the encoded
input profile, then a feedforward. Each residual and layer-normalised.

The two attentions are what let the input profile stay bidirectional while the subgrid states stay
causal. Masking a single attention cannot do both: the profile is known at every level before the model
runs, so there is no reason to hide the levels above, while a subgrid state above level `k` is the
model's own future answer and must be hidden.
"""
struct DecoderBlock{S, N1, C, N2, F, N3} <:
       Lux.AbstractLuxContainerLayer{(:self, :norm1, :cross, :norm2, :feedforward, :norm3)}
    self::S
    norm1::N1
    cross::C
    norm2::N2
    feedforward::F
    norm3::N3
end

function (b::DecoderBlock)(input, ps, st)
    x, memory, causal_mask, cross_mask = input
    attended, s_self = b.self((x, x, x, causal_mask), ps.self, st.self)
    h1, s_n1 = b.norm1(x .+ first(attended), ps.norm1, st.norm1)
    crossed, s_cross = b.cross((h1, memory, memory, cross_mask), ps.cross, st.cross)
    h2, s_n2 = b.norm2(h1 .+ first(crossed), ps.norm2, st.norm2)
    fed, s_ff = b.feedforward(h2, ps.feedforward, st.feedforward)
    out, s_n3 = b.norm3(h2 .+ fed, ps.norm3, st.norm3)
    return ((out, memory, causal_mask, cross_mask),
            (; self = s_self, norm1 = s_n1, cross = s_cross, norm2 = s_n2,
             feedforward = s_ff, norm3 = s_n3))
end

"""
A column model whose input is the profile and, optionally, the subgrid state of the level below.

`conditioning` decides which of three architectures this is:

  * `:none` — the profile alone, every level answered in one pass.
  * `:markov` — the encoded profile, plus level `k-1`'s subgrid state entering only at level `k`.
  * `:history` — the encoded profile, plus causal attention over every earlier subgrid state.

`n_profile` is how many leading rows of the input are the profile; the rest are the previous level's
subgrid state, as [`MLCD.Columns.with_previous_level`](@ref) lays them out. Splitting inside the model
keeps the input one array, so a conditioned model trains through the ordinary loop.
"""
struct ConditionedColumnTransformer{T, E, D, P, H} <:
       Lux.AbstractLuxContainerLayer{(:tokenise, :encoder, :decoder, :project_state, :head)}
    tokenise::T
    encoder::E
    decoder::D
    project_state::P
    head::H
    n_profile::Int
    conditioning::Symbol
end

function (m::ConditionedColumnTransformer)(input, ps, st)
    features, level = input
    profile = selectdim(features, 1, 1:m.n_profile)
    below = selectdim(features, 1, (m.n_profile + 1):size(features, 1))

    tokens, s_tok = m.tokenise(profile, ps.tokenise, st.tokenise)
    keys_ok = attention_mask(level, false)
    memory, s_enc = m.encoder((tokens, keys_ok), ps.encoder, st.encoder)
    encoded = first(memory)

    if m.conditioning === :markov
        # the previous state reaches its own level and no other, so the model is Markov in B while the
        # profile stays fully attended
        out, s_head = m.head(vcat(encoded, below), ps.head, st.head)
        return (out, (; tokenise = s_tok, encoder = s_enc, decoder = st.decoder,
                      project_state = st.project_state, head = s_head))
    end

    state, s_proj = m.project_state(below, ps.project_state, st.project_state)
    decoded, s_dec = m.decoder((state, encoded, attention_mask(level, true), keys_ok),
                               ps.decoder, st.decoder)
    out, s_head = m.head(first(decoded), ps.head, st.head)
    return (out, (; tokenise = s_tok, encoder = s_enc, decoder = s_dec,
                  project_state = s_proj, head = s_head))
end

"""
    MLCD.build_column_transformer(spec_in, spec_out; d_model, layers, heads, feedforward,
                                  activation, causal)

A columnwise model over the levels of a column, sized by the specs.

`causal = false` attends over the whole column at once; `true` lets a level see only itself and those
below. Top-down is the same model on reversed levels, so it needs no third setting.

`conditioning` selects what the subgrid state of lower levels contributes, and is the axis worth
trying:

  * `:none` — the profile alone. `A[1..L] -> B[1..L]` in one pass, and `causal` applies to it.
  * `:markov` — the profile fully attended, plus `B[k-1]` entering at level `k` only.
    `(A, B[k-1]) -> B[k]`.
  * `:history` — the profile fully attended, plus causal attention over every earlier subgrid state.
    `(A, B[1..k-1]) -> B[k]`.

The last two take `[A; B[k-1]]` as one array from
[`MLCD.Columns.with_previous_level`](@ref), so they train through the ordinary loop with the true
states shifted in, and run afterwards through [`MLCD.rollout`](@ref) with their own.

Every dimension is an argument. Which groups are read, which targets are produced, how wide and how
deep, and what the subgrid state feeds forward — none of it is fixed here, because none of it has been
decided.
"""
function MLCD.build_column_transformer(spec_in::MLCD.Features.FeatureSpec,
                                       spec_out::MLCD.Targets.TargetSpec;
                                       d_model::Int = 64, layers::Int = 2, heads::Int = 4,
                                       feedforward::Int = 4 * d_model,
                                       activation = Lux.relu, causal::Bool = false,
                                       conditioning::Symbol = :none)
    d_model % heads == 0 || throw(ArgumentError(
        "d_model $d_model must divide into $heads heads"))
    conditioning in (:none, :markov, :history) || throw(ArgumentError(
        "conditioning must be :none, :markov or :history, got :$conditioning"))
    kinds = MLCD.Targets.target_kinds(spec_out)
    # `dims = 1` is not a detail: the default normalises over every dimension at once, which pools
    # statistics across levels and across the columns of a batch, so one column's values would move
    # another's answer
    norm() = Lux.LayerNorm((d_model, 1); dims = 1)
    block() = TransformerBlock(
        Lux.MultiHeadAttention(d_model; nheads = heads),
        norm(),
        Lux.Chain(Lux.Dense(d_model => feedforward, activation),
                  Lux.Dense(feedforward => d_model)),
        norm())
    bounded(width) = Lux.Chain(Lux.Dense(width => length(kinds)),
                               Lux.WrappedFunction(_bounded_outputs(kinds)))
    tokenise = Lux.Dense(length(spec_in.groups) => d_model)
    encoder = Lux.Chain([block() for _ in 1:layers]...)

    conditioning === :none && return ColumnTransformer(tokenise, encoder, bounded(d_model), causal)

    decoder_block() = DecoderBlock(
        Lux.MultiHeadAttention(d_model; nheads = heads), norm(),
        Lux.MultiHeadAttention(d_model; nheads = heads), norm(),
        Lux.Chain(Lux.Dense(d_model => feedforward, activation),
                  Lux.Dense(feedforward => d_model)), norm())

    markov = conditioning === :markov
    return ConditionedColumnTransformer(
        tokenise, encoder,
        markov ? Lux.NoOpLayer() : Lux.Chain([decoder_block() for _ in 1:layers]...),
        markov ? Lux.NoOpLayer() : Lux.Dense(length(kinds) => d_model),
        bounded(markov ? d_model + length(kinds) : d_model),
        length(spec_in.groups), conditioning)
end

"""
    AnchoredCloudFraction(correction, deficit_row)

Cloud fraction from a published closure whose deficit coordinate the network is allowed to shift.

`correction` is a network emitting one unbounded number per row; the shift it produces is windowed and
bounded by [`MLCD.Constraints.anchored_deficit`](@ref), so a correction of zero returns the closure's
own answer and cloud fraction never falls as a cell approaches saturation.

`deficit_row` is which row of the input holds `Q1`, and `correction_rows` is which rows the correction
reads. Whether the second contains the first decides what is guaranteed: the proof that cloud fraction
never falls as a cell approaches saturation assumes the correction is *constant* in `Q1`, so a
correction that reads `Q1` keeps the window and the bound but gives that up.
"""
struct AnchoredCloudFraction{L, R} <: Lux.AbstractLuxContainerLayer{(:correction,)}
    correction::L
    deficit_row::Int
    correction_rows::R
end

function (l::AnchoredCloudFraction)(x, ps, st)
    raw, stn = l.correction(view(x, l.correction_rows, :), ps.correction, st.correction)
    shifted = MLCD.Constraints.anchored_deficit.(view(x, l.deficit_row, :), vec(raw))
    fraction = map(q -> first(MLCD.Closures.gaussian_cloud(q)), shifted)
    return (reshape(fraction, 1, :), (; correction = stn))
end

"""
    MLCD.build_anchored_model(spec_in; correction_groups = spec_in.groups, hidden, activation)

A cloud-fraction model anchored on the single-Gaussian closure, predicting a bounded correction to its
deficit rather than the answer from scratch.

`spec_in` must contain `:Q1`, which is the coordinate being corrected. `correction_groups` says which
groups the correction itself reads; omitting `:Q1` from them makes the corrected deficit non-decreasing
in the deficit for every parameter setting, at whatever it costs in skill.
"""
function MLCD.build_anchored_model(spec_in::MLCD.Features.FeatureSpec;
                                   correction_groups = spec_in.groups,
                                   hidden = [64, 64], activation = Lux.relu)
    row = findfirst(==(:Q1), spec_in.groups)
    row === nothing && throw(ArgumentError(
        "an anchored model corrects the deficit coordinate, so its feature spec must contain :Q1; " *
        "this one has $(join(spec_in.groups, ", "))"))
    rows = map(collect(correction_groups)) do g
        i = findfirst(==(g), spec_in.groups)
        i === nothing && throw(ArgumentError(
            "the correction reads :$g, which the feature spec does not supply"))
        i
    end
    dims = vcat(length(rows), collect(Int, hidden))
    layers = Any[Lux.Dense(dims[i] => dims[i + 1], activation) for i in 1:(length(dims) - 1)]
    push!(layers, Lux.Dense(dims[end] => 1))
    return AnchoredCloudFraction(Lux.Chain(layers...), row, rows)
end

"""
    MLCD.rollout(model, profile, level, ps, st; boundary = 0, n_targets) -> Array

Run a conditioned column model on its own predictions, level by level.

While training, the previous subgrid states shifted into the input are the **true** ones, so every level
is fitted in a single pass. At run time there is no truth to shift in, and the model must consume what
it produced for the level below. A model only ever shown true history can be excellent in training and
drift badly here, because its own small error at one level becomes the next level's input — so this is
what a conditioned model has to be judged on, not the single teacher-forced pass.

`boundary` is the subgrid state below the lowest level, which has none to read.

One forward pass per level, each over the whole column. Correct and unclever: the states already
predicted are written into the input and the rest are still the boundary value, which the causal
structure makes unreadable anyway.
"""
function MLCD.rollout(model, profile::AbstractArray{T,3}, level::AbstractMatrix{Bool}, ps, st;
                      boundary = zero(T), n_targets::Int) where {T}
    levels, columns = size(profile, 2), size(profile, 3)
    below = fill(T(boundary), n_targets, levels, columns)
    out = zeros(T, n_targets, levels, columns)
    for k in 1:levels
        prediction, _ = model((vcat(profile, below), level), ps, st)
        out[:, k, :] .= view(prediction, :, k, :)
        k < levels && (below[:, k + 1, :] .= view(out, :, k, :))
    end
    return out
end

"""
    MLCD.marginal_prediction(model, ps, st, X, pattern, sampler, k; rng) -> Matrix

What a batch missing the features `pattern` marks absent actually constrains: the model averaged over
`k` draws of those features from `sampler`.

The average is taken over **predictions**, not over losses. Averaging losses fits something else — the
row is one observation of the target marginalised over the absent features, so the marginal is what the
loss must be applied to.

Every draw is fed as a complete row, so this is the model's own full-data answer marginalised, and it
is the target [`MLCD.consistency_loss`](@ref) trains the masked path towards.
"""
function MLCD.marginal_prediction(model, ps, st, X::AbstractMatrix,
                                  pattern::AbstractVector{Bool}, sampler, k::Int;
                                  rng = Random.default_rng())
    draws = MLCD.Partial.conditional_draws(rng, sampler, X, pattern, k)
    complete = trues(size(X)...)
    total = first(model((convert.(eltype(X), first(draws)), complete), ps, st))
    for d in view(draws, 2:length(draws))
        total = total .+ first(model((convert.(eltype(X), d), complete), ps, st))
    end
    return total ./ k
end

"""
    MLCD.consistency_loss(model, ps, st, X, pattern, sampler, k; rng) -> Real

How far the masked path is from the marginal it ought to reproduce, on rows that observe everything.

This is what turns one forward pass into an amortised marginaliser. Applying the real missingness
patterns to **complete** rows and training the masked path against the computed marginal gives the
incomplete sources a path that costs one pass instead of `k`, without ever inventing a value for an
absent feature and without asking the network to stop depending on it.

The target carries no gradient: the marginal is what the masked path is being fitted to, not something
that should move to meet it.
"""
function MLCD.consistency_loss(model, ps, st, X::AbstractMatrix, pattern::AbstractVector{Bool},
                               sampler, k::Int; rng = Random.default_rng())
    target = ChainRulesCore.ignore_derivatives() do
        MLCD.marginal_prediction(model, ps, st, X, pattern, sampler, k; rng = rng)
    end
    masked = first(model((X, repeat(pattern, 1, size(X, 2))), ps, st))
    return sum(abs2, masked .- target) / length(target)
end

"""
    MLCD.train_model(model, X, Y, valid, kinds, counts; ad, kwargs...)

Fit `model` by minimising [`MLCD.Training.total_loss`](@ref) on `X` and `Y`.

`ad` is the automatic-differentiation backend and is the caller's choice: `Lux.AutoZygote()` needs
Zygote loaded, `Lux.AutoEnzyme()` needs Enzyme, and so on. It is an argument rather than a dependency
of this package so that loading `Lux` is enough to build and run a model, and only training itself
pulls in an AD package.

`observed` is the feature mask from `build_features`. Supplying it feeds the model `(features, mask)`,
which is what [`MLCD.build_masked_model`](@ref) takes; leaving it out feeds features alone. Which of the
two happens is decided once here rather than tested inside the loop.

Returns the fitted parameters and states alongside the loss at every epoch.
"""
function MLCD.train_model(model, X::AbstractArray, Y::AbstractArray, valid::AbstractArray,
                          kinds::AbstractVector{Symbol}, counts::AbstractArray;
                          ad, epochs::Int = 50, batchsize::Int = 256, lr::Real = 1.0e-3,
                          weights = nothing, rng = Random.default_rng(), verbose::Bool = false,
                          parameters = nothing, states = nothing, observed = nothing)
    epochs >= 1 || throw(ArgumentError("epochs must be at least 1, got $epochs"))
    batchsize >= 1 || throw(ArgumentError("batchsize must be at least 1, got $batchsize"))
    n = _samples(X)
    _samples(Y) == n || throw(DimensionMismatch("$(_samples(Y)) targets against $n features"))
    _samples(counts) == n || throw(DimensionMismatch(
        "$(_samples(counts)) sample counts against $n features"))
    observed === nothing || _samples(observed) == n || throw(DimensionMismatch(
        "the mask holds $(_samples(observed)) samples but the features hold $n"))

    # `Lux.setup` builds parameters on the host. Training on device arrays needs them on the same
    # device, and only the caller knows which one, so they can be supplied ready-placed.
    init = Lux.setup(rng, model)
    ps = parameters === nothing ? init[1] : parameters
    st = states === nothing ? init[2] : states
    state = Lux.Training.TrainState(model, ps, st, Lux.Optimisers.Adam(lr))

    # worked out once: which target rows take which likelihood, and the per-target weights. Nothing
    # here depends on a prediction, so no gradient flows through it and it stays out of the hot loop.
    plan = MLCD.Training.LossPlan(kinds; weights = weights)

    # the objective returns the scalar and nothing else. Building a per-target breakdown here would
    # make the gradient carry arrays that are then discarded. The batch is read by field rather than
    # destructured: a name assigned in a closure body is the enclosing function's own local, so
    # destructuring here would rebind the batch buffers below on every optimiser step.
    # what the model is fed, settled once: a masked model takes the mask beside the features, and an
    # unmasked one takes the features alone
    feed = observed === nothing ? batch -> batch.features : batch -> (batch.features, batch.observed)
    objective = function (m, p, s, batch)
        pred, snew = m(feed(batch), p, s)
        # the loss is written for `targets x samples`; a columnwise batch is `targets x levels x
        # columns`, and every level of every column is a sample of the same likelihoods, so it is
        # flattened rather than given a second loss
        return (MLCD.Training.loss(plan, _flatten(pred), _flatten(batch.targets),
                                   _flatten(batch.valid), vec(batch.counts)), snew, (;))
    end

    # one set of batch buffers, filled in place, rather than a fresh gather per batch
    nb = min(batchsize, n)
    xb = _like(X, nb)
    yb = _like(Y, nb)
    vb = _like(valid, nb)
    cb = _like(counts, nb)
    ob = observed === nothing ? nothing : _like(observed, nb)
    order = Vector{Int}(undef, n)

    history = Float64[]
    for epoch in 1:epochs
        Random.randperm!(rng, order)
        epoch_loss = 0.0
        nbatch = 0
        for first_ in 1:batchsize:n
            idx = view(order, first_:min(first_ + batchsize - 1, n))
            k = length(idx)
            # the first k columns of each buffer, so the last batch of an epoch being short needs no
            # separate case
            batch = (features = _take(xb, 1:k), targets = _take(yb, 1:k),
                     valid = _take(vb, 1:k), counts = _take(cb, 1:k),
                     observed = ob === nothing ? nothing : _take(ob, 1:k))
            _gather!(batch, X, Y, valid, counts, observed, idx)
            _, batch_loss, _, state = Lux.Training.single_train_step!(ad, objective, batch, state)
            # a compiled backend hands back its own number type, so the loss is brought to the host
            # before it is tested and accumulated
            l = Float64(batch_loss)
            isfinite(l) || throw(ErrorException(
                "loss became $l at epoch $epoch; the run is stopped rather than continued " *
                "on a model that has already diverged"))
            epoch_loss += l
            nbatch += 1
        end
        push!(history, epoch_loss / nbatch)
        verbose && @info "epoch $epoch" loss = history[end]
    end
    return (parameters = state.parameters, states = state.states, history = history, model = model)
end

"""
Copy the columns `idx` of the dataset into `batch`'s buffers.

Written as whole-array gathers rather than a scalar loop so that it works for any array type the
caller hands in. Scalar indexing is disallowed, or ruinously slow, on a device or compiler-traced
array, and that is the only thing that would otherwise stop [`MLCD.train_model`](@ref) running on one.
"""
function _gather!(batch, X, Y, valid, counts, observed, idx)
    batch.features .= _take(X, idx)
    batch.targets .= _take(Y, idx)
    batch.valid .= _take(valid, idx)
    batch.counts .= _take(counts, idx)
    observed === nothing || (batch.observed .= _take(observed, idx))
    return nothing
end

"""
How many samples an array holds: its last dimension.

A pointwise batch is `features x rows` and a columnwise one is `groups x levels x columns`, so the
sample axis is the last in both and every batching operation is written against it rather than against
a rank.
"""
_samples(A::AbstractArray) = size(A, ndims(A))

"The slice of `A` holding samples `idx`."
_take(A::AbstractArray, idx) = selectdim(A, ndims(A), idx)

"A buffer shaped like `A` but holding `n` samples."
_like(A::AbstractArray, n::Int) = similar(A, Base.front(size(A))..., n)

"`targets x samples`, whatever rank the samples were spread over."
_flatten(A::AbstractMatrix) = A
_flatten(A::AbstractArray) = reshape(A, size(A, 1), :)

end # module
