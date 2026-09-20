#!/usr/bin/env julia
"""
Generate tabular block statistics for one Swirl-LM case, store them, and plot them against the
reference closures.

    julia --project=. run.jl --bounded          one case, a couple of timesteps
    julia --project=. run.jl                    the case and timesteps config.toml asks for
    julia --project=. run.jl --mirror /path     read a local mirror instead of the network

Settings come from `config.toml`; the depot root is overridden by `MLCD_DATA_ROOT`.
"""

using DataFrames: DataFrames
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using SwirlLMCloudBench: Simulation
using TOML: TOML

include("src/diagnose.jl")
include("src/figures.jl")
using .Diagnose: CLOSURES, CLOSURE_LABELS, add_closure_predictions!, deficit_only, provider
using .Figures: variance_vs_scale, closure_scatter, one_to_one, skew_q1_plane

const HERE = @__DIR__

"""
    cloud_threshold(cfg) -> Float64

Condensate mass fraction defining a cloudy sample, defaulting to this dataset's own published value,
which is what `cloud_fraction` means in its output. `config.toml` may override it.
"""
cloud_threshold(cfg) = haskey(cfg["reduction"], "cloud_threshold_qc") ?
    Float64(cfg["reduction"]["cloud_threshold_qc"]) : Simulation.CLOUDBENCH_CLOUD_THRESHOLD

"The saturation deficit, derived per grid point so its third moment is a single-field moment."
function deficit_derivation(tp)
    return MLCD.Reduce.Derivation(produces = [:s], reads = [:qt, :thetali, :p],
        fn = f -> (s = deficit_only.(Ref(tp), f.qt, f.thetali, f.p),))
end

function build_request(cfg, tp)
    Q, C = MLCD.Quantities, MLCD.Conditions
    cloud = C.SampleSet(:cloud, C.Threshold(:qc, >=(cloud_threshold(cfg))))
    quantities = MLCD.Quantities.AbstractQuantity[
        Q.Mean(:qt), Q.Mean(:thetali), Q.Mean(:ta), Q.Mean(:p), Q.Mean(:rho),
        Q.Mean(:w), Q.Mean(:ql), Q.Mean(:qi), Q.Mean(:qc), Q.Mean(:s),
        Q.Variance(:qt), Q.Variance(:thetali), Q.Variance(:w), Q.Variance(:s),
        Q.Covariance(:qt, :thetali), Q.Covariance(:qt, :w), Q.Covariance(:thetali, :w),
        Q.Covariance(:s, :w),
        Q.Moment(:w, :w, :w), Q.Moment(:s, :s, :s),
    ]
    return MLCD.Reduce.ReductionRequest(
        quantities = quantities,
        sample_sets = [cloud],
        horizontal_extents = Float64.(cfg["reduction"]["horizontal_extents_m"]),
        vertical_extent = Float64(cfg["reduction"]["max_vertical_extent_m"]),
        derivations = [deficit_derivation(tp)],
    )
end

"""
    reduce_case_timesteps(req, src, case, timesteps; threshold) -> DataFrame

Reduce each timestep separately, skipping any whose screening field holds no cloud. Time is the sample
axis: every window stays inside one timestep, so no accumulator has to be merged across reads.
"""
function reduce_case_timesteps(req, src, case, timesteps; threshold)
    grid = MLCD.Sources.grid(src, case)
    roles = MLCD.Grids.roles(grid)
    td = findfirst(==(:time), roles)
    td === nothing && error("this source's grid has no time axis; its roles are $roles")
    zd = findfirst(==(:z), roles)

    frames = DataFrames.DataFrame[]
    for t in timesteps
        zr = SL.cloudy_z_range(src, case; threshold = threshold, timestep = t)
        if zr === nothing
            @info "timestep $t holds no cloud; skipped without reading anything else"
            continue
        end
        ranges = [d == td ? (t:t) : (d == zd ? zr : (1:grid.axes[d].length)) for d in 1:length(roles)]
        df = MLCD.Reduce.reduce_case(req, src, case; slab = MLCD.Sources.Slab(ranges))
        df[!, :timestep] = fill(t, DataFrames.nrow(df))
        push!(frames, df)
        @info "timestep $t reduced" rows = DataFrames.nrow(df) levels = length(zr)
    end
    isempty(frames) && error("every requested timestep was cloud-free")
    return reduce(vcat, frames)
end

function main(args)
    bounded = "--bounded" in args
    mi = findfirst(==("--mirror"), args)
    mirror = mi === nothing ? nothing : args[mi + 1]

    cfg = TOML.parsefile(joinpath(HERE, "config.toml"))
    depot = MLCD.Depot.DataDepot(; config = joinpath(HERE, "config.toml"))
    tp = provider()

    case = SL.CloudBenchInstance(cfg["case"]["site_id"], cfg["case"]["month"],
                                 Symbol(cfg["case"]["experiment"]))
    src = SL.SwirlLMSource(; root = mirror)
    req = build_request(cfg, tp)

    grid = MLCD.Sources.grid(src, case)
    ntimes = MLCD.Grids.axis(grid, :time).length
    timesteps = bounded ? (1:min(cfg["bounded"]["max_timesteps"], ntimes)) : (1:ntimes)
    @info "reducing" case = MLCD.Sources.case_string(src, case) timesteps = length(timesteps) bounded

    df = reduce_case_timesteps(req, src, case, timesteps; threshold = cloud_threshold(cfg))

    # truth: cloud fraction is the conditional count over the total, condensate is the block mean
    df[!, :cloud_fraction_truth] = df.n__cloud ./ df.n
    add_closure_predictions!(df, tp)

    meta = MLCD.Store.StoreMetadata(
        source = "swirl_lm", quantities = req.quantities, sample_sets = req.sample_sets,
        request = "SwirlLMCloudBench/proof_of_concept" * (bounded ? " --bounded" : ""),
        extra = merge(MLCD.ClosureInputs.constant_provenance(tp),
                      Dict("pressure_convention" => "p_ref",
                           "phase_split" => "Simulation.condensate_liquid_fraction " *
                               "$(Simulation.CONDENSATE_T_ICENUC)-$(Simulation.CONDENSATE_T_FREEZE) K",
                           "cloud_threshold_qc" => string(cloud_threshold(cfg)),
                           "timesteps" => string(length(timesteps)))))
    dir = MLCD.Store.write_partition(depot, "swirl_lm", "blocks",
                                     MLCD.Sources.case_string(src, case), df, meta)
    @info "stored" dir rows = DataFrames.nrow(df)

    figdir = joinpath(HERE, "figures")
    mkpath(figdir)
    make_figures(df, figdir)
    return df
end

"Write the four figures from a table that already carries closure predictions."
function make_figures(df, figdir)
    written = String[]
    push!(written, variance_vs_scale(df, joinpath(figdir, "variance_vs_scale.png")))
    push!(written, closure_scatter(df, joinpath(figdir, "closure_scatter.png");
                                   closures = CLOSURES, labels = CLOSURE_LABELS))
    push!(written, one_to_one(df, joinpath(figdir, "one_to_one.png");
                              closures = CLOSURES, labels = CLOSURE_LABELS))
    push!(written, skew_q1_plane(df, joinpath(figdir, "skew_q1_plane.png");
                                 closure = CLOSURES.dg_naumann,
                                 evaluate = MLCD.Closures.evaluate,
                                 residual_column = :dg_naumann_cloud_fraction))
    @info "figures written" written
    return written
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    main(ARGS)
end
