"""
AMIP baseline batch data generation entrypoint.

This script processes site/month cases in batches, optionally in parallel,
and pauses between batches when running interactively so you can decide whether
to continue.
"""

using Pkg: Pkg
Pkg.activate(@__DIR__)

using DataFrames: DataFrames
using Dates: Dates
using Distributed: Distributed
using Random: Random
using Parquet2: Parquet2
using SwirlLMCloudBench: SwirlLMCloudBench
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using MLCondensateDistributions.GoogleLES: GoogleLES

include("generate_data.jl")

const SCRIPT_DIR = @__DIR__
const BATCH_SCRIPT_PATH = @__FILE__

function case_parquet_filename(site_id::Int, month::Int, experiment::Symbol)
    site_id_str = string(site_id, pad=3)
    month_str = string(month, pad=2)
    experiment_str = string(experiment)
    return "googleles_case__$(site_id_str)__month__$(month_str)__exp__$(experiment).parquet"
end

function case_parquet_path(site_id::Int, month::Int, experiment::Symbol, output_dir::String)
    return joinpath(output_dir, case_parquet_filename(site_id, month, experiment))
end

function count_rows(file_path::String)
    if !isfile(file_path)
        return 0
    end
    return DataFrames.nrow(DataFrames.DataFrame(Parquet2.Dataset(file_path)))
end

function case_rows(site_id::Int, month::Int, experiment::Symbol, output_dir::String)
    return count_rows(case_parquet_path(site_id, month, experiment, output_dir))
end

function case_is_satisfied(case::NamedTuple; checked_cases, experiment::Symbol, output_dir::String)
    parquet_path = case_parquet_path(case.site_id, case.month, experiment, output_dir)
    # Canonical condition: parquet file exists (non-empty for generated, zero-row for cloudfree).
    return isfile(parquet_path)
end

function expand_cases(candidate_sites, candidate_months)
    cases = NamedTuple{(:site_id, :month)}[]
    for month in candidate_months
        for site_id in candidate_sites
            push!(cases, (site_id=site_id, month=month))
        end
    end
    return cases
end

function prompt_continue(batch_index::Int, total_batches::Int)
    if !(stdin isa Base.TTY) && !isinteractive()
        return true
    end

    print("Finished batch $(batch_index)/$(total_batches). Continue? [Y/n] ")
    flush(stdout)
    answer = lowercase(strip(readline(stdin)))
    return isempty(answer) || answer in ("y", "yes")
end

function run_case!(site_id::Int, month::Int; experiment::Symbol, output_dir::String, max_timesteps::Int, timestep_batch_size::Int, min_dh::Float32, include_cfsites::Bool, verbose::Bool, tabular_options::MLCD.TabularBuildOptions)
    started_at = time()
    println("Case start: site=$(site_id), month=$(month), experiment=$(experiment), max_timesteps=$(max_timesteps), timestep_batch_size=$(timestep_batch_size)")

    generate_data!(;
        site_id=site_id,
        month=month,
        experiment=experiment,
        output_dir=output_dir,
        max_timesteps=max_timesteps,
        timestep_batch_size=timestep_batch_size,
        min_dh=min_dh,
        include_cfsites=include_cfsites,
        verbose=verbose,
        tabular_options=tabular_options,
    )

    rows = case_rows(site_id, month, experiment, output_dir)
    status = rows > 0 ? "generated" : "cloudfree"
    elapsed = round(time() - started_at; digits=1)
    println("Case done: site=$(site_id), month=$(month), status=$(status), rows=$(rows), elapsed=$(elapsed)s")
    println("\n----------------\n")
    return (site_id=site_id, month=month, rows=rows, status=status, timestamp=string(Dates.now()))
end

function run_case_batch(cases::AbstractVector{<:NamedTuple}; experiment::Symbol, output_dir::String, max_timesteps::Int, timestep_batch_size::Int, min_dh::Float32, include_cfsites::Bool, verbose::Bool, threaded::Bool, tabular_options::MLCD.TabularBuildOptions)
    if threaded
        tasks = [Base.Threads.@spawn run_case!(case.site_id, case.month; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, tabular_options=tabular_options) for case in cases]
        return fetch.(tasks)
    end

    results = NamedTuple[]
    for case in cases
        push!(results, run_case!(case.site_id, case.month; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, tabular_options=tabular_options))
    end
    return results
end

function run_case_batch_omt(cases::AbstractVector{<:NamedTuple}; experiment::Symbol, output_dir::String, max_timesteps::Int, timestep_batch_size::Int, min_dh::Float32, include_cfsites::Bool, verbose::Bool, tabular_options::MLCD.TabularBuildOptions)
    pkg_path = Base.find_package("OhMyThreads")
    if pkg_path === nothing
        error("PARALLEL_BACKEND=omt requested but OhMyThreads is not available in this environment.")
    end

    OMT = Base.require(Base.PkgId(Base.UUID("67456a42-1dca-4109-a031-0a68de7e3ad5"), "OhMyThreads"))
    return OMT.tmap(cases) do case
        run_case!(case.site_id, case.month; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, tabular_options=tabular_options)
    end
end

function run_case_batch_distributed(cases::AbstractVector{<:NamedTuple}; experiment::Symbol, output_dir::String, max_timesteps::Int, timestep_batch_size::Int, min_dh::Float32, include_cfsites::Bool, verbose::Bool, tabular_options::MLCD.TabularBuildOptions)
    if Distributed.nworkers() == 1
        error("PARALLEL_BACKEND=distributed requested but no workers are available.")
    end

    for w in Distributed.workers()
        Distributed.remotecall_wait(w, SCRIPT_DIR, BATCH_SCRIPT_PATH) do script_dir, batch_script_path
            if !isdefined(Main, :run_case!)
                Base.include(Main, batch_script_path)
            end
            nothing
        end
    end

    return Distributed.pmap(cases) do case
        Main.Random.seed!(1234 + case.site_id + 1000 * case.month)
        Main.run_case!(case.site_id, case.month; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, tabular_options=tabular_options)
    end
end


function batch_generate_data!(;
    candidate_sites = SwirlLMCloudBench.Catalog.CLOUDBENCH_CASE_INDICES,
    candidate_months = SwirlLMCloudBench.Catalog.CLOUDBENCH_MONTHS,
    batch_size::Int = 100,
    distributed_workers::Int = 0,
    experiment::Symbol = :amip,
    output_dir::String = MLCD.Paths.processed_data_root(),
    max_timesteps::Int = 0,
    timestep_batch_size::Int = 0,
    min_dh::Float32 = Float32(200),
    include_cfsites::Bool = false,
    verbose::Bool = true,
    parallel_backend::MLCD.AbstractParallelBackend = MLCD.SerialParallelBackend(),
    pause_between_batches::Bool = true,
    force_reprocess::Bool = false,
    tabular_options::MLCD.TabularBuildOptions = MLCD.tabular_build_options_from_env(),
)
    mkpath(output_dir)
    mkpath(MLCD.Paths.workflow_cache_root())

    if (distributed_workers > 0) && !(parallel_backend isa MLCD.DistributedParallelBackend)
        current_workers = Distributed.nworkers()
        if current_workers < distributed_workers
            Distributed.addprocs(distributed_workers - current_workers)
        end
        parallel_backend = MLCD.DistributedParallelBackend(distributed_workers)
    end

    cases = expand_cases(candidate_sites, candidate_months)
    checked_cases = MLCD.WorkflowState.load_checked_cases(MLCD.WorkflowState.checked_cases_path("amip_baseline"))
    pending_cases = if force_reprocess
        cases
    else
        filter(case -> !case_is_satisfied(case; checked_cases=checked_cases, experiment=experiment, output_dir=output_dir), cases)
    end

    if isempty(pending_cases)
        println("No unprocessed cases found; nothing to do.")
        return output_dir
    end

    total_batches = cld(length(pending_cases), max(batch_size, 1))
    println("Processing $(length(pending_cases)) cases in $(total_batches) batches of up to $(batch_size) case(s) each.")
    backend_str = if parallel_backend isa MLCD.DistributedParallelBackend
        "distributed"
    elseif parallel_backend isa MLCD.ThreadsParallelBackend
        "threads"
    elseif parallel_backend isa MLCD.SerialParallelBackend
        "serial"
    else
        "unknown"
    end
    println("Parallel backend: $(backend_str)")
    println("Pause between batches: $(pause_between_batches)")
    println("Force reprocess: $(force_reprocess)")
    println("Timestep batch size: $(timestep_batch_size)")
    if verbose
        println(MLCD.tabular_build_options_summary(tabular_options))
    end

    cache_path = MLCD.WorkflowState.checked_cases_path("amip_baseline")
    processed_rows = 0

    for (batch_index, start_idx) in enumerate(1:max(batch_size, 1):length(pending_cases))
        stop_idx = min(start_idx + batch_size - 1, length(pending_cases))
        batch_cases = pending_cases[start_idx:stop_idx]
        println("Starting batch $(batch_index)/$(total_batches) with $(length(batch_cases)) case(s)...")

        results = if parallel_backend isa MLCD.DistributedBackend
            run_case_batch_distributed(batch_cases; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, tabular_options=tabular_options)
        elseif parallel_backend isa MLCD.ThreadsBackend
            run_case_batch(batch_cases; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, threaded=true, tabular_options=tabular_options)
        else
            run_case_batch(batch_cases; experiment=experiment, output_dir=output_dir, max_timesteps=max_timesteps, timestep_batch_size=timestep_batch_size, min_dh=min_dh, include_cfsites=include_cfsites, verbose=verbose, threaded=false, tabular_options=tabular_options)
        end

        batch_rows = 0
        for result in results
            key = MLCD.WorkflowState.case_key(result.site_id, result.month, experiment)
            MLCD.WorkflowState.record_checked_case!(cache_path, result.site_id, result.month, experiment; status=result.status, rows=result.rows, timesteps=max_timesteps)
            checked_cases[key] = (status = result.status, rows = result.rows, timesteps = max_timesteps, timestamp = result.timestamp)
            batch_rows += result.rows
        end

        processed_rows += batch_rows
        println("Finished batch $(batch_index)/$(total_batches); rows added this batch=$(batch_rows), rows added total=$(processed_rows)")

        if batch_index < total_batches && pause_between_batches && !prompt_continue(batch_index, total_batches)
            println("Stopping after batch $(batch_index) at user request.")
            break
        end
    end

    println("Batch data generation complete: $(output_dir)")
    return output_dir
end

"""
    run_preferred_batch_generate!(; kwargs...)

Preferred single-entry workflow for interactive REPL use.
Defaults to full-case GoogleLES loading, serial batch execution, and
no pause between batches. Override any keyword argument as needed.
"""
function run_preferred_batch_generate!(;
    candidate_sites = SwirlLMCloudBench.Catalog.CLOUDBENCH_CASE_INDICES,
    candidate_months = SwirlLMCloudBench.Catalog.CLOUDBENCH_MONTHS,
    batch_size::Int = 100,
    parallel_backend::MLCD.AbstractParallelBackend = MLCD.AutoBackend(),
    max_timesteps::Int = 0,
    force_reprocess::Bool = false,
    verbose::Bool = true,
)
    tabular_opts = MLCD.tabular_build_options_from_env(force_fullcase=true)

    # Determine backend: if distributed_workers is specified, use distributed
    parallel_backend = if distributed_workers > 0
        MLCD.DistributedBackend()
    else
        MLCD.SerialParallelBackend()
    end

    return batch_generate_data!(;
        candidate_sites=candidate_sites,
        candidate_months=candidate_months,
        batch_size=batch_size,
        distributed_workers=distributed_workers,
        max_timesteps=max_timesteps,
        timestep_batch_size=0,
        parallel_backend=parallel_backend,
        pause_between_batches=false,
        force_reprocess=force_reprocess,
        verbose=verbose,
        tabular_options=tabular_opts,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_preferred_batch_generate!()
end