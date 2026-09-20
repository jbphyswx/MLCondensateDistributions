"""
The four figures.

Static output, so there is no hover layer to ship; the axis, the legend and the direct labels carry
what a tooltip would. Every figure with two or more series has a legend, and the series that sits
below a 3:1 contrast ratio is also labelled directly.
"""
module Figures

using CairoMakie: CairoMakie as CM
using DataFrames: DataFrames
using Statistics: Statistics

include("theme.jl")
using .Theme: SERIES, SEQUENTIAL, SEQUENTIAL_NEUTRAL, DIVERGING, SURFACE, INK, INK_MUTED,
    apply_theme!, ring

export variance_vs_scale, closure_scatter, one_to_one, skew_q1_plane

const FIELD_LABELS = (m2_qt_qt = "qₜ", m2_w_w = "w", m2_thetali_thetali = "θ_li")

"Geometric-mean aggregation of a positive quantity within a group, for a log axis."
function _geomean(v)
    good = filter(x -> isfinite(x) && x > 0, v)
    isempty(good) && return NaN
    return exp(sum(log, good) / length(good))
end

"""
    variance_vs_scale(df, out; sets = (:all, :cloud), bands = 3) -> String

Variance against horizontal averaging scale, on log-log axes, one panel per height band.

This is the curve the reduction engine exists to produce: every scale in one planned pass.

Each variance is normalised by its own value at the coarsest scale, so the three fields share one
dimensionless axis. Plotting them raw would put `(kg/kg)²` beside `(m/s)²`, and their ratio would be an
artefact of the units rather than anything about the flow. Normalised, the curve reads directly as the
fraction of the field's total variance a box of that size still contains.

Each field is one hue; the conditional sample set is a dashed line of the same hue, so the set is a
secondary encoding and never competes with identity for a colour.
"""
function variance_vs_scale(df::DataFrames.DataFrame, out::AbstractString;
                           sets = (:all, :cloud), bands::Int = 3, min_windows::Int = 4)
    apply_theme!()
    # window positions per scale: rows divided by the levels and times they are spread over
    nlevels = length(unique(skipmissing(df.z)))
    ntimes = hasproperty(df, :timestep) ? length(unique(df.timestep)) : 1
    positions = Dict(s => count(==(s), df.extent_x) / (nlevels * ntimes)
                     for s in unique(df.extent_x))
    anchor = maximum(df.extent_x)
    plotted = sort([s for s in keys(positions) if positions[s] >= min_windows])
    isempty(plotted) && error("no scale has at least $min_windows window positions")
    zs = sort(unique(skipmissing(df.z)))
    isempty(zs) && error("the table carries no vertical coordinate to band by")
    # one panel per distinct level when there are few: banding a handful of values into more bands than
    # there are values leaves panels empty, and an empty axis autoscales to an unrelated range
    groups = length(zs) <= bands ? [[z] for z in zs] :
             [zs[round(Int, 1 + (i - 1) * (length(zs) - 1) / bands):round(Int, 1 + i * (length(zs) - 1) / bands)]
              for i in 1:bands]
    npanel = length(groups)

    fig = CM.Figure(size = (300 * npanel + 190, 340))
    axes_ = CM.Axis[]
    for (b, grp) in enumerate(groups)
        inband = [!ismissing(z) && z in grp for z in df.z]
        label = length(grp) == 1 ? "z = $(round(Int, grp[1])) m" :
                "z ∈ [$(round(Int, minimum(grp))), $(round(Int, maximum(grp)))] m"
        ax = CM.Axis(fig[1, b];
                     xscale = log10, yscale = log10,
                     xlabel = "horizontal averaging scale  (m)",
                     ylabel = b == 1 ? "variance / variance at coarsest scale" : "",
                     title = label)
        b > 1 && (ax.yticklabelsvisible = false)
        push!(axes_, ax)

        for (fi, field) in enumerate(keys(FIELD_LABELS))
            for set in sets
                col = set === :all ? field : Symbol(field, :__, set)
                hasproperty(df, col) || continue
                sub = df[inband, :]
                DataFrames.nrow(sub) == 0 && continue
                total = _geomean(sub[sub.extent_x .== anchor, col])
                isfinite(total) && total > 0 || continue
                ys = [_geomean(sub[sub.extent_x .== s, col]) for s in plotted]
                keep = isfinite.(ys)
                count(keep) >= 2 || continue
                xs, yv = plotted[keep], ys[keep] ./ total
                CM.lines!(ax, xs, yv;
                          color = SERIES[fi], linewidth = 2,
                          linestyle = set === :all ? :solid : (:dash, :dense))
                # slot 3 is below the contrast floor, so every field carries a visible label; placed at
                # the left end and aligned left, where there is room, rather than off the right edge
                if b == 1 && set === :all
                    CM.text!(ax, xs[1], yv[1]; text = " " * String(FIELD_LABELS[field]),
                             color = INK_MUTED, fontsize = 10, align = (:left, :bottom))
                end
            end
        end
    end
    for ax in axes_
        CM.xlims!(ax, nothing, nothing)
    end
    length(axes_) > 1 && CM.linkaxes!(axes_...)

    elems = [CM.LineElement(color = SERIES[i], linewidth = 2) for i in 1:length(FIELD_LABELS)]
    names = [String(FIELD_LABELS[f]) for f in keys(FIELD_LABELS)]
    styles = [CM.LineElement(color = INK_MUTED, linewidth = 2, linestyle = s)
              for s in (:solid, (:dash, :dense))]
    CM.Legend(fig[1, npanel + 1], [elems, styles], [names, ["all", "cloudy"]], ["field", "samples"];
              framevisible = false, labelsize = 10, titlesize = 10, titlefont = :regular)
    CM.Label(fig[0, 1:(npanel + 1)], "Subgrid variance against averaging scale";
             fontsize = 13, halign = :left, padding = (2, 0, 4, 0))
    CM.save(out, fig)
    return out
end

"""
    closure_scatter(df, out; closures, labels) -> String

Truth against each closure's prediction, one panel per closure, coloured by the normalised saturation
deficit.

Faceted rather than overlaid because a scatter puts every pair of series on screen at once, and the
palette clears its separation floors for three hues only under that condition — one hue per panel
sidesteps the question entirely and lets colour carry the continuous coordinate instead.
"""
function closure_scatter(df::DataFrames.DataFrame, out::AbstractString;
                         closures, labels, truth::Symbol = :cloud_fraction_truth)
    apply_theme!()
    names_ = collect(keys(closures))
    fig = CM.Figure(size = (270 * length(names_) + 110, 320))

    finite = [c for c in names_ if hasproperty(df, Symbol(c, :_cloud_fraction))]
    isempty(finite) && error("no closure prediction columns present in the table")

    # the colour range comes from the data: a fixed range hides all the structure whenever the sample
    # does not happen to span it
    q1 = filter(isfinite, df.Q1)
    crange = isempty(q1) ? (-1.0, 1.0) : (Statistics.quantile(q1, 0.02), Statistics.quantile(q1, 0.98))
    crange = crange[1] < crange[2] ? crange : (crange[1] - 1, crange[2] + 1)

    local plt
    for (i, c) in enumerate(finite)
        pred = df[!, Symbol(c, :_cloud_fraction)]
        obs = df[!, truth]
        keep = isfinite.(pred) .& isfinite.(obs) .& isfinite.(df.Q1)
        ax = CM.Axis(fig[1, i];
                     xlabel = "predicted cloud fraction",
                     ylabel = i == 1 ? "cloud fraction (truth)" : "",
                     title = String(labels[c]),
                     limits = (-0.03, 1.03, -0.03, 1.03), aspect = 1)
        i > 1 && (ax.yticklabelsvisible = false)
        CM.lines!(ax, [0, 1], [0, 1]; color = (INK_MUTED, 0.5), linewidth = 1)
        plt = CM.scatter!(ax, pred[keep], obs[keep];
                          color = df.Q1[keep], colormap = SEQUENTIAL,
                          colorrange = crange, markersize = 5)
    end
    CM.Colorbar(fig[1, length(finite) + 1], plt; label = "Q₁ = s̄ / σ_s",
                labelsize = 10, ticklabelsize = 10)
    CM.Label(fig[0, 1:(length(finite) + 1)], "Truth against closure prediction";
             fontsize = 13, halign = :left, padding = (2, 0, 4, 0))
    CM.save(out, fig)
    return out
end

"""
    one_to_one(df, out; closures, labels, nbins = 12) -> String

Truth against prediction as a binned median with an interquartile band, beside the residual.

The residual panel earns its place: these closures differ from one another by far less than they differ
from the truth, so on the one-to-one panel alone their curves sit on top of each other and only one is
visible. Subtracting the prediction is what separates them.

Read as an ensemble statement. A closure whose median lands on the diagonal can still be wrong on every
individual window, which is what the interquartile band is there to show.
"""
function one_to_one(df::DataFrames.DataFrame, out::AbstractString;
                    closures, labels, truth::Symbol = :cloud_fraction_truth, nbins::Int = 12)
    apply_theme!()
    names_ = [c for c in keys(closures) if hasproperty(df, Symbol(c, :_cloud_fraction))]
    isempty(names_) && error("no closure prediction columns present in the table")

    fig = CM.Figure(size = (760, 360))
    ax1 = CM.Axis(fig[1, 1]; xlabel = "predicted cloud fraction", ylabel = "cloud fraction (truth)",
                  limits = (-0.03, 1.03, -0.03, 1.03), aspect = 1,
                  title = "Binned median and interquartile range")
    ax2 = CM.Axis(fig[1, 2]; xlabel = "predicted cloud fraction",
                  ylabel = "truth − predicted", title = "Residual")
    CM.lines!(ax1, [0, 1], [0, 1]; color = (INK_MUTED, 0.5), linewidth = 1)
    CM.hlines!(ax2, [0.0]; color = (INK_MUTED, 0.5), linewidth = 1)

    edges = range(0, 1; length = nbins + 1)
    for (i, c) in enumerate(names_)
        pred, obs = df[!, Symbol(c, :_cloud_fraction)], df[!, truth]
        keep = isfinite.(pred) .& isfinite.(obs)
        centres, med, lo, hi = Float64[], Float64[], Float64[], Float64[]
        for b in 1:nbins
            sel = keep .& (pred .>= edges[b]) .& (pred .< edges[b + 1])
            count(sel) >= 5 || continue
            y = obs[sel]
            push!(centres, (edges[b] + edges[b + 1]) / 2)
            push!(med, Statistics.median(y))
            push!(lo, Statistics.quantile(y, 0.25))
            push!(hi, Statistics.quantile(y, 0.75))
        end
        isempty(centres) && continue
        CM.band!(ax1, centres, lo, hi; color = (SERIES[i], 0.16))
        CM.lines!(ax1, centres, med; color = SERIES[i], linewidth = 2)
        CM.band!(ax2, centres, lo .- centres, hi .- centres; color = (SERIES[i], 0.16))
        CM.lines!(ax2, centres, med .- centres; color = SERIES[i], linewidth = 2)
        # selective: only the series below the contrast floor is labelled directly, on the panel where
        # the curves are separated enough for a label to attach to one of them
        if i == 3
            CM.text!(ax2, centres[end], med[end] - centres[end]; text = " " * String(labels[c]),
                     color = INK_MUTED, fontsize = 9, align = (:right, :top))
        end
    end

    CM.Legend(fig[1, 3], [CM.LineElement(color = SERIES[i], linewidth = 2) for i in 1:length(names_)],
              [String(labels[c]) for c in names_]; framevisible = false, labelsize = 10)
    CM.save(out, fig)
    return out
end

"""
    skew_q1_plane(df, out; closure, nsk = 60, nq = 60) -> String

Cloud fraction over the plane the double-Gaussian closure is a function of, with the truth overlaid.

The closure's normalised parameters depend on the deficit's skewness alone, so its cloud fraction is a
function of `(skewness, Q1)` and nothing else. That makes this plane the natural place to see whether
the truth lies on the surface or off it. The surface is one hue, light to dark; the overlaid points
wear a surface ring so they stay legible against it.
"""
function skew_q1_plane(df::DataFrames.DataFrame, out::AbstractString;
                       closure, evaluate, residual_column::Symbol, nsk::Int = 60, nq::Int = 60,
                       truth::Symbol = :cloud_fraction_truth)
    apply_theme!()
    sks = range(-2.5, 2.5; length = nsk)
    q1s = range(-4.0, 2.0; length = nq)
    surface = fill(NaN, nsk, nq)
    for (i, sk) in enumerate(sks), (j, q) in enumerate(q1s)
        surface[i, j] = try
            evaluate(closure, (sbar = q, sigma_s = 1.0, skewness_s = sk)).cloud_fraction
        catch e
            e isa ArgumentError ? NaN : rethrow()
        end
    end

    fig = CM.Figure(size = (470, 360))
    ax = CM.Axis(fig[1, 1]; xlabel = "skewness of s", ylabel = "Q₁ = s̄ / σₛ",
                 title = "Closure cloud fraction over its own plane, truth overlaid")
    # a neutral surface, so the diverging marks over it share no hue with it
    hm = CM.heatmap!(ax, sks, q1s, surface; colormap = SEQUENTIAL_NEUTRAL, colorrange = (0, 1))
    CM.contour!(ax, sks, q1s, surface; levels = [0.1, 0.25, 0.5, 0.75, 0.9],
                color = (INK, 0.35), linewidth = 1)

    # points carry the signed departure from the surface, which is invisible on the surface's own scale
    keep = isfinite.(df.skewness_s) .& isfinite.(df.Q1) .& isfinite.(df[!, truth]) .&
           isfinite.(df[!, residual_column])
    local sc
    if any(keep)
        resid = df[!, truth][keep] .- df[!, residual_column][keep]
        lim = max(maximum(abs, resid), eps())
        sc = CM.scatter!(ax, df.skewness_s[keep], df.Q1[keep];
                         color = resid, colormap = DIVERGING, colorrange = (-lim, lim),
                         markersize = 9, strokecolor = (INK_MUTED, 0.7), strokewidth = 0.8)
    end
    CM.Colorbar(fig[1, 2], hm; label = "closure cloud fraction", labelsize = 10, ticklabelsize = 10)
    any(keep) && CM.Colorbar(fig[1, 3], sc; label = "truth − closure", labelsize = 10, ticklabelsize = 10)
    CM.save(out, fig)
    return out
end

end # module
