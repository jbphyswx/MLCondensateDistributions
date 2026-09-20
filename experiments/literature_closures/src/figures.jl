"""
The seven figures.

Static output, so there is no hover layer to ship; the axis, the legend and the direct labels carry
what a tooltip would. Every figure with two or more series has a legend, and forms that put every pair
of series on screen at once are faceted rather than overlaid, because the palette clears its
colour-vision separation floors for three hues only under that condition.

A closure that cannot be fed leaves a **blank** cell, never a number. That is the whole point of
carrying `coverage` and `status` this far: a missing capability and a measured zero are different
findings and must not look alike.
"""
module Figures

using CairoMakie: CairoMakie as CM
using DataFrames: DataFrames
using Statistics: Statistics

include("theme.jl")
using .Theme: SERIES, SEQUENTIAL, SEQUENTIAL_NEUTRAL, DIVERGING, SURFACE, INK, INK_MUTED,
    VERDICT_COLOUR, apply_theme!, ring

export closure_scatter, skill_matrix, published_vs_calibrated, skill_profiles,
       elasticity_tornado, parameter_displacement, coverage_matrix

_present(v) = [x for x in v if x !== missing && !ismissing(x) && isfinite(x)]

"""
    _require(df, cols, what)

Refuse a table that cannot carry the figure, naming what is absent, before any column is touched.

Checked up front rather than left to fail on first access, so every figure refuses the same way and
with a message about the figure instead of whichever column happened to be reached first.
"""
function _require(df, cols, what::AbstractString)
    DataFrames.nrow(df) > 0 || throw(ArgumentError("$what: the table has no rows"))
    absent = [c for c in cols if !(c in DataFrames.propertynames(df))]
    isempty(absent) ||
        throw(ArgumentError("$what: the table is missing $(join(absent, ", "))"))
    return nothing
end

"Robust colour range from the data: a fixed range hides all structure whenever the sample misses it."
function _crange(v, lo = 0.02, hi = 0.98)
    g = _present(v)
    isempty(g) && return (-1.0, 1.0)
    a, b = Statistics.quantile(g, lo), Statistics.quantile(g, hi)
    return a < b ? (a, b) : (a - 1, b + 1)
end

# text on a filled cell takes the surface colour once the fill is dark enough to swallow ink, which
# includes a cell below the range, since that is drawn in the clip colour rather than the light end
function _cell_ink(v, crange)
    v < crange[1] && return SURFACE
    return (v - crange[1]) / (crange[2] - crange[1] + eps()) > 0.6 ? SURFACE : INK
end

"""
    _matrix_figure(rowlabels, collabels, M, annot, out; ...) -> String

A labelled matrix whose `NaN` cells stay blank, with one annotation string per cell.
"""
function _matrix_figure(rowlabels, collabels, M, annot, out::AbstractString;
                        title::AbstractString, cbarlabel::AbstractString,
                        colormap = SEQUENTIAL, colorrange = (0, 1), cellwidth = 96,
                        lowclip = nothing)
    apply_theme!()
    nr, nc = length(rowlabels), length(collabels)
    fig = CM.Figure(size = (cellwidth * nc + 300, 34 * nr + 150))
    ax = CM.Axis(fig[1, 1];
                 xticks = (1:nc, collect(collabels)), yticks = (1:nr, collect(rowlabels)),
                 xticklabelrotation = nc > 3 ? pi / 9 : 0.0,
                 yreversed = true, title = title,
                 xgridvisible = false, ygridvisible = false)
    hm = CM.heatmap!(ax, 1:nc, 1:nr, permutedims(M); colormap = colormap, colorrange = colorrange,
                     lowclip = lowclip)
    for i in 1:nr, j in 1:nc
        isnan(M[i, j]) && continue
        isempty(annot[i, j]) && continue
        CM.text!(ax, j, i; text = annot[i, j], align = (:center, :center), fontsize = 9,
                 color = _cell_ink(M[i, j], colorrange))
    end
    CM.xlims!(ax, 0.5, nc + 0.5)
    CM.ylims!(ax, nr + 0.5, 0.5)
    CM.Colorbar(fig[1, 2], hm; label = cbarlabel, labelsize = 10, ticklabelsize = 10)
    CM.save(out, fig)
    return out
end

"Rows of a predictions table that carry a comparable pair."
function _scored(pred, target::Symbol)
    sel = [r.target === target && r.status === :ok && r.observed !== missing &&
           r.predicted !== missing for r in DataFrames.eachrow(pred)]
    return pred[sel, :]
end

"""
    closure_scatter(pred, out; target, mode) -> String

Truth against prediction, one panel per closure, coloured by the normalised saturation deficit.

Faceted rather than overlaid: a scatter puts every pair of series on screen at once, which is the
condition under which only the first three hues separate safely. One hue per panel sidesteps that and
frees colour to carry the continuous coordinate instead.
"""
function closure_scatter(pred::DataFrames.DataFrame, out::AbstractString;
                         target::Symbol = :cloud_fraction, mode::Symbol = :published)
    apply_theme!()
    _require(pred, (:target, :status, :observed, :predicted, :mode, :closure, :Q1), "closure_scatter")
    df = _scored(pred, target)
    df = df[df.mode .=== mode, :]
    DataFrames.nrow(df) > 0 || throw(ArgumentError(
        "closure_scatter: no scored prediction for target :$target at mode :$mode"))
    closures = sort(unique(df.closure))
    crange = _crange(df.Q1)

    fig = CM.Figure(size = (250 * length(closures) + 150, 320))
    local plt
    for (i, c) in enumerate(closures)
        sub = df[df.closure .=== c, :]
        ax = CM.Axis(fig[1, i]; xlabel = "predicted", ylabel = i == 1 ? "truth" : "",
                     title = String(c), aspect = 1)
        i > 1 && (ax.yticklabelsvisible = false)
        o, p = _present(sub.observed), _present(sub.predicted)
        lo = min(minimum(o), minimum(p))
        hi = max(maximum(o), maximum(p))
        pad = (hi - lo) / 20 + eps()
        CM.lines!(ax, [lo - pad, hi + pad], [lo - pad, hi + pad]; color = (INK_MUTED, 0.5),
                  linewidth = 1)
        q = [x === missing ? NaN : x for x in sub.Q1]
        plt = CM.scatter!(ax, collect(sub.predicted), collect(sub.observed);
                          color = q, colormap = SEQUENTIAL, colorrange = crange, markersize = 6)
        CM.limits!(ax, lo - pad, hi + pad, lo - pad, hi + pad)
    end
    CM.Colorbar(fig[1, length(closures) + 1], plt; label = "Q₁ = s̄ / σₛ",
                labelsize = 10, ticklabelsize = 10)
    CM.Label(fig[0, 1:(length(closures) + 1)],
             "Truth against prediction — $(target), $(mode) constants";
             fontsize = 13, halign = :left, padding = (2, 0, 4, 0))
    CM.save(out, fig)
    return out
end

"""
    skill_matrix(sk, out; metric = :skill, mode = :published) -> String

Closures against targets, coloured by skill. A closure that cannot be fed leaves the cell blank.
"""
function skill_matrix(sk::DataFrames.DataFrame, out::AbstractString;
                      metric::Symbol = :skill, mode::Symbol = :published)
    _require(sk, (:mode, :closure, :target, metric), "skill_matrix")
    df = sk[sk.mode .=== mode, :]
    DataFrames.nrow(df) > 0 ||
        throw(ArgumentError("skill_matrix: the skill table carries no row at mode :$mode"))
    closures = sort(unique(df.closure))
    targets = sort(unique(df.target))
    M = fill(NaN, length(closures), length(targets))
    A = fill("", length(closures), length(targets))
    for r in DataFrames.eachrow(df)
        i = findfirst(==(r.closure), closures)
        j = findfirst(==(r.target), targets)
        v = r[metric]
        (v === missing || !isfinite(v)) && continue
        M[i, j] = v
        A[i, j] = string(round(v; digits = 3))
    end
    # skill is bounded above by one and unbounded below, and below zero is a different kind of
    # outcome rather than a magnitude worth resolving: one clip colour says "worse than the observed
    # mean", and the printed number carries how much worse
    return _matrix_figure(String.(closures), String.(targets), M, A, out;
                          title = "Skill by closure and target — $(mode) constants " *
                                  "(blank: cannot be fed; red: worse than the observed mean)",
                          cbarlabel = String(metric), colorrange = (0, 1),
                          lowclip = DIVERGING[end])
end

"""
    coverage_matrix(sk, out; mode = :published) -> String

The share of rows each closure could actually be evaluated on.

This sits beside every skill matrix on purpose: a closure scoring well on two percent of the data has
not been shown to work, and only this figure says so.
"""
function coverage_matrix(sk::DataFrames.DataFrame, out::AbstractString; mode::Symbol = :published)
    _require(sk, (:mode, :closure, :target, :coverage, :n_pairs), "coverage_matrix")
    df = sk[sk.mode .=== mode, :]
    DataFrames.nrow(df) > 0 ||
        throw(ArgumentError("coverage_matrix: the skill table carries no row at mode :$mode"))
    closures = sort(unique(df.closure))
    targets = sort(unique(df.target))
    M = fill(NaN, length(closures), length(targets))
    A = fill("", length(closures), length(targets))
    for r in DataFrames.eachrow(df)
        i = findfirst(==(r.closure), closures)
        j = findfirst(==(r.target), targets)
        M[i, j] = r.coverage
        A[i, j] = "$(r.n_pairs)"
    end
    return _matrix_figure(String.(closures), String.(targets), M, A, out;
                          title = "Coverage by closure and target (cell text: rows scored)",
                          cbarlabel = "share of rows scored", colorrange = (0, 1))
end

"""
    published_vs_calibrated(sk, out; verdicts = Dict()) -> String

The headline. For every closure and target, the skill at the paper's own constants beside the skill
after retuning, as a dumbbell.

The gap between the two dots is the whole question this experiment asks: a short gap at high skill is a
closure whose structure is right, and a long gap means the published form was carrying its tuning. The
dots are the two modes, so the comparison is read directly rather than inferred from two tables.
"""
function published_vs_calibrated(sk::DataFrames.DataFrame, out::AbstractString;
                                 verdicts::AbstractDict = Dict(), floor_at::Real = -0.5)
    apply_theme!()
    _require(sk, (:closure, :target, :mode, :skill), "published_vs_calibrated")
    pairs_ = NamedTuple[]
    for g in DataFrames.groupby(sk, [:closure, :target])
        pub = filter(r -> r.mode === :published, collect(DataFrames.eachrow(g)))
        cal = filter(r -> r.mode === :calibrated, collect(DataFrames.eachrow(g)))
        (isempty(pub) || isempty(cal)) && continue
        sp, sc = first(pub).skill, first(cal).skill
        (sp === missing || sc === missing) && continue
        push!(pairs_, (label = "$(first(g.closure)) · $(first(g.target))",
                       closure = first(g.closure), published = sp, calibrated = sc))
    end
    isempty(pairs_) && throw(ArgumentError(
        "published_vs_calibrated: no closure has both a published and a calibrated skill"))
    sort!(pairs_; by = r -> r.published)

    n = length(pairs_)
    # a skill of -15 would compress the whole readable band into a sliver, so the axis stops at a
    # floor and anything past it is drawn there as a triangle with its true value written beside it
    top = 1.05
    span = top - floor_at
    fig = CM.Figure(size = (680, 34 * n + 170))
    # no tick past one, where the reserved label column is and where no skill can lie
    ticks = sort(unique(filter(>=(floor_at), [floor_at, -0.5, 0.0, 0.5, 1.0])))
    ax = CM.Axis(fig[1, 1]; xlabel = "skill", title = "Published against calibrated constants",
                 yticks = (1:n, [r.label for r in pairs_]), xticks = ticks, ygridvisible = false)
    CM.vlines!(ax, [0.0]; color = (INK_MUTED, 0.35), linewidth = 1)
    xp = [max(r.published, floor_at) for r in pairs_]
    xc = [max(r.calibrated, floor_at) for r in pairs_]
    for (i, r) in enumerate(pairs_)
        CM.lines!(ax, [xp[i], xc[i]], [i, i]; color = (INK_MUTED, 0.45), linewidth = 2)
        off = min(r.published, r.calibrated) < floor_at
        off && CM.text!(ax, floor_at, i; text = "  $(round(min(r.published, r.calibrated); digits = 1))",
                        color = INK_MUTED, fontsize = 8, align = (:left, :bottom))
        v = get(verdicts, r.closure, nothing)
        # the verdict is named as text, right-aligned inside the axis so it is never clipped
        v === nothing || CM.text!(ax, top + 0.44 * span, i; text = String(v), color = INK_MUTED,
                                  fontsize = 9, align = (:right, :center))
    end
    # each dot's own value decides whether it is off-scale, and the calibrated dot is drawn smaller so
    # both remain visible where they coincide, which is every closure that has no constant to fit
    p1 = CM.scatter!(ax, xp, 1:n; color = SERIES[1], markersize = 11,
                     marker = [r.published >= floor_at ? :circle : :ltriangle for r in pairs_],
                     ring()...)
    p2 = CM.scatter!(ax, xc, 1:n; color = SERIES[2], markersize = 6,
                     marker = [r.calibrated >= floor_at ? :circle : :ltriangle for r in pairs_])
    CM.xlims!(ax, floor_at - 0.03 * span, top + 0.46 * span)
    CM.Legend(fig[1, 2], [p1, p2], ["published", "calibrated"]; framevisible = false, labelsize = 10)
    CM.save(out, fig)
    return out
end

"""
    skill_profiles(pred, out; target, mode, nbands = 8) -> String

Truth and prediction against height, as a band between the quartiles with the median drawn, one panel
per closure with the truth envelope repeated in each.

Read as an ensemble statement: a closure whose median lies on the truth can still be wrong in every
individual window, which is what the band is there to show.

One closure per panel rather than three: two translucent fills already read as a third colour, so
several bands on one axis merge into a single mass no matter which hues they carry. Each panel
therefore compares one closure against the truth over the rows that closure was scored on.
"""
function skill_profiles(pred::DataFrames.DataFrame, out::AbstractString;
                        target::Symbol = :cloud_fraction, mode::Symbol = :published,
                        nbands::Int = 8)
    apply_theme!()
    _require(pred, (:target, :status, :observed, :predicted, :mode, :closure, :z), "skill_profiles")
    df = _scored(pred, target)
    df = df[(df.mode .=== mode) .& [z !== missing for z in df.z], :]
    DataFrames.nrow(df) > 0 || throw(ArgumentError(
        "skill_profiles: no scored prediction with a height coordinate for :$target at mode :$mode"))
    zs = sort(unique(_present(df.z)))
    isempty(zs) && throw(ArgumentError(
        "skill_profiles: the table carries no vertical coordinate to profile against"))
    # one band per distinct level when there are few: banding a handful of values into more bands than
    # there are values leaves an empty axis, which autoscales to an unrelated range
    edges = length(zs) <= nbands ? zs :
            collect(range(minimum(zs), maximum(zs); length = nbands + 1))

    function _profile(sub, col)
        zc, med, lo, hi = Float64[], Float64[], Float64[], Float64[]
        for b in 1:max(length(edges) - 1, 1)
            zlo, zhi = length(zs) <= nbands ? (edges[b], edges[b]) : (edges[b], edges[b + 1])
            sel = [z !== missing && (length(zs) <= nbands ? z == zlo : zlo <= z <= zhi)
                   for z in sub.z]
            vals = _present(sub[sel, col])
            length(vals) >= 3 || continue
            push!(zc, (zlo + zhi) / 2)
            push!(med, Statistics.median(vals))
            push!(lo, Statistics.quantile(vals, 0.25))
            push!(hi, Statistics.quantile(vals, 0.75))
        end
        return (zc, med, lo, hi)
    end

    closures = sort(unique(df.closure))
    fig = CM.Figure(size = (250 * length(closures) + 170, 380))
    axes_ = CM.Axis[]
    for (k, c) in enumerate(closures)
        sub = df[df.closure .=== c, :]
        ax = CM.Axis(fig[1, k]; xlabel = String(target), ylabel = k == 1 ? "z  (m)" : "",
                     title = String(c))
        k > 1 && (ax.yticklabelsvisible = false)
        push!(axes_, ax)
        zt, mt, lt, ht = _profile(sub, :observed)
        if !isempty(zt)
            CM.band!(ax, zt, lt, ht; color = (INK_MUTED, 0.14), direction = :y)
            CM.lines!(ax, mt, zt; color = INK_MUTED, linewidth = 2, linestyle = (:dash, :dense))
        end
        zc, med, lo, hi = _profile(sub, :predicted)
        isempty(zc) && continue
        CM.band!(ax, zc, lo, hi; color = (SERIES[1], 0.18), direction = :y)
        CM.lines!(ax, med, zc; color = SERIES[1], linewidth = 2)
    end
    length(axes_) > 1 && CM.linkaxes!(axes_...)
    elems = [CM.LineElement(color = INK_MUTED, linewidth = 2, linestyle = (:dash, :dense)),
             CM.LineElement(color = SERIES[1], linewidth = 2)]
    CM.Legend(fig[1, length(closures) + 1], elems, ["truth", "closure"];
              framevisible = false, labelsize = 10)
    CM.Label(fig[0, 1:(length(closures) + 1)],
             "Profiles of $(target) — median and interquartile range";
             fontsize = 13, halign = :left, padding = (2, 0, 4, 0))
    CM.save(out, fig)
    return out
end

"""
    elasticity_tornado(sens, out; delta = 0.2) -> String

How far the skill moves when each constant moves by `delta`, as two-sided bars from zero.

This is the figure decision 13 asks for. A constant whose bars are short had the right value and, more
importantly, the closure did not depend on getting it exactly right; a long bar means the reported
skill was a property of that number rather than of the closure.
"""
function elasticity_tornado(sens::DataFrames.DataFrame, out::AbstractString; delta::Real = 0.2)
    apply_theme!()
    _require(sens, (:dskill, :delta, :closure, :parameter), "elasticity_tornado")
    sel = [r.dskill !== missing && isfinite(r.dskill) && abs(r.delta) ≈ delta
           for r in DataFrames.eachrow(sens)]
    df = sens[sel, :]
    DataFrames.nrow(df) > 0 ||
        throw(ArgumentError("elasticity_tornado: no admissible perturbation at delta = $delta"))

    labels = unique(["$(r.closure) · $(r.parameter)" for r in DataFrames.eachrow(df)])
    order = sortperm([maximum(abs(r.dskill) for r in DataFrames.eachrow(df)
                              if "$(r.closure) · $(r.parameter)" == l) for l in labels])
    labels = labels[order]
    n = length(labels)

    fig = CM.Figure(size = (620, 30 * n + 170))
    ax = CM.Axis(fig[1, 1]; xlabel = "change in skill", yticks = (1:n, labels),
                 ygridvisible = false,
                 title = "Skill response to a $(round(Int, 100 * delta))% move in each constant")
    CM.vlines!(ax, [0.0]; color = (INK_MUTED, 0.5), linewidth = 1)
    for (si, sgn) in enumerate((-1, 1))
        xs, ys = Float64[], Float64[]
        for (i, l) in enumerate(labels)
            for r in DataFrames.eachrow(df)
                "$(r.closure) · $(r.parameter)" == l || continue
                sign(r.delta) == sgn || continue
                push!(xs, r.dskill)
                push!(ys, i + (si == 1 ? -0.18 : 0.18))
            end
        end
        isempty(xs) && continue
        CM.barplot!(ax, ys, xs; direction = :x, width = 0.32, color = SERIES[si],
                    gap = 0, strokecolor = SURFACE, strokewidth = 1)
    end
    CM.Legend(fig[1, 2],
              [CM.PolyElement(color = SERIES[1]), CM.PolyElement(color = SERIES[2])],
              ["−$(round(Int, 100 * delta))%", "+$(round(Int, 100 * delta))%"];
              framevisible = false, labelsize = 10)
    CM.save(out, fig)
    return out
end

"""
    parameter_displacement(params, out) -> String

How far each fitted constant moved from its published value, on a log-ratio axis, with the closure's
own admissible bounds drawn behind it.

A constant that had to travel to the edge of its published domain to earn its skill is telling a
different story from one that barely moved, and the bounds are drawn so the two cannot be confused.
"""
function parameter_displacement(params::DataFrames.DataFrame, out::AbstractString)
    apply_theme!()
    _require(params, (:mode, :log_ratio, :closure, :parameter, :published_value, :lo, :hi),
             "parameter_displacement")
    df = params[(params.mode .=== :calibrated) .&
                [r !== missing for r in params.log_ratio], :]
    DataFrames.nrow(df) > 0 || throw(ArgumentError(
        "parameter_displacement: no calibrated constant has a log-ratio, so none is positive at " *
        "both its fitted and its published value"))

    labels = ["$(r.closure) · $(r.parameter)" for r in DataFrames.eachrow(df)]
    n = length(labels)
    # the axis is set by the displacements, not by the bounds: one constant admissible over nine orders
    # of magnitude would otherwise squash every actual move onto the zero line
    lr = collect(df.log_ratio)
    pad = max(0.35, 0.15 * (maximum(lr) - minimum(lr)))
    xlo, xhi = min(minimum(lr) - pad, -0.2), max(maximum(lr) + pad, 0.2)

    fig = CM.Figure(size = (700, 30 * n + 180))
    ax = CM.Axis(fig[1, 1]; xlabel = "log(fitted / published)", yticks = (1:n, labels),
                 ygridvisible = false, title = "Displacement of each fitted constant")
    CM.vlines!(ax, [0.0]; color = (INK_MUTED, 0.5), linewidth = 1)
    for (i, r) in enumerate(DataFrames.eachrow(df))
        pv = r.published_value
        (pv > 0 && r.lo > 0) || continue
        # clipped to the axis, so a bound reaching past the edge reads as continuing beyond it
        CM.lines!(ax, [clamp(log(r.lo / pv), xlo, xhi), clamp(log(r.hi / pv), xlo, xhi)], [i, i];
                  color = (INK_MUTED, 0.3), linewidth = 6)
    end
    CM.scatter!(ax, lr, 1:n; color = SERIES[1], markersize = 9, ring()...)
    CM.xlims!(ax, xlo, xhi)
    CM.Label(fig[2, 1], "bar: the closure's own admissible range, clipped to the axis";
             fontsize = 9, color = INK_MUTED, halign = :left)
    CM.save(out, fig)
    return out
end

end # module
