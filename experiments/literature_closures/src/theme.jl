"""
Figure styling.

The categorical hues and their order come from a palette validated for colour-vision deficiency; the
order is the safety mechanism, not a preference. Scatter and other all-pairs forms are capped at the
first three slots, which are the ones that clear the separation floors with every pair on screen at
once — past three, facet instead of reaching for a fourth hue.

`SERIES[3]` sits below a 3:1 contrast ratio on this surface, so any figure using it carries visible
direct labels rather than relying on the legend alone.
"""
module Theme

using CairoMakie: CairoMakie as CM

export SERIES, SEQUENTIAL, SEQUENTIAL_NEUTRAL, DIVERGING, SURFACE, INK, INK_MUTED,
    apply_theme!, series_label!, ring, VERDICT_COLOUR

"Categorical hues, in the validated order. All-pairs forms use at most the first three."
const SERIES = ("#2a78d6", "#eb6834", "#1baf7a")

"Single-hue ramp for continuous magnitude, light to dark. Never a rainbow."
const SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

"""
Diverging pair for a signed quantity: two poles that read as opposite, with a neutral grey midpoint so
zero reads as "no departure". Never a hue at the midpoint.
"""
const DIVERGING = ["#0d366b", "#256abf", "#6da7ec", "#cde2fb", "#f0efec",
                   "#f8c9c8", "#ef8a89", "#d13c3b", "#8f1f1e"]

"Neutral sequential ramp, for a filled surface carrying [`DIVERGING`](@ref) marks: sharing a hue with
the overlay makes the dark end of each indistinguishable from the other."
const SEQUENTIAL_NEUTRAL = ["#f4f3f0", "#dcdbd7", "#c3c2bd", "#a9a8a2", "#8e8d87",
                            "#73726d", "#585754"]

const SURFACE = "#fcfcfb"
const INK = "#0b0b0b"
const INK_MUTED = "#52514e"

"""
Status colours for the verdict, kept out of [`SERIES`](@ref) so a state is never mistaken for a series.
Every use carries the verdict's name as text beside it, never the colour alone.
"""
const VERDICT_COLOUR = Dict(:structurally_sound => "#1baf7a",
                            :parametric_artefact => "#e0a018",
                            :structural_failure => "#d13c3b",
                            :underdetermined => "#7a6fb0",
                            :inconclusive => "#a9a8a2")

"A 2px surface ring, for markers that overlap each other."
ring() = (strokecolor = SURFACE, strokewidth = 2)

"""
    apply_theme!()

Thin marks, hairline solid grid and axes one shade off the surface, generous padding. Gridlines are
solid: dashing them reads as a threshold when it is only a grid.
"""
function apply_theme!()
    CM.set_theme!(CM.Theme(
        backgroundcolor = SURFACE,
        fontsize = 11,
        figure_padding = 14,
        Axis = (
            backgroundcolor = SURFACE,
            xgridcolor = ("#0b0b0b", 0.07), ygridcolor = ("#0b0b0b", 0.07),
            xgridwidth = 0.8, ygridwidth = 0.8,
            xgridstyle = :solid, ygridstyle = :solid,
            leftspinecolor = ("#0b0b0b", 0.25), bottomspinecolor = ("#0b0b0b", 0.25),
            topspinevisible = false, rightspinevisible = false,
            xtickcolor = ("#0b0b0b", 0.25), ytickcolor = ("#0b0b0b", 0.25),
            xticklabelcolor = INK_MUTED, yticklabelcolor = INK_MUTED,
            xlabelcolor = INK, ylabelcolor = INK,
            titlecolor = INK, titlealign = :left, titlesize = 12,
        ),
        Legend = (framevisible = false, labelcolor = INK, labelsize = 10, padding = (4, 4, 4, 4)),
        Lines = (linewidth = 2,),
        Scatter = (markersize = 8,),
    ))
    return nothing
end

"""
    series_label!(ax, x, y, text, colour)

A direct label at the end of a series, in muted ink rather than the series colour: text wears text
tokens, and the coloured mark beside it carries the identity.
"""
function series_label!(ax, x, y, text, colour)
    CM.scatter!(ax, [x], [y]; color = colour, markersize = 8, ring()...)
    CM.text!(ax, x, y; text = " " * text, color = INK_MUTED, fontsize = 10,
             align = (:left, :center))
    return nothing
end

end # module
