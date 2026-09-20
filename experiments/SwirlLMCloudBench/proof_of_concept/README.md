# Proof of concept — SwirlLM

Generates tabular block statistics from one Swirl-LM case, stores them, and plots them against the
reference parameterisations. No training.

## Running

```bash
julia --project=. run.jl --bounded              # one case, a couple of timesteps, over the network
julia --project=. run.jl --mirror /path         # read a local mirror instead
julia --project=. run.jl                        # every timestep of the configured case
```

`config.toml` holds the depot root, the case, and the reduction request. `MLCD_DATA_ROOT` overrides the
depot root.

To exercise the whole chain without the network, generate a mirror first:

```julia
include("test/make_mirror.jl"); MakeMirror.build!("/tmp/mirror")
```

## What it does

1. Screens each timestep on total condensate alone and skips the cloud-free ones, reading nothing else.
2. Reads only the vertical span that holds cloud, widened by one level either side.
3. Derives the saturation deficit per grid point, so its third moment is a single-field moment the
   reduction engine can request.
4. Reduces to block statistics over several horizontal scales in one planned pass, for all samples and
   for cloudy samples.
5. Stores the table with its provenance, then evaluates the closures and plots.

## Figures

| file | what it shows |
|---|---|
| `figures/variance_vs_scale.png` | variance against averaging scale, per height, normalised by its coarsest-scale value |
| `figures/closure_scatter.png` | truth against each closure, coloured by the normalised saturation deficit |
| `figures/one_to_one.png` | binned median and interquartile range, beside the residual |
| `figures/skew_q1_plane.png` | closure cloud fraction over the plane it is a function of, truth overlaid as a signed residual |

## Reading them

**These are ensemble reference curves.** A closure whose binned median lands on the diagonal can still
be wrong on every individual window, which is what the interquartile band is for. The literature
schemes are also known to interact badly with sedimentation, so treat a single cloud as uninformative.

**Variance is normalised.** Plotting `var(qt)` in `(kg/kg)²` beside `var(w)` in `(m/s)²` on one axis
would make their ratio an artefact of the units. Each curve is divided by its own coarsest-scale value,
so the axis is dimensionless and reads as the fraction of total variance a box of that size contains.

**The two double-Gaussian variants coincide** to within line width at low skewness, so the orange
series sits underneath the green. That is a property of the two width closures agreeing there, not a
missing line; the residual panel is where they separate.

**Swirl-LM's own phase split is a parameterisation.** Total condensate is apportioned by a linear ramp
between 233.0 K and 273.15 K, so where `ql` and `qi` are the truth being plotted, that ramp is part of
the data. `Closures.TemperatureRamp(:swirllm)` reproduces it.

**The mixed-phase closures cannot run on this source.** They need an ice size distribution for the
phase relaxation time, and Swirl-LM carries none. MOSAiC-AYiL does.

## Status

Run on the real store: site 10, month 1, `amip`, two timesteps, **110 s wall**, **22,428 rows** over 6
horizontal scales and 9 vertical levels. The grid comes back as `(480, 124, 124, 73)` with Δz ≈ 12.53 m
and Δx = Δy ≈ 48.78 m, and the cloud screen kept 288 and 296 of 480 levels for the two timesteps.

Ranges from that run: cloud fraction 0 → 1, `Q1` −14.4 → 5.9, skewness of the deficit −3.7 → 16.2,
temperature 272.7 → 293.2 K, pressure 64.0 → 93.1 kPa.

The figures in `figures/` are from that run. `test/make_mirror.jl` builds a synthetic local store for
exercising the chain without the network.

## Two things the figures deliberately leave out

**Scales with too few window positions.** Tiling truncates, so a window approaching the domain size fits
once: the six requested scales give 961, 225, 49, 9, 1 and 1 positions. A single-position variance is
one sample from one sub-region, and plotting it produced a spurious kink where variance appeared to
*fall* with averaging scale. `variance_vs_scale` draws only scales with at least `min_windows`
positions, while still normalising by the largest scale, which is the best estimate of the total.

**The mixed-phase closures.** They need an ice size distribution for the phase relaxation time. Swirl-LM
carries none, so they cannot be evaluated here at all; MOSAiC-AYiL can.
