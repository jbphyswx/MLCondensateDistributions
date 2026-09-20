"""
The closures this experiment evaluates, each with the constants its paper states, what it predicts,
and which undecided constants block it.

An entry's `published` instance is the closure at its paper's own values. Those live in the closure
type's defaults, so a value retyped here as a literal would disagree with the type and the tests catch
it.
"""
module Catalog

using MLCondensateDistributions: MLCondensateDistributions as MLCD

const Cl = MLCD.Closures

export Entry, CATALOG, entries, entry, targets_of, published, blocked_by

"""
    Entry(; id, published, citation, targets, needs = (), note = "")

One closure as this experiment evaluates it.

`targets` names the quantities it predicts that a stored row can also supply, so a skill number exists
for each. `needs` names [`Substitutions`](@ref) keys that must be decided before it can run at all.
"""
struct Entry{C<:Cl.AbstractClosure,NT,NN}
    id::Symbol
    published::C
    citation::String
    targets::NTuple{NT,Symbol}
    needs::NTuple{NN,Symbol}
    note::String
    function Entry(; id, published::C, citation, targets::NTuple{NT,Symbol},
                   needs::NTuple{NN,Symbol} = (), note = "") where {C,NT,NN}
        NT >= 1 || throw(ArgumentError("entry :$id predicts nothing, so no skill can be formed"))
        return new{C,NT,NN}(Symbol(id), published, String(citation), targets, needs, String(note))
    end
end

published(e::Entry) = e.published
targets_of(e::Entry) = e.targets

"""
The catalogue.

`ramp_swirllm` is this dataset's own phase split rather than a prediction of it, so where SwirlLM's
`ql` and `qi` are the truth being plotted that entry reproduces the truth by construction and is
reported as the data's own curve.
"""
const CATALOG = (
    Entry(id = :sd77, published = Cl.SommeriaDeardorff(),
          citation = "Sommeria and Deardorff, J. Atmos. Sci. 34, 344-355 (1977); Mellor, ibid. 356-358",
          targets = (:cloud_fraction, :ql),
          needs = (:saturation_formulation, :latent_heats, :exner_reference_pressure,
                   :beta_convention, :cloud_fraction_truth)),

    Entry(id = :dg_larson, published = Cl.Larson2001(),
          citation = "Larson, Golaz and Cotton (2001a), Eqs. 22-24",
          targets = (:cloud_fraction, :ql),
          needs = (:saturation_formulation, :latent_heats, :exner_reference_pressure,
                   :beta_convention, :cloud_fraction_truth)),

    Entry(id = :dg_naumann, published = Cl.Naumann2013(),
          citation = "Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eqs. 2-9",
          targets = (:cloud_fraction, :ql),
          needs = (:saturation_formulation, :latent_heats, :exner_reference_pressure,
                   :beta_convention, :cloud_fraction_truth)),

    Entry(id = :flux_cb95, published = Cl.CuijpersBechtoldFlux(),
          citation = "Cuijpers and Bechtold, J. Atmos. Sci. 52, 2486-2490 (1995)",
          targets = (:flux_wql,),
          needs = (:saturation_formulation, :latent_heats, :exner_reference_pressure,
                   :beta_convention),
          note = "truth is the reduced covariance of ql with w, so m2_ql_w must be requested"),

    Entry(id = :flux_naumann, published = Cl.NaumannFlux(),
          citation = "Naumann, Seifert and Mellado (2013), Eqs. 10 and 11",
          targets = (:flux_wql,),
          needs = (:saturation_formulation, :latent_heats, :exner_reference_pressure,
                   :beta_convention),
          note = "truth is the reduced covariance of ql with w, so m2_ql_w must be requested"),

    Entry(id = :adg1, published = Cl.ADG1(),
          citation = "Golaz, Larson and Cotton, J. Atmos. Sci. 59, 3540-3551 (2002), Eqs. 2a, 3-7, 22",
          targets = (:tke,),
          needs = (:socrates_moment_convention,),
          note = "evaluate returns the mixture parameters, not a cloud fraction: getting one means " *
                 "integrating the induced deficit mixture, which is not implemented. The comparable " *
                 "quantity today is its e = (3/2) w'^2 assumption against the row's own tke"),

    Entry(id = :ramp_lmdz, published = Cl.lmdz_ramp(),
          citation = "Madeleine et al. (2020), as reported by Vignon et al., ACP 26, 1847-1865 (2026)",
          targets = (:liquid_fraction,)),

    Entry(id = :korolev_field, published = Cl.KorolevFieldActivation(),
          citation = "Korolev and Field, J. Atmos. Sci. 65, 66-86 (2008); Korolev and Mazin (2003)",
          targets = (:activated_fraction,),
          needs = (:b_i_star, :ice_radius_moment, :activated_fraction_truth, :latent_heats),
          note = "a per-parcel criterion, so over a reduced row the comparable quantity is the " *
                 "fraction of the window's own w distribution exceeding the threshold velocity"),

    Entry(id = :field_furtado, published = Cl.FieldFurtado(),
          citation = "Field et al., QJRMS 140, 870-880 (2014); Furtado et al. (2016); " *
                     "Raillard et al. (2025) via Vignon et al., ACP 26, 1847-1865 (2026)",
          targets = (:liquid_fraction, :ql),
          needs = (:C0, :gamma_tau_d, :ice_radius_moment, :latent_heats, :fall_speed,
                   :ice_capacitance, :ice_species_for_tau_p, :dissipation_route)),

    Entry(id = :field_furtado_hom, published = Cl.FieldFurtado(homogenisation = true),
          citation = "Furtado et al. (2016) homogenisation term, Vignon et al. Eqs. 15-18",
          targets = (:liquid_fraction, :ql),
          needs = (:C0, :gamma_tau_d, :ice_radius_moment, :latent_heats, :fall_speed,
                   :ice_capacitance, :ice_species_for_tau_p, :dissipation_route,
                   :homogenisation_environment)),
)

"Every entry, in catalogue order."
entries() = CATALOG

"""
    entry(id::Symbol) -> Entry
"""
function entry(id::Symbol)
    i = findfirst(e -> e.id === id, CATALOG)
    i === nothing && throw(ArgumentError(
        "no closure :$id in the catalogue; it holds $(join((e.id for e in CATALOG), ", "))"))
    return CATALOG[i]
end

"""
    blocked_by(unresolved_keys) -> Vector{Symbol}

The ids that cannot run because one of `unresolved_keys` is undecided.
"""
blocked_by(unresolved_keys) =
    [e.id for e in CATALOG if any(n -> n in unresolved_keys, e.needs)]

end # module
