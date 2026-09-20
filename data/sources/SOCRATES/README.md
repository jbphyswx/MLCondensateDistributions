# SOCRATES — SAM large-eddy simulation profile output

Southern Ocean mixed-phase cases. A table source: every statistic is a horizontal domain mean, served
through `read_table` and `supplied_quantities`, contributing rows at the single averaging scale it was
computed at.

Data lives in `SOCRATESSingleColumnForcings.jl`:


11 files over 6 flights × 2 forcings; RF11 is ERA5-only. 492 variables each, shaped `(z)`, `(time)` or
`(time, z)`. `z` is 320 levels for RF01/09/10/11 and 192 for RF12/13; `time` is 144, 165 or 168 records.
Case key: `(flight, forcing)`.

- `caseid = "128x128_100m_10s_rad10_vg_M2005_aj"` — 128² cells at 100 m, a 12.8 km domain, 10 s
  timestep, Morrison two-moment microphysics.
- `time` is in days. `missing_value = -9999`.

## Contracts

**Units.** `PRES` is mb. `QT`, `QV`, `QCL`, `QCI`, `QN` are g/kg. `NI`, `NS`, `NR`, `NG` are #/cm³,
against a core vocabulary that declares `ni` in `kg-1`, so the adapter converts through `RHO` and
asserts the result.

**`TL` is liquid water static energy in K.** `TL2` and `TQ` are therefore moments of `h_l`, and reach
the core's `thetali` moments through a division by the Exner function: `⟨θ_l'θ_l'⟩ = TL2/Π²`,
`⟨q_t'θ_l'⟩ = TQ/Π`, valid because `gz/c_p` is constant at a level. `TQ:units = "K2"` is mislabelled; it
is K·(g/kg).

**The only third moment present is `W3`.** `supplied_quantities` therefore omits `Moment(:s,:s,:s)`,
`Moment(:qt,:qt,:qt)` and `Moment(:thetali,:thetali,:thetali)`, and any closure requiring the
saturation-deficit skewness reports as unevaluable here. A substituted surrogate carries
`origin = :substituted` in the parameter ledger.

**`LAMI` is the gamma slope of the ice size distribution**, `D = 1/(2·LAMI)`; its unit string
`"?/kg/day"` is wrong, the quantity is m⁻¹. Ice effective radius is `QI/QIOEFFR`.

**`TAUQI` is an approximate optical depth.** The phase relaxation time is built from `NI`, `LAMI` and
the Morrison constants.

**Dissipation is published as two quantities** split at the 100 m filter: `DISSIP` ("Resolved") and
`DISSIPS` ("SGS"), both m²/s³, with `TKE` and `TKES` on the same split. Which term of SAM's TKE budget
each one is remains to be verified against SAM's source, and every ε carries its route and filter scale.

**Cloud fraction is `CLD`**, on SAM's own definition. Cloud-conditional means are already reduced
(`QTCLD`, `TLCLD`, `WCLD`, `QNCLD`, `QICLD`, `NICLD`, …) and map onto `mean_*__cloud`.

**The available geometry is `(time, z)`.** The other SOCRATES data on this machine is 1 Hz aircraft
in-situ time series along a flight track.
