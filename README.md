# Heat partition and the limits of current compensation in sliding-pressure Joule-heated wire deposition

Numerical data and stand-alone analysis code. The model follows a non-rotating copper electrode moving over Ti–6Al–4V wire and plate. This record is designed for reanalysis of the discrete results. It contains no photographs, machine logs, solver licences, restart files or fitted process settings.

## Reproduce the main comparisons

The output headed **Projection** follows the 15 interior axial segments over the full 3.2 µm width. A joint facet counts if its projected area intersects the upper electrical band or the whole upper bearing surface. At each facet the paired reading takes the minimum of the wire, common face and plate. The hottest reading takes their maximum. These bounds test the spatial sampling in Section 4.3. The original central window is unchanged.

**Ordering** compares the extreme temperatures of R and P at each shared travel after their conducting sites have first differed at both step sizes. Each comparison uses the minimum over **both steps and both gauge thicknesses** for R and the maximum for P. **Peak** instead follows stationary material strips and compares their maxima over the pass (all) and during full coverage by the narrow upper electrical band (under). The peaks use the first layer only. The entries for 15 strips refer to complete passages of interior material. The 36-strip set includes early and late positions with truncated observation intervals. These are sensitivity comparisons on the same paths, not samples for statistical inference.

Keep the folders together. The nine analysis scripts require a Python interpreter with NumPy. They use only local files and write their results to standard output. The reference environments were Python 3.12.16 with NumPy 2.3.5 and Python 3.13.15 with NumPy 2.5.4.

```sh
python3 -B recompute.py
python3 -B reconstruct.py
python3 -B history.py
python3 -B spreading.py
python3 -B exchange.py
python3 -B robustness.py
python3 -B radius.py
python3 -B spatial.py
python3 -B separation.py
```

Use ordinary Python, with assertions enabled. The first calculation checks the manifest and the primary records, replays the two-reference current estimates and follows fixed material locations through the contact footprints. It recomputes regions, temperatures, electrical losses and finite-resistance bounds. The second integrates the fixed-band liquid fronts using the native definition and two spatial reconstructions. It also checks the moving-volume balance. The third follows material sites and computes the retention times that reproduce the archived electrical masks. It reports the first departure when the activation temperature is raised to the liquidus. The fourth uses a prescribed-flux half-space to check the localisation of plate heating. Its default output is an eleven-row table. Allow about a minute on a recent desktop for this calculation. The fifth reconstructs signed heat transfer at the lower contact independently from the conductivity law and the two adjoining temperatures. It separates this contribution from local Joule heat and tests the sensitivity of contact heat transfer to the conductivity data near the solid-state transformation. The sixth bounds the effect of changing the hot-solid alloy resistivity and the two electrical contact resistances simultaneously at the last electrical update. It also compares terminal voltages for the two contact assumptions at all 49 common positions. No program runs a field solver.

| Question | One comparison to check | Files in addition to cases.csv and timeseries.csv |
|---|---|---|
| Do the component tests reproduce the references? | Recompute the plate reaction and approach differences, series conductors, transient heat flow into copper and adiabatic enthalpy changes. | tables/preload.csv, tables/test_*.csv, input/constants.json and the input property tables |
| Which body takes the extra heat when a contact shortens? | In each pair read the change from wide to narrow at equal current. Use the first-step unit-current powers for the cold comparison. | tables/partition.csv, tables/shape_reference.csv |
| Can cold resistance select a cap? | Derive the two templates only from a10 and b18. Re-evaluate all candidates at 49 common travel locations. Compare actual caps and early stops. | tables/prediction.csv, tables/candidates.csv, tables/decision_limits.csv, tables/coverage.csv |
| Does an increase in area imply that there is more liquid inside the plate? | Compare the compensated long band with the original short band in WS 1 and WS 2. Keep the fixed electrical mask separate from the evolving masks. | tables/recovery.csv, tables/WS2_evidence.csv, fields/front_*.npz, tables/retrace_comparisons.csv |
| Does keeping a cooled site connected change the joint temperature? | Hold length, speed, cap and discretisation fixed. Subtract R from P for both X and Y. A negative result is a cooler joint in P. The labels in Fig. 12 use R minus P to show the temperature drop as a positive number. Repeat at the smaller step. | fields/geometry.npz, fields/*800*.npz, tables/normal.csv, tables/plate_work.csv |
| Does the conductivity peak control the heat entering the plate? | Compare the tabulation with a linear interpolation between 1051 and 1430 K, leaving cell temperatures unchanged. | exchange.py, input/etKS.csv, fields/geometry.npz and temperature histories in fields/ |
| How does solid softening enter the interpretation? | Pair the accepted fixed-load calculations by site and load. Use the moduli in Table E.1 to check the WS areas at two scaled loads. Compare the temperature range covered by the microcontacts with the temperatures actually traversed by current. | tables/micro_solid.csv, tables/micro_invalid.csv, tables/micro_matched.csv, tables/micro_exposure.csv |
| Does the temperature ordering depend on a threshold? | Recompute the minima from gauge_K and the interfacial fields. Locate different conducting masks from the active current path. Compare the two step sizes over their shared travel and then follow the fixed strips. | fields/geometry.npz, fields/*800*.npz, timeseries.csv |
| How much diversion must occur before the original band receives less current? | Use the two caps on Y, the current outside its nominal band, and the finite-resistance bounds at the same temperature field. | tables/subtraction.csv, tables/cell_scales.csv, tables/cut.csv, tables/cut_terminal.csv |
| Can a different hot-solid resistivity obscure the current diversion? | Join consecutive WS fields by material cell. Compare the estimates using a current cut alone and the added constraints from charge continuity in the plate. | [Derivation and values](CURRENT_BOUND.md), robustness.py, tables/cut.csv, tables/cell_scales.csv, fields/geometry.npz, fields/L*Y800P.npz |
| Is there a terminal voltage difference when the two histories are compared at the same current? | Use the minimum lower voltage for R and the maximum upper voltage for P over both step sizes. An overlap leaves the result undecided. | [Voltage bounds](CURRENT_BOUND.md), robustness.py, tables/cut.csv, timeseries.csv |
| Was a piece of material hot while the upper band passed? | Track 36 fixed strips from the first heating step, then repeat on the 15 fully interior strips. | tables/bearing_counts.csv, tables/internal_counts.csv, tables/timing.csv |
| How does raising the cap change the maximum at a given site? | Hold Y fixed at the original step. Compare the same 15 interior strips over the record, while fully under the 37.5 µm band and while inside the central 18.75 µm. Take the maximum on each strip before averaging. | recompute.py, fields/*Y800*.npz, fields/geometry.npz |
| How long must cooled sites remain conductive to reproduce the retained paths? | Replay each footprint at a step using only earlier temperatures. | history.py, fields/index.csv, fields/geometry.npz |
| Does the small change in heat conducted into the plate hide a reversal under the nominal band? | Accumulate positive and negative contributions before differencing. Compare the change in local Joule heating with all the heat conducted into this volume. | `exchange.py` |
| Is spreading alone sufficient for the loss of local Joule heat with the saved normal currents? | Keep the archived fluxes, compare local and whole half-space dissipation without the plate grid or the temperature dependence of resistivity. | spreading.py, fields/*800*.npz, tables/plate_work.csv |

## Which histories to compare

* `cases.csv` includes the native source identifier, scope, prescribed band lengths, mesh, current schedule and actual stopping point. The 35 counted paths supplied 2622 electrical and thermal updates. Of these, 30 ended at 93.75 µm, three at the upper-wire criterion and two at a protection limit. The additional 68-update `ax_drop` is a partial record used for the field illustration. It has no imputed endpoint.
* `cNAm` and `cNBm` are rising-current tests on A and B. `cHBm` insulates the rim of the upper thermal contact on B. The initial band lengths are 56.25 µm for A, 112.5 µm for B, 65.625 µm for X and 103.125 µm for Y. The upper electrical length is 37.5 µm except in the wider and narrower tests. The electrode is held for 1 ms before translation. The rising histories use 25 µs updates. Other histories ramp to a cap over 4.6875 µm of travel. For drop, 10.8 A falls to 9 A from 31.25 to 34.375 µm. For lo, the cap stays at 9 A.
* `a10`, `b10`, `b18` test A at 10.8 A, B at the same cap and B at 18 A. WS 2 uses X800L, Y800L and Y800P, in that order. X and Y identify lower bands, 800 or 1200 the speed in mm/min, the **suffix** L the speed-based cap and P the forecast cap. The upper-band transfer tests retain the original cap (same) or select it again (pick). Predictions alone in the candidate table are not additional field calculations.
* `ax_` halves the axial cell length. `dz_` also subdivides plate layers. The fixed-band reference on that mesh is F. With the depth mesh, the **prefix** R requires a hot footprint at the preceding step, L denotes the persistent rule P in the article, and an appended h halves the integration step. P keeps previously activated locations while they remain in the loaded footprint. Both rules retain the nominal band. `U_Y800L` used the persistent rule at the lower cap. It never activated a further path and serves as a common low-current reference at the original step. No corresponding half-step low-cap run was made.
* Base travel spacing is 1.5625 µm, half spacing 0.78125 µm. The 49 common right endpoints are 18.75 to 93.75 µm inclusive. Local work integrates the **48 intervals** between them or the corresponding 96 intervals on the half step. Counts at individual endpoints, total travel satisfying the thermal criterion and material-strip counts answer different questions. Adjacent positions, substeps and strips share a history.

## Interpretation

On the original step the higher Y cap increases the final central temperature in F by about 605 K but decreases it in P by about 316 K. This contrast has a single low-cap reference. At the same high cap, P ends about 551 K below R on Y and 479 K below R on the half step. The signs of these two contrasts concern the prescribed models. No measurement of the actual hot contact was available to select a rule.

F and P give 44 different binary labels on the same 49 Y positions under the same cold selection inputs. Any deterministic sequence of decisions from those inputs incurs at least 22 errors on one of the two model paths. These counts are a conditional ambiguity result. They are not a defect rate.

The measurements in these files are computational. The criterion concerns simultaneous local temperatures in a short start-up interval. It does not measure bond strength, deposited geometry, a validated machine current, or an arc. The reconstructed values check how a spatial diagnostic depends on its definition. They cannot replace an independent spatial or experimental validation of the evolving electrical path.

See [the data dictionary](DICTIONARY.md) for units, signs, file layout and limits of reproduction.


## Electrode radius in Section 4.4

The six stationary starts are separate from the moving cases in cases.csv. Run python radius.py in this directory. Under input/, radius_cold1 and radius_cold2 give the two independent elastic meshes at 0.60 N. The radius_g and radius_ax files give the original and axially refined thermal grids. The suffix is the roller radius in mm. The 6 mm starts repeat the first ten updates of the A reference on each grid. Each start uses the same 300 K initial temperature, A bands and current ramp to 4.922 A in 1 ms. The arc mesh, electrode terminal and indentation follow the radius. Axial band lengths remain 37.5 µm above and 56.25 µm below. The intersection of the compressed footprints on both mechanical meshes limits the transverse width. A_RW and Ae_RW denote the projected thermal and electrical areas. The summary reports full-body energies in µJ, including net heat into the copper and plate measured separately from their Joule heating. This comparison stops before sliding.

## Resolution check on Y

The two additional paths in [spatial](spatial/README.md) bring the count to 37 (2762 updates). Run `python spatial.py` for Table 7. The original and half-step data in that directory are paired extracts of existing cases. Keep the six stationary starts and the partial profile separate.


## Cross-setting separation of the two contact histories

Run python3 -B separation.py on the six spatial records. For band Y at 16.90 A and 800 mm/min, each row compares the ranges over the reference, half-step and axially refined settings at the same roller position. The rear-current gap is min(P) minus max(R). The local plate-power and paired-temperature gaps are min(R) minus max(P). All use the last 40 common positions, from 32.8125 to 93.75 µm, after the conducting areas have diverged in all three settings. The script integrates cell power from a piecewise linear primitive. The extrema refer to this sweep. The positions belong to six trajectories and are correlated.
## Graphical abstract

To plot the two reference paths from the saved fields, run `python3 -B plot_graphical_abstract.py /path/to/output.pdf` with a new writable output path. This optional figure uses Python 3.13.15, NumPy 2.5.4 and Matplotlib 3.11.2. The nine analysis programs above do not depend on Matplotlib.

At each travel station, the code integrates the current profile behind the nominal band, sums all 140 strips to recover the applied current and takes the minimum over the central twelve strips. It compares the first and third results with the spatial histories before drawing. Columns in the maps represent sampled travel positions. The dashed lines track the two edges of the nominal 103.125 µm band. The two power traces show Joule dissipation in the same moving plate volume as in Table 7. The reported rear currents and labels on the right are end values at 93.75 µm. The program prints the numerical checks and writes a single PDF.
