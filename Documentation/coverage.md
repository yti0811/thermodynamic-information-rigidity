# Figure and table coverage

Replayed means the underlying selected numerical analysis was executed, not that the original Origin EPS was regenerated.

| Paper item | Script or retained evidence | Status |
|---|---|---|
| Fig 1 | representation analysis; final Fig1a.csv | partial; structure illustrations not regenerated |
| Fig 2 | identifiability; width/elasticity | numerical replay |
| Fig 3 | width/elasticity/updates | numerical replay |
| Fig 4 | matched compliance; finite updates | numerical replay |
| Fig 5a–c | caloric closure | numerical replay; final plot export retained |
| Fig 5d–e | switching components and low-lambda windows | raw-record replay |
| Fig 5f | generate_figure_data.py | spring endpoints replay; exact Origin layout not regenerated |
| Fig S1 | matched compliance; final profile CSV | profile generation not reconstructed |
| Fig S2 | generate_figure_data.py | all numerical values checked |
| S1–S2 | snapshot and FL inventory | processed labels; Al500 reconstructed only |
| S3 | identifiability | numerical replay |
| S4–S5 | width/elasticity | numerical replay |
| S6–S7 | matched compliance and representation | numerical replay |
| S8–S9 | caloric closure | numerical replay |
| S10 | pair_span.csv | numerical replay |
| S11 | absolute_reconstruction.csv; historical integration scripts | archived, Al500 only verified |
| S12 | run_repeated_switching_analysis.py | prior verification: 18 repeated work shifts and six group summaries; fresh replay requires Ti64_2_data.zip plus both switching archives |
| S13 | S13/solver_check.py (fresh); audit_solver_archive.py (archived aggregation) | 80 intervals freshly recomputed with SLSQP and trust-constr (same SciPy library) |
| S14 | switching component integrals | raw-record replay |
| S15 | matched compliance register | numerical replay |
| S16–S17 | backbone freezing | 20 joint/sequential centres and rigidity ratios checked; auxiliary checks not exhaustive |
| S18 | architecture comparison | 15 rounded MAEs and three sign counts checked |

## Verification performed
All processed analysis stages were executed in the reorganized tree. The combined invocation reached raw switching before the tool time limit; raw switching was then rerun separately to completion. Selected numeric columns of 120 matched records, 60 predictions, 60 widths, 30 closure rows and 18 raw integrals matched the retained files exactly. S17 maximum joint/sequence/ratio differences: 1.3614e-11, 1.6769e-12, 3.7251e-12. S18 all 15 rounded MAEs and sign counts passed. Fig S2 and 18 spring endpoint pairs passed. No new MD simulation was performed.

## Remaining inputs
Exact raw snapshot extraction mapping and descriptor environment; full beta-TiV, Al and Cu LAMMPS decks; potential files or versioned authorized source; complete original FL integration settings; original Origin projects if exact graphical reproduction is required. Raw archive names are recorded in source_manifest.csv. Historical scripts are supplied as provenance, not substitutes for missing validation. Confirm code/data license and third-party redistribution before upload.
