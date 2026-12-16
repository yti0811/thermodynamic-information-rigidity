# Thermodynamic information rigidity

Code and processed-data reproducibility package for *What makes free energy predictable? Thermodynamic information rigidity and the provenance of constraints*.

## Scope
This repository reconstructs the principal statistical and thermodynamic analyses from 2,500 archived configurations (25 material-temperature states, 100 configurations each). Labels are state-level observations, not 2,500 independent observations. It also provides an optional raw switching replay. This is an author-review release candidate, not a complete raw-MD-to-paper pipeline.

## Installation and execution
Python 3.13.5 and the pinned dependencies were used for verification.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

For the optional raw switching replay, place the original `data300K.zip` and `data700K.zip` in a separate directory and run `python run_all.py --raw-dir /path/to/archives`. The raw archives are not bundled. Individual scripts can be run from the repository root, e.g. `python Python_Codes/run_architecture_comparison.py`. For raw switching alone pass the archive directory as the first positional argument. Generated files are ignored by Git; reference data are never overwritten.

## Analysis scripts
| Script (Python_Codes/) | Purpose | Generated files (table/generated/) |
|---|---|---|
| utils_tir.py | Shared feature scaling, anchored targets, SVD fits, compliance, Al500 reference correction | Al500_source_audit.csv, snapshot_Al500_corrected.csv |
| run_representation_analysis.py | Representation and external CV | train_only_cv.csv, external_rep_predictions.csv, external_rep_summary.csv |
| run_identifiability_analysis.py | State-only rank and null witnesses | target_null_diagnostics.csv, Voronoi_added_block_witness.csv |
| run_matched_compliance_analysis.py | Matched paths and acquisition | run_register_completed.csv, all_path_register.csv, pair_span.csv, path_summary.csv, path_by_material.csv, common_success_summary.csv, acquisition*.csv |
| run_width_elasticity_updates.py | Paired and external fits, common caps, source elasticity, ablation and finite updates (shared fits intentionally kept together) | replay_predictions.csv, replay_common_caps.csv, replay_source_elasticity.csv, replay_ablation.csv, replay_updates.csv |
| run_caloric_closure_analysis.py | Caloric integration and sampling scope | caloric_check.csv, caloric_corrected_scopes.csv, conditional_minimax_corrected.csv, caloric_endpoint_corrected.csv, Ti64_production_blocks_recheck.csv |
| run_switching_component_analysis.py | Dense and sparse switching integrals, low-lambda windows | path_component_integrals.csv, path_component_points.csv, low_lambda_windows.csv |
| run_backbone_freezing_analysis.py | Same-penalty conditional rigidity; archived penalties used | freezing_replay.csv |
| run_architecture_comparison.py | Independently tuned architectures with grouped CV | s18_predictions.csv, s18_cv.csv, s18_comparison.csv |
| generate_figure_data.py | Fig S2 and optional Fig 5f spring endpoints | FigS2_Origin2018.csv, return_spring_endpoints.csv |

`verify_results.py` checks selected columns against retained reference records. The S17 and S18 scripts contain their own assertions. `historical/` contains original descriptor and FL integration scripts recovered from earlier archives; these are not certified runnable with this repository alone. See Documentation for coverage and source provenance.

## Data and simulation references
- `table/input`: archived snapshots, Al500 switching records, Ti64 production blocks, spring constants, and historical snapshot source table (the latter two are supporting inputs, not required by the core replay).
- `table/reference`: retained results for comparison, including some historical analyses whose generation is not yet reproduced.
- `Figure_Source_Data`: final Origin CSV exports, not claims of independently regenerated plots.
- `LAMMPS_references`: original representative alpha-TiAl and stacked Ti64 decks/configurations and 18 original repeated-switching decks. No LAMMPS run was performed. Other systems' complete decks and potential dependencies are not established. Check relative paths and potential licenses before running or redistribution.

## Release limitations
No full raw descriptor regeneration, all-state absolute FL reconstruction, independent solver cross-check or complete Origin figure generation is claimed. See `Documentation/coverage.md`. Code was reorganized from the S18-verified package; original algorithms were retained where possible. License and citation metadata require author approval before public release; no new license is assigned. The previous repository used MIT, but this does not automatically license new code or third-party data.

## Additional S12 and snapshot checks
Run `python Python_Codes/audit_snapshot_input.py` and `python Python_Codes/audit_solver_archive.py`. The former checks exact equality of the processed 2500 x 37 input tables, not raw atomic descriptor reconstruction. The latter reaggregates archived S13 endpoints, not an independent solver run. For S12 run `python Python_Codes/run_repeated_switching_analysis.py /path/to/raw_data` with `Ti64_2_data.zip`, `data300K.zip`, and `data700K.zip`. All 18 repeated work shifts were independently integrated; all summary statistics agree within 1.3e-9 meV/atom. The raw archives are external. See Documentation/additional_checks for retained verification outputs.
