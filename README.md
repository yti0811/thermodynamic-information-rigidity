# Thermodynamic information rigidity

Code and data accompanying the manuscript **What makes free energy predictable? Thermodynamic information rigidity and the provenance of constraints**.

## Overview

This repository provides the processed atomistic data, numerical Frenkel–Ladd (FL) references, and analysis code used to investigate thermodynamic information rigidity (TIR) and constraint provenance in five crystalline metallic systems: α-TiAl, β-TiV, stacked Ti64, Al and Cu.

The dataset contains 2,500 configuration-level feature records across 25 material–temperature states (100 records per state). Each state has one numerical FL reference; configuration records do not constitute independent FL observations. The analyses distinguish structural representation, target identifiability, objective rigidity, predictive agreement with numerical references, and thermodynamic consistency.

## Getting started

### 1. Extract the bundled archives (required)

After cloning or downloading this repository, extract the following three ZIP archives located in `Python_Codes/` before running any analysis:

- `historical.zip` → `Python_Codes/historical/`
- `S13.zip` → `Python_Codes/S13/`
- `table.zip` → `Python_Codes/table/`

Extract each archive so that its original directory structure is restored. If the ZIP already contains its named top-level directory, extract it directly into `Python_Codes/`; otherwise, extract its contents into the corresponding named directory. On Windows, use **Extract All** in File Explorer; on macOS or Linux, use the system archive utility. Do not create duplicate nested directories such as `Python_Codes/S13/S13/` or `Python_Codes/table/table/`.

Before proceeding, confirm that the following paths exist relative to the repository root:

```text
Python_Codes/
    historical/
    S13/
        solver_check.py
    table/
        input/
        reference/
```

These archives contain the original analysis support files and processed data, not the optional large raw switching archives described below. If the three directories already exist in their extracted form, this step can be skipped. Keep the ZIP files unchanged if archive integrity checks are needed.

### 2. Set up the Python environment and run the analyses

The recorded verification environment used Python 3.13.5 and the dependency versions in `requirements.txt`. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_full.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead (or use `.venv\Scripts\activate.bat` in Command Prompt). Use `python run_full.py --skip-s13` to omit the computationally more expensive solver comparison. The core workflow starts from processed data; it does not require LAMMPS or full atom-level trajectories. The individual analysis stages have recorded verification results. A release-stage replay reached the archived solver aggregation with the core numerical checks passing; the full invocation did not finish within the execution time limit. A clean-environment end-to-end run remains pending.

## Repository contents

The paths below describe the repository after extracting the three bundled archives.

| Path | Contents |
| --- | --- |
| `Python_Codes/` | TIR, representation, identifiability, compliance, caloric and switching analysis scripts |
| `Python_Codes/table/input/` | Processed feature records, reference inputs and supporting energy records |
| `Python_Codes/table/reference/` | Archived numerical results used for comparison |
| `Python_Codes/table/generated/` | Outputs produced by the analysis scripts |
| `Python_Codes/S13/` | Solver comparison code and its input data |
| `Python_Codes/historical/` | Original descriptor and FL integration scripts retained for provenance |
| `Figure_Source_Data/` | Numerical source data and retained figure exports |
| `LAMMPS_references/` | Representative simulation inputs and repeated-switching decks |
| `Documentation/` | Coverage, data definitions, provenance and verification records |

## Analysis workflows

| Script in `Python_Codes/` | Analysis |
| --- | --- |
| `run_representation_analysis.py` | Nested representations and training-only model selection |
| `run_identifiability_analysis.py` | State-only rank and target-coupled null directions |
| `run_width_elasticity_updates.py` | Response widths, rigidity elasticities and finite weight updates |
| `run_matched_compliance_analysis.py` | Matched scalar compliance and prediction centres |
| `run_backbone_freezing_analysis.py` | Matched-penalty conditional rigidity |
| `run_architecture_comparison.py` | Independently tuned architecture comparison |
| `run_caloric_closure_analysis.py` | Caloric integration and closure diagnostics |
| `run_switching_component_analysis.py` | FL switching-path component decomposition (external archives required) |
| `run_repeated_switching_analysis.py` | Repeated versus original FL switching work (external archives required) |
| `generate_figure_data.py` | Fig. S2 and, after raw switching replay, Fig. 5f endpoint data |
| `audit_snapshot_input.py` | Processed input consistency |
| `audit_solver_archive.py` | Aggregation of archived solver endpoints |
| `S13/solver_check.py` | Fresh SLSQP and trust-constr comparison |

Run individual scripts from the repository root. Generated analysis outputs are separate from the archived reference tables. `verify_results.py` checks selected numerical outputs against the retained records. See `Documentation/coverage.md` for figure and table coverage.

## Optional switching-path replay

The original `data300K.zip` and `data700K.zip` archives are not bundled in the Git repository. When these archives are available locally, run:

```bash
python run_full.py --raw-dir /path/to/archives
```

This enables raw-record component integration and endpoint diagnostics for the 18 recorded switching pairs. The original-versus-repeat work comparison (Table S12) additionally requires `Ti64_2_data.zip`, which is not included in this distribution. Its archived verification results are retained. The integrated workflow skips that comparison if the additional archive is absent.

Archive hashes for the 300 K and 700 K data are recorded in `Documentation/raw_archives.sha256`. The original 300 K archive manifest contains an incorrect temperature label; individual run metadata and input decks identify the runs as 300 K. The original manifest is preserved. Public download locations for the external archives must be supplied separately when deposited.

## Numerical verification and scope

Recorded checks include 120 matched-compliance comparisons, 60 predictions, 60 response widths, 30 closure rows, 18 switching-component records, and all 15 reported rounded architecture MAEs and three sign counts. The S13 comparison recomputed 80 intervals using SLSQP and trust-constr within SciPy; the maximum endpoint difference was approximately 0.000567 meV/atom. These are numerical reproducibility checks, not evidence of equilibrium convergence or calibrated uncertainty.

The primary analysis uses the source-supported corrected rounded Al 500 K reference. Alternative reference values are retained for sensitivity analysis.

The repository supports reproduction of the principal analyses from processed data. It does not provide a complete raw-MD-to-publication pipeline: full atom-level snapshots, the exact raw descriptor extraction mapping, complete simulation dependencies for every material, and all original FL integration inputs are not supplied. Historical descriptor and integration scripts are provided for reference; their full execution from raw inputs has not been verified. Representative LAMMPS decks do not constitute a validated complete simulation environment. No new MD simulation is required or claimed by the analysis replay. Numerical figure data are supplied, but exact reproduction of all original Origin layouts is not claimed.

## Citation and licensing

Please cite the accompanying manuscript when using these materials. Bibliographic and release identifiers will be updated upon deposition. See `CITATION.cff` for manuscript metadata and `LICENSE` for the MIT license applicable to original source code, subject to the authors’ rights to release it. Data and third-party materials are not automatically relicensed under MIT; their applicable terms and redistribution permissions must be confirmed separately.
