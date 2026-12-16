# Table S13 reproducibility add-on
Merge the contents of this directory into the existing MH_GitHub_S12_verified repository. That earlier generated ZIP was not mounted in the current session; this is an independently executable additive package, not a replacement for the complete repository.

Run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Python_Codes/S13/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python Python_Codes/S13/solver_check.py
```

Original source: MH_v03_TIR_Complete_Handoff.zip > MH_W0_W5plus_TIR_Final_Integrated_Handoff.zip > MH_W0_W5plus_FL_v03_Integrated_Handoff.zip > MH_W0_W5_FL_v03_Integrated_Handoff.zip > MH_W5_Handoff_20261212.zip > MH_W5_20261212. Original solver_check preserved; modified solver_check adds fresh SLSQP primal and dual outer endpoint computations and assertions. Historical W3/W4 selected penalties and caps are retained inputs, not retuned. Snapshot CSV is byte-identical to supplied F0_dF_by_snapshot.csv. Historical Al500 label convention is retained. Both solvers use SciPy; this is not an independent software-library check or a formal exact arithmetic certificate.

All 80 intervals (320 endpoint optimizations plus dual refinements) passed: fresh SLSQP numerical certificate status, trust-constr success, endpoint discrepancy <0.001 meV/atom, constraint violation <1e-7. The original comparison uses SLSQP dual outer bounds, not just primal endpoints. See reference/recomputed.csv and reference/s13_summary.csv. Generated files go into results/. Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0.

The supplied utils_structure_descriptors.py is included unchanged as provenance; no raw atomic snapshots are bundled and no descriptor regeneration is claimed. No changes to manuscript or existing S12/S17/S18 code are required by this add-on. Existing repository license decisions remain with author.
