import argparse, os, subprocess, sys
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--raw-dir',type=Path); a=p.parse_args()
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for name in ['run_matched_compliance_analysis','run_identifiability_analysis','run_caloric_closure_analysis','run_width_elasticity_updates','run_backbone_freezing_analysis','run_architecture_comparison']:
 subprocess.run([sys.executable,str(R/'Python_Codes'/ (name+'.py'))],check=True,env=env)
if a.raw_dir: subprocess.run([sys.executable,str(R/'Python_Codes/run_switching_component_analysis.py'),str(a.raw_dir.resolve())],check=True,env=env)
subprocess.run([sys.executable,str(R/"Python_Codes/generate_figure_data.py")],check=True,env=env)
subprocess.run([sys.executable,str(R/'verify_results.py')]+(['--raw'] if a.raw_dir else []),check=True,env=env)
