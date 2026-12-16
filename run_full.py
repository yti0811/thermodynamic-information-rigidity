"""Integrated replay; S12 original-work comparison requires its separate archive."""
import argparse, os, subprocess, sys
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--raw-dir',type=Path);p.add_argument('--skip-s13',action='store_true');a=p.parse_args()
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(script,*args):subprocess.run([sys.executable,str(R/script),*map(str,args)],cwd=R,env=env,check=True)
raw=a.raw_dir.resolve() if a.raw_dir else None
run('run_all.py',*(['--raw-dir',raw] if raw else []))
for n in ['run_representation_analysis','audit_snapshot_input','audit_solver_archive']:run('Python_Codes/'+n+'.py')
if not a.skip_s13:run('Python_Codes/S13/solver_check.py')
if raw and (raw/'Ti64_2_data.zip').is_file():run('Python_Codes/run_repeated_switching_analysis.py',raw)
else:print('SKIPPED S12 original-work replay: Ti64_2_data.zip and raw directory required')
