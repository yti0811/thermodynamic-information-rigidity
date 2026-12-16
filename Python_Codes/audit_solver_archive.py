"""Reaggregate S13 archived endpoints, NOT an independent optimization."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;d=pd.read_csv(R/'table/reference/physical/solver_crosscheck.csv');assert len(d)==80;assert d.passed.all();d['max_difference']=np.maximum(abs(d.lo-d.lo_old),abs(d.hi-d.hi_old));s=d.groupby(['dataset','kind']).max_difference.agg(intervals='size',max_difference='max').reset_index();o=R/'table/generated';o.mkdir(exist_ok=True);s.to_csv(o/'s13_archive_summary.csv',index=False);print(s.to_string(index=False));assert list(s.intervals)==[24,8,36,12];assert np.allclose(s.max_difference,[.0005670,.0000001,.0000786,0],atol=5.1e-8,rtol=0)
