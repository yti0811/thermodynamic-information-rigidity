"""Rebuild Fig S2 from snapshots and Fig 5f spring endpoints from raw replay."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent; G=R/'table/generated'; F=R.parent/'Figure_Source_Data'
d=pd.read_csv(R/'table/input/snapshot_archived.csv'); a=d.groupby(['T','system']).q6_mean.mean().unstack(); out=(a/a.loc[300]-1)*100
ref=pd.read_csv(F/'FigS2_Origin2018.csv').set_index('T');out=out[ref.columns];np.testing.assert_allclose(out,ref,atol=1e-10);out.to_csv(G/'FigS2_Origin2018.csv');print('PASS Fig S2')
if (G/'path_component_points.csv').exists():
 p=pd.read_csv(G/'path_component_points.csv'); q=p.loc[p.lam.eq(0)].pivot(index=['T','duration','rep'],columns='side',values='spring').rename(columns={'forward':'inferred_spring_start_meV','backward':'inferred_spring_end_meV'}); r=pd.read_csv(R/'table/reference/physical/return_endpoint_diagnostic.csv').set_index(q.index.names).sort_index();np.testing.assert_allclose(q,r[q.columns],atol=1e-8);q.to_csv(G/'return_spring_endpoints.csv');print('PASS Fig 5f spring endpoints')
