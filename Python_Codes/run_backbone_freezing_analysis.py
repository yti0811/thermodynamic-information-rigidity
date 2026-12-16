"""Independent S14 reconstruction; compare against archived target records."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
import utils_tir as u
ns=vars(u)
d=ns['d']; ti=ns['ti']; build=ns['build']; fit=ns['fit']; target=ns['target']; comp=ns['comp']
archive=pd.read_csv(R.parent/'Figure_Source_Data/SI_LevelB_targets.csv')
rows=[]
for r in archive.itertuples():
    parts=r.label.split('_'); t=int(parts[0]) if parts[0].isdigit() else None
    if r.scope=='Ti_paired':
        systems=parts[1:]; tr=ti & ~(d['T'].eq(t)&d.system.isin(systems)).to_numpy()
    else:
        import re
        systems=[re.search(r'Al|Cu',r.label).group()]; t=int(re.search(r'\d{3}',r.label).group()); tr=ti.copy()
    m=build(ns['reps']['full'],tr); f=fit(m,1,r.alpha); c,b=target(m,systems[0],t)
    if len(systems)==2:
        c2,b2=target(m,systems[1],t); c=c-c2; b=b-b2
    X=m['X'][tr]; y=ns['y'][tr]; phi=X[:,:3]; seq=np.linalg.lstsq(phi,y,rcond=None)[0]; keep=np.r_[0,np.arange(3,X.shape[1])]; fixed=[1,2]
    Z=np.vstack([m['Xm'],m['Xc'],np.sqrt(r.alpha)*m['P']]); rhs=np.r_[m['ym'],m['yc'],np.zeros(X.shape[1])]; A=Z[:,keep]
    def frozen(slopes):
        co=np.zeros(X.shape[1]); co[fixed]=slopes; co[keep]=np.linalg.lstsq(A,rhs-Z[:,fixed]@slopes,rcond=None)[0]; return co
    jf=frozen(f[0][fixed]); sf=frozen(seq[1:]); _,sv,vt=np.linalg.svd(A,full_matrices=False); Sfr=np.sum((vt@c[keep]/sv)**2); S=comp(f,c)
    rows.append(dict(label=r.label,joint=b+c@f[0],joint_frozen=b+c@jf,sequential=b+c@sf,rigidity_ratio=S/Sfr,archived_joint=r.joint_pred,archived_seq=r.sequential_same_alpha_pred,archived_ratio=r.rigidity_ratio))
out=pd.DataFrame(rows); dest=R/'table/generated'; dest.mkdir(exist_ok=True); out.to_csv(dest/'freezing_replay.csv',index=False)
for a,b in [('joint','archived_joint'),('sequential','archived_seq'),('rigidity_ratio','archived_ratio')]:
    err=max(abs(out[a]-out[b])); print(a,err); assert err<1e-6
