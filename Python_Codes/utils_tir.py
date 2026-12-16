
"""Independent targeted replay from archived snapshots; no new MD.
Reconstructed linear Joint U, based on v0.3 protocol, not the absent original W4 modules.
Run from any directory: python validate.py
"""
from pathlib import Path
import numpy as np,pandas as pd
import scipy.constants as sc
from scipy.optimize import brentq
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from itertools import combinations
import json,hashlib
R=Path(__file__).resolve().parent; I=R/'table/input'; O=R/'table/generated'; O.mkdir(exist_ok=True)
d=pd.read_csv(I/'snapshot_archived.csv')
assert d.shape==(2500,37) and not d.duplicated(['system','T','snap']).any()
assert d.groupby(['system','T']).FANC_eVatom.nunique().eq(1).all()
assert np.max(np.abs(d.FANC_eVatom-d.F0_eVatom-d.dFraw_T0_mean-d.dFres_eVatom))<1e-8
# P0 source reconstruction: exactly original conventions, including archived COM volume.
f=np.loadtxt(I/'Al_forward_500K.dat'); b=np.loadtxt(I/'Al_backward_500K.dat')
integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
If=integrate(f[:,0],f[:,1]); Ib=integrate(b[:,0],b[:,1]); W=(If-Ib)/2
N=78732; T=500.; spring=1.1409; a=2.5692; mass=26.981538
kb=sc.value('Boltzmann constant in eV/K')
omega=np.sqrt(spring*sc.eV/(mass*sc.value('atomic mass constant')))*1e10
harm=3*N*kb*T*np.log(sc.value('Planck constant over 2 pi in eV s')*omega/(kb*T))
vol=a**3*N/2
cm=kb*T*np.log((N/vol)*(2*np.pi*kb*T/(N*spring))**1.5)
unrounded=(W+harm+cm)/N
old=-3.4378; new=-3.4377
assert round(unrounded,4)==new
pd.DataFrame([dict(system='Al',T=500,archived=old,corrected=new,reconstructed=unrounded,I_forward=If,I_backward=Ib,work=W,harmonic=harm,COM=cm,volume_convention_A3=vol)]).to_csv(O/'Al500_source_audit.csv',index=False)
cor=d.copy(); ix=cor.system.eq('Al')&cor['T'].eq(500)
cor.loc[ix,'FANC_eVatom']=new
cor.loc[ix,'dFraw_eVatom']=new-cor.loc[ix,'F0_eVatom']
cor.loc[ix,'dFres_eVatom']=cor.loc[ix,'dFraw_eVatom']-cor.loc[ix,'dFraw_T0_mean']
assert np.max(np.abs(cor.FANC_eVatom-cor.F0_eVatom-cor.dFraw_T0_mean-cor.dFres_eVatom))<1e-8
cor.to_csv(O/'snapshot_Al500_corrected.csv',index=False)
ti=d.system.isin(['alpha-TiAl','beta-TiV','Ti64']).to_numpy()
anc=d['T'].eq(300).to_numpy()
assert np.array_equal(d.loc[ti].to_numpy(),cor.loc[ti].to_numpy())
assert np.array_equal(d.loc[anc].to_numpy(),cor.loc[anc].to_numpy())
group=d.groupby(['system','T']).ngroup().to_numpy()
struct=['SLE_mean','SLE_std','SLE_q25','SLE_q50','SLE_q75','SLE_iqr','Voro_mean','Voro_q25','Voro_q50','Voro_q75','Voro_iqr','q6_mean','q6_std','q6_q25','q6_q50','q6_q75','q6_iqr','q6knn_mean']
reps={'SLE':struct[:6]+['U_eVatom','TSLE_eVatom'],'SLE_Voro':struct[:11]+['U_eVatom','TSLE_eVatom'],'full':struct+['U_eVatom','TSLE_eVatom']}
ref0=d.system.map(d[anc].groupby('system').FANC_eVatom.mean()).to_numpy()
base=1000*(d.F0_eVatom+d.dFraw_T0_mean-ref0).to_numpy()
y=d.dFres_eVatom.to_numpy()*1000
# physical features anchor relative; fit scaler exclusively on training rows.
def build(rep,tr):
    rel=d[rep]-d[rep].groupby(d.system).transform(lambda x:x[d.loc[x.index,'T'].eq(300)].mean())
    features=StandardScaler().fit(rel.loc[tr]).transform(rel)
    t=(d['T'].to_numpy()-300)/100
    X=np.column_stack([np.ones(len(d)),t,t*t,features])
    X0=X-pd.DataFrame(X).groupby(d.system).transform(lambda x:x[anc[x.index]].mean()).to_numpy()
    Xm=pd.DataFrame(X).groupby(group).transform('mean').to_numpy()
    ym=pd.Series(y).groupby(group).transform('mean').to_numpy()
    Xc=X-Xm; yc=y-ym
    P=np.diag([0]*3+[1]*len(rep))
    Hs=Xm[tr].T@Xm[tr]; Hw=Xc[tr].T@Xc[tr]
    bs=Xm[tr].T@ym[tr]; bw=Xc[tr].T@yc[tr]
    return dict(X=X,X0=X0,P=P,Hs=Hs,Hw=Hw,bs=bs,bw=bw,Xm=Xm[tr],Xc=Xc[tr],ym=ym[tr],yc=yc[tr],tr=tr)
def fit(m,eta,alpha):
    # SVD of square-root objective; linear solves in singular-vector coordinates.
    # Unpenalised thermal reparameterisation t=(T-300)/100 is explicit.
    P=m['P']; L=np.sqrt(alpha)*P
    Z=np.vstack([m['Xm'],np.sqrt(eta)*m['Xc'],L])
    rhs=np.r_[m['ym'],np.sqrt(eta)*m['yc'],np.zeros(P.shape[0])]
    u,s,vt=np.linalg.svd(Z,full_matrices=False)
    if s[-1]<=s[0]*1e-12: raise np.linalg.LinAlgError('rank/conditioning')
    theta=vt.T@((u.T@rhs)/s)
    return theta,s,vt
def comp(f,c):
    return np.sum((f[2]@c/f[1])**2)
def solveH(f,c):
    return f[2].T@((f[2]@c)/f[1]**2)
def ref(s,t,variant):
    val=d.loc[d.system.eq(s)&d['T'].eq(t),'FANC_eVatom'].iloc[0]
    if s=='Al' and t==500: val={'archived':old,'corrected':new,'Al500_unrounded':unrounded}[variant]
    return 1000*(val-d.loc[d.system.eq(s)&anc,'FANC_eVatom'].iloc[0])
def target(m,s,t):
    i=d.system.eq(s)&d['T'].eq(t)
    return m['X0'][i].mean(0),base[i].mean()
def select(rep):
    idx=np.where(ti & ~anc)[0]
    splits=[]
    for tr,va in GroupKFold(3).split(idx,groups=group[idx]):
        mask=ti&anc; mask=mask.copy();mask[idx[tr]]=True
        splits.append((build(rep,mask),idx[va]))
    scores=[]
    for a in 10.**np.arange(-4,5):
        es=[]
        for m,va in splits:
            co,*_=fit(m,1,a)
            pred=base[va]+m['X0'][va]@co
            rv=1000*(d.FANC_eVatom.to_numpy()[va]-ref0[va])
            es.extend(abs(pd.DataFrame({'g':group[va],'e':pred-rv}).groupby('g').e.mean()))
        scores.append((a,np.mean(es)))
    a=min(scores,key=lambda q:(q[1],-q[0]))[0]
    return a,scores
