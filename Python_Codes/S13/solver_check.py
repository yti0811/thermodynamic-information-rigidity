"""Cross-check SLSQP endpoints with trust-region interior-point QCQP (same SciPy library, different algorithm)."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize,NonlinearConstraint
from scipy.linalg import svd
import fit_core as fc
from model_reference import load_data,STRUCT,TI
R=Path(__file__).resolve().parent; D=R/'context'; import os; RAW=Path(os.environ.get("W5_RAW_ROOT",str(R.parent))); O=R/'results'; O.mkdir(exist_ok=True)
d=load_data(D/'F0_dF_by_snapshot.csv'); ti=d[d.system.isin(TI)]; fc.anchors=d[d['T']==300]; af=fc.anchors.groupby('system').FANC_eVatom.mean()*1000
reps={'SLE':STRUCT[:6],'SLE_Voro':STRUCT[:11],'full':STRUCT}; out=[]
def solve(m,c,b,ts,tw,tR,ref,meta):
 A=[m.sw[:,None]*m.A/np.sqrt(ts),m.sw[:,None]*m.Xc/np.sqrt(tw),m.P/np.sqrt(tR)]
 y=[m.sw*m.ym/np.sqrt(ts),m.sw*m.yc/np.sqrt(tw),np.zeros(len(m.co))]
 _,sing,Vh=svd(np.vstack(A),full_matrices=False); keep=sing>sing[0]*1e-10;V=Vh[keep].T/sing[keep]; assert np.linalg.norm(Vh[~keep]@c)<1e-8*max(np.linalg.norm(c),1e-12)
 C=[x@V for x in A];r=[x@m.co-z for x,z in zip(A,y)]; H=np.array([x.T@x for x in C]); h=np.array([x.T@z for x,z in zip(C,r)]); k=np.array([z@z-1 for z in r]); v=V.T@c; scale=np.linalg.norm(v); q=b+c@m.co
 def fun(x):return np.einsum('j,ijk,k->i',x,H,x)+2*h@x+k
 def jac(x):return 2*(np.einsum('ijk,k->ij',H,x)+h)
 def hess(x,mul):return 2*np.einsum('i,ijk->jk',mul,H)
 con=NonlinearConstraint(fun,-np.inf,0,jac=jac,hess=hess); ans={}
 for direction,name in [(1,'lo'),(-1,'hi')]:
  obj=direction*v/scale
  res=minimize(lambda x:obj@x,np.zeros(len(v)),jac=lambda x:obj,hess=lambda x:np.zeros((len(v),len(v))),constraints=[con],method='trust-constr',options={'gtol':1e-11,'xtol':1e-12,'barrier_tol':1e-12,'maxiter':500,'initial_barrier_parameter':.01,'initial_barrier_tolerance':.01})
  endpoint=q+v@res.x; vio=max(0.,max(fun(res.x))); diff=endpoint-ref[name+'_outer'];ans.update({name:endpoint,name+'_old':ref[name+'_outer'],name+'_diff':diff,name+'_violation':vio,name+'_success':res.success,name+'_nit':res.nit,name+'_optimality':res.optimality})
 fresh=m.bounds(c,q,ts,tw,tR)
 ans.update({f'{k}_fresh':fresh[k] for k in ['lo','hi','lo_outer','hi_outer','max_violation','dual_gap','status']})
 ans['fresh_max_diff']=max(abs(ans[k]-fresh[k+'_outer']) for k in ['lo','hi'])
 out.append(dict(**meta,**ans,passed=max(abs(ans['lo_diff']),abs(ans['hi_diff']))<.001 and max(ans['lo_violation'],ans['hi_violation'])<1e-7));print(meta,ans['lo_diff'],ans['hi_diff'],out[-1]['passed'],flush=True)
p=pd.read_csv(D/'MH_W3_20261212/results/Q_primary_joined.csv').query("protocol=='paired' and mode=='tuned' and eta==1 and target=='Q'"); common=pd.read_csv(D/'MH_W3_20261212/results/common_caps.csv');
for r in p.itertuples():
 mask=(ti['T']==r.T)&ti.system.isin([r.first,r.second]);tr=ti[~mask];te=ti[mask];m=fc.Fit(tr,reps[r.rep],1).fit(r.alpha);c=m.center(te[te.system==r.first]).mean(axis=0)-m.center(te[te.system==r.second]).mean(axis=0);z=(te.F0_eVatom+te.dFraw_T0_mean).groupby(te.system).mean()*1000-af;b=z[r.first]-z[r.second]; row=common[(common.fold==r.fold)&(common.rep==r.rep)].iloc[0];assert abs(b+c@m.co-r.pred)<1e-7
 solve(m,c,b,m.nw,m.nw,row.tR,row,dict(dataset='Ti_Q',kind='common',fold=r.fold,rep=r.rep))
 if r.rep=='full':solve(m,c,b,r.ts,r.tw,r.tR,r._asdict(),dict(dataset='Ti_Q',kind='default_S2',fold=r.fold,rep=r.rep))
p=pd.read_csv(D/'MH_W4_20261212/results/predictions.csv').query("scope=='all_Ti' and mode=='tuned'");common=pd.read_csv(D/'MH_W4_20261212/results/common_caps.csv').query("scope=='all_Ti'");bounds=pd.read_csv(D/'MH_W4_20261212/results/bounds.csv').query("scope=='all_Ti' and mode=='tuned' and set=='S2' and ds==0.5 and dw==0.5 and kappa==2")
for rep,grp in p.groupby('rep'):
 m=fc.Fit(ti,reps[rep],1).fit(grp.alpha.iloc[0]);
 for r in grp.itertuples():
  te=d[(d.system==r.system)&(d['T']==r.T)];c=m.center(te).mean(axis=0);b=(te.F0_eVatom+te.dFraw_T0_mean).mean()*1000-af[r.system];assert abs(b+c@m.co-r.pred)<1e-7;row=common[(common.system==r.system)&(common['T']==r.T)&(common.rep==rep)].iloc[0];solve(m,c,b,m.nw,m.nw,row.tR,row,dict(dataset='AlCu_D',kind='common',fold=f'{r.system}_{r.T}',rep=rep))
  if rep=='full':
   row=bounds[(bounds.system==r.system)&(bounds['T']==r.T)&(bounds.rep==rep)].iloc[0];solve(m,c,b,row.ts,row.tw,row.tR,row,dict(dataset='AlCu_D',kind='default_S2',fold=f'{r.system}_{r.T}',rep=rep))
res=pd.DataFrame(out);res.to_csv(O/'solver_crosscheck.csv',index=False);print('FINISHED',len(res),res.passed.sum(),res[['lo_diff','hi_diff']].abs().max().to_dict(),flush=True)

assert len(res)==80 and res.passed.all()
assert res.lo_success.all() and res.hi_success.all()
assert res.status_fresh.eq('certified_numeric').all()
assert res.fresh_max_diff.max()<.001
assert res.max_violation_fresh.max()<1e-7
assert res[['lo_violation','hi_violation']].to_numpy().max()<1e-7
summary=res.groupby(['dataset','kind']).agg(intervals=('passed','size'),max_endpoint_difference=('fresh_max_diff','max'),max_slsqp_violation=('max_violation_fresh','max'),max_dual_gap=('dual_gap_fresh','max')).reset_index()
summary.to_csv(O/'s13_summary.csv',index=False)
print(summary.to_string(index=False))
