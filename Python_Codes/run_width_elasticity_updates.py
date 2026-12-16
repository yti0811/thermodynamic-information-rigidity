from pathlib import Path
import utils_tir as u
ns=vars(u); R=Path(__file__).resolve().parent
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from itertools import combinations
from scipy.linalg import eigh
D=ns['d']; anc=ns['anc']; ti=ns['ti']; group=ns['group']; base=ns['base']; ref0=ns['ref0']; reps=ns['reps']; build=ns['build']; fit=ns['fit']; target=ns['target']; comp=ns['comp']; ref=ns['ref']; O=R/'table/generated'; O.mkdir(exist_ok=True)
rows=[]; caps=[]; elast=[]; abl=[]; updates=[]; diagnostics=[]

def select(rep,tr):
 idx=np.where(tr & ~anc)[0]; splits=[]
 for it,iv in GroupKFold(3).split(idx,groups=group[idx]):
  mask=(tr&anc).copy(); mask[idx[it]]=True; splits.append((build(rep,mask),idx[iv]))
 scores=[]
 for a in 10.**np.arange(-4,5):
  es=[]
  for m,va in splits:
   co,*_=fit(m,1,a); pred=base[va]+m['X0'][va]@co; rv=1000*(D.FANC_eVatom.to_numpy()[va]-ref0[va]);es.extend(abs(pd.DataFrame({'g':group[va],'e':pred-rv}).groupby('g').e.mean()))
  scores.append((a,np.mean(es)))
 return min(scores,key=lambda q:(q[1],-q[0]))[0]

def target_stiff(m,theta,eta,alpha,c):
 f=fit(m,eta,alpha); s=comp(f,c); v=ns['solveH'](f,c)/s; frac=np.array([v@m['Hs']@v,eta*(v@m['Hw']@v),alpha*(v@m['P']@v)])*s
 return f,s,frac

def common_width(m,f,normcap,c,b):
 # state predictions, normalized mean per training row; within same normalization; norm cap excludes thermal terms.
 tr=m['tr']; inds=np.where(tr)[0]; A=np.zeros((len(inds),len(c))); y=np.zeros(len(inds));
 for _,g in D.loc[tr].groupby(['system','T']):
  j=np.searchsorted(inds,g.index); A[j]=m['X0'][g.index].mean(0); y[j]=1000*(g.FANC_eVatom.iloc[0]-ref0[g.index[0]])-base[g.index].mean()
 n=len(inds); C=m['Xc']; z=m['yc']; P=m['P'];
 H=[A.T@A/n,C.T@C/n,P/normcap]; l=[A.T@y/n,C.T@z/n,np.zeros(len(c))]; cc=[y@y/n,z@z/n,0.]
 # exact eliminate common nullspace; whiten combined Hessian for numerical conditioning
 Htot=sum(H); ev,Vv=eigh(Htot); keep=ev>ev.max()*1e-12; Q=Vv[:,keep]/np.sqrt(ev[keep]); assert np.linalg.norm(Vv[:,~keep].T@c)<1e-7
 HH=[Q.T@h@Q for h in H]; ll=[Q.T@x for x in l]; obj=Q.T@c; x0=(Vv[:,keep].T@f[0])*np.sqrt(ev[keep]);
 def vals(x):return np.array([1-(x@h@x-2*g@x+k) for h,g,k in zip(HH,ll,cc)])
 def jac(x):return np.array([-2*(h@x-g) for h,g in zip(HH,ll)])
 cons={'type':'ineq','fun':vals,'jac':jac}; ans=[]
 for sign in [1,-1]:
  q=minimize(lambda x:sign*(obj@x),x0,jac=lambda x:sign*obj,constraints=[cons],method='SLSQP',options={'ftol':1e-10,'maxiter':1000});
  if not q.success:
   q=minimize(lambda x:sign*(obj@x),q.x,jac=lambda x:sign*obj,constraints=[cons],method='SLSQP',options={'ftol':1e-8,'maxiter':1000})
  if min(vals(q.x))<-1e-6: raise RuntimeError((q.message,vals(q.x)))
  ans.append((obj@q.x+b,float(max(0,-min(vals(q.x)))),q.success))
 return ans[0][0],ans[1][0],max(ans[0][1],ans[1][1]),ans[0][2] and ans[1][2]

def run_domain(dom,fold,tr,target_specs):
 models={}
 for name,rep in reps.items():
  a=select(rep,tr);m=build(rep,tr);f=fit(m,1,a);models[name]=(m,f,a)
 normcap=2*max(f[0]@m['P']@f[0] for m,f,a in models.values());
 for name,(m,f,a) in models.items():
  for label,t,ss in target_specs:
   c,b=target(m,ss[0],t); rv=ref(ss[0],t,'corrected');
   if len(ss)==2:
    c2,b2=target(m,ss[1],t);c=c-c2;b=b-b2;rv-=ref(ss[1],t,'corrected')
   pred=b+c@f[0];rows.append(dict(domain=dom,fold=fold,target=label,T=t,rep=name,alpha=a,pred=pred,reference=rv,error=abs(pred-rv)))
   lo,hi,viol,success=common_width(m,f,normcap,c,b);caps.append(dict(domain=dom,fold=fold,target=label,T=t,rep=name,lower=lo,upper=hi,width=hi-lo,max_violation=viol,solver_success=success,normcap=normcap))
   if name!='full':continue
   ff,S,phi=target_stiff(m,f[0],1,a,c);elast.append(dict(domain=dom,fold=fold,target=label,T=t,state=phi[0],within=phi[1],ridge=phi[2],compliance=S));
   for eta in [.0,.1,1.]:
    # eta=0 may have nonsingular H because Ridge and thermal basis.
    f1=fit(m,eta,a); co=f1[0]; n=m['tr'].sum();abl.append(dict(domain=dom,fold=fold,target=label,T=t,eta=eta,MAE=abs(b+c@co-rv),state_RMSE=np.sqrt(np.mean((m['Xm']@co-m['ym'])**2)),within_RMSE=np.sqrt(np.mean((m['Xc']@co-m['yc'])**2))))
   for knob,pairs in [('alpha',[(.1,1),(1,10)]),('eta',[(.1,1),(1,10)])]:
    for low,high in pairs:
     def calc(k):
      e,aa=(1,a*k) if knob=='alpha' else (k,a);ff=fit(m,e,aa);co=ff[0];J=np.sum((m['Xm']@co-m['ym'])**2)+e*np.sum((m['Xc']@co-m['yc'])**2)+aa*(co@m['P']@co);return comp(ff,c),J,b+c@co
     S0,J0,q0=calc(low);S1,J1,q1=calc(high);bound=np.sqrt(max(0,(S0-S1)*(J1-J0)));updates.append(dict(domain=dom,fold=fold,target=label,T=t,knob=knob,low=low,high=high,shift=abs(q1-q0),bound=bound,compliance_drop=S0-S1,error_before=abs(q0-rv),error_after=abs(q1-rv)))
for t in [400,500,600,700]:
 for s1,s2 in [('Ti64','alpha-TiAl'),('Ti64','beta-TiV'),('alpha-TiAl','beta-TiV')]:
  tr=ti & ~(D['T'].eq(t)&D.system.isin([s1,s2])).to_numpy(); label=s1+'--'+s2; run_domain('Ti',f'{t}:{label}',tr,[(label,t,[s1,s2])])
run_domain('AlCu','all_Ti',ti,[(s,t,[s]) for s in ['Al','Cu'] for t in [400,500,600,700]])
for name,rr in [('replay_predictions',rows),('replay_common_caps',caps),('replay_source_elasticity',elast),('replay_ablation',abl),('replay_updates',updates)]:pd.DataFrame(rr).to_csv(O/(name+'.csv'),index=False)
print(pd.DataFrame(rows).groupby(['domain','rep']).error.mean());print(pd.DataFrame(caps).groupby(['domain','rep']).agg({'width':'mean','max_violation':'max','solver_success':'sum'}));print(pd.DataFrame(elast).groupby('domain')[['state','within','ridge']].mean());print(pd.DataFrame(abl).groupby(['domain','eta'])[['MAE','state_RMSE','within_RMSE']].mean()); u=pd.DataFrame(updates);print('updates',len(u),sum(u.error_after>u.error_before),max(u['shift']-u.bound));
