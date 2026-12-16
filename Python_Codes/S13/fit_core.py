from model_reference import *
from w2_kernels import *
searches=[]
anchors=None
class Fit:
 def __init__(self,tr,cols,eta):
  self.cols=['delta_'+c for c in cols+BASE]; self.eta=eta; z=tr[self.cols].to_numpy(float); self.med=np.nanmedian(z,axis=0); assert np.isfinite(self.med).all(); z=np.where(np.isnan(z),self.med,z); self.w=weights(tr); self.nw=self.w.sum(); self.mu=np.average(z,axis=0,weights=self.w); self.sd=np.sqrt(np.average((z-self.mu)**2,axis=0,weights=self.w)); self.sd[self.sd<1e-14]=1.; self.X=self.design(tr); self.y=tr.dFres_eVatom.to_numpy()*1000; g=tr.group.to_numpy(); self.Xm=means(self.X,g); self.ym=means(self.y,g); self.Xc=self.X-self.Xm; self.yc=self.y-self.ym; self.A=means(self.center(tr),g); self.Au=self.A[np.unique(g,return_index=True)[1]]; self.pen=np.r_[np.zeros(3),np.ones(self.X.shape[1]-3)]; self.P=np.diag(np.sqrt(self.pen)); self.sw=np.sqrt(self.w); self.Z,self.rank,_=null(self.Au)
 def design(self,t):
  x=t[self.cols].to_numpy(float); return np.column_stack([phi(t),(np.where(np.isnan(x),self.med,x)-self.mu)/self.sd])
 def center(self,t):
  a=self.design(anchors); am={s:a[anchors.system.to_numpy()==s].mean(axis=0) for s in anchors.system.unique()}; return self.design(t)-np.stack([am[s] for s in t.system]);
 def fit(self,alpha):
  self.alpha=alpha; self.M=np.vstack([self.sw[:,None]*self.Xm,np.sqrt(self.eta)*self.sw[:,None]*self.Xc,np.sqrt(alpha)*self.P]); yy=np.r_[self.sw*self.ym,np.sqrt(self.eta)*self.sw*self.yc,np.zeros(len(self.pen))]; self.co=np.linalg.lstsq(self.M,yy,rcond=None)[0]; assert np.linalg.norm(self.M.T@(self.M@self.co-yy),np.inf)<1e-5; return self
 def loss(self):
  co=self.co; return np.array([np.sum(self.w*(self.A@co-self.ym)**2),np.sum(self.w*(self.Xc@co-self.yc)**2),np.sum(self.pen*co**2),np.sum(self.w*(self.Xm@co-self.ym)**2)])
 def target(self,te,s1,s2):
  t=self.center(te); base=(te.F0_eVatom+te.dFraw_T0_mean).to_numpy()*1000; true=te.FANC_eVatom.to_numpy()*1000; dd={}
  for s in [s1,s2]:
   ix=te.system.to_numpy()==s; dd['D_'+s]=(t[ix].mean(axis=0),base[ix].mean()-ancF[s],true[ix].mean()-ancF[s])
  a,b=dd.values(); return {'Q':tuple(x-y for x,y in zip(a,b)),**dd}
 def prediction(self,te):return (te.F0_eVatom+te.dFraw_T0_mean).to_numpy()*1000+self.center(te)@self.co
 def bounds(self,c,q,ts,tw,tr):
  B=[self.sw[:,None]*self.A/np.sqrt(ts),self.sw[:,None]*self.Xc/np.sqrt(tw),self.P/np.sqrt(tr)]; r=[self.sw*(self.A@self.co-self.ym)/np.sqrt(ts),self.sw*(self.Xc@self.co-self.yc)/np.sqrt(tw),self.P@self.co/np.sqrt(tr)]; assert max(rr@rr for rr in r)<=1+1e-10
  res,*_=interval(B,r,c,q); return res

def choose(tr,cols,eta,meta):
 non=tr[tr['T']>300]; a=tr[tr['T']==300]; inner=[]
 for i,v in GroupKFold(3).split(non,groups=non.group):
  fit=pd.concat([a,non.iloc[i]]); val=non.iloc[v]; assert not set(fit.group)&set(val.group); inner.append((Fit(fit,cols,eta),val))
 scores=[]
 for alpha in GRID:
  es=[]
  for m,val in inner:
   p=m.fit(alpha).prediction(val); z=val.assign(err=p-val.FANC_eVatom.to_numpy()*1000); es.extend(z.groupby('group').err.mean().abs())
  scores.append(float(np.mean(es)))
 best=min(range(len(GRID)),key=lambda i:(scores[i],-GRID[i]))
 for i,a in enumerate(GRID): searches.append(dict(**meta,eta=eta,alpha=a,inner_state_MAE=scores[i],selected=i==best))
 return GRID[best]

