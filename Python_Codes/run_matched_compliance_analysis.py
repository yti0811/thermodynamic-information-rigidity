from run_representation_analysis import *
# P1: match using feature vectors and Hessian only. labels never enter root.
Tg={(s,t):target(m,s,t) for s in ['Al','Cu'] for t in [400,500,600,700]}
rows=[]; paths=[0,.25,.5,.75,1]
for (s,t),(c,b) in Tg.items():
    S0=comp(f0,c); q0=b+c@f0[0]
    for (s1,tc),(aa,bb) in Tg.items():
        if s1!=s or t==tc: continue
        den=.01+comp(f0,aa); coupling=c@solveH(f0,aa)
        Sr=S0-coupling**2/den
        assert Sr>0
        for p in paths:
            lim=6/max(p,1-p)
            def ev(l):
                eta=10**(p*l); alpha=a0*10**((1-p)*l)
                ff=fit(m,eta,alpha)
                return comp(ff,c),b+c@ff[0],eta,alpha,ff[1][0]/ff[1][-1]
            try:
                S_cap,*_=ev(lim)
                if S_cap>Sr*(1+1e-8):
                    status='UNREACHABLE_CAP'; sm=qt=eta=alpha=cond=logk=np.nan
                else:
                    logk=brentq(lambda l:ev(l)[0]-Sr,0,lim,xtol=1e-11)
                    sm,qt,eta,alpha,cond=ev(logk)
                    status='MATCH' if abs(sm/Sr-1)<=1e-8 else 'NUMERIC_UNRESOLVED'
            except (ValueError,np.linalg.LinAlgError):
                status='NUMERIC_UNRESOLVED';sm=qt=eta=alpha=cond=logk=S_cap=np.nan
            for v in vr:
                # Only after matching, reveal the candidate and evaluate the target.
                r1=ref(s,tc,v); target_ref=ref(s,t,v)
                qr=q0+coupling*(r1-bb-aa@f0[0])/den
                # direct independent refit with appended weighted mean observation
                Z=np.vstack([m['Xm'],m['Xc'],np.sqrt(a0)*m['P'],10*aa])
                Y=np.r_[m['ym'],m['yc'],np.zeros(len(c)),10*(r1-bb)]
                theta1=np.linalg.lstsq(Z,Y,rcond=None)[0]
                direct=b+c@theta1
                rows.append(dict(system=s,target_T=t,candidate_T=tc,p=p,reference_variant=v,status=status,eta=eta,alpha=alpha,log10_k=logk,S_original=S0,S_reveal=Sr,S_cap=S_cap,S_matched=sm,relative_error=abs(sm/Sr-1),condition_Z=cond,q_original=q0,q_tune=qt,q_reveal=qr,q_reference=target_ref,original_abs_error=abs(q0-target_ref),tune_abs_error=abs(qt-target_ref),reveal_abs_error=abs(qr-target_ref),direct_refit_error=abs(direct-qr)))
p=pd.DataFrame(rows);p.to_csv(O/'all_path_register.csv',index=False)
p0=p.query("reference_variant=='archived' and p==0.5")
assert len(p0)==24 and p0.status.eq('MATCH').all()
assert abs(p0.original_abs_error.mean()-7.942724)<1e-5
assert abs(p0.reveal_abs_error.mean()-1.912935)<1e-5
assert abs(p0.tune_abs_error.mean()-5.143913)<1e-5
assert sum(p0.tune_abs_error>p0.reveal_abs_error)==21
assert p.direct_refit_error.max()<1e-7
# exact label invariance of matching/label-free predictions
for key in ['eta','alpha','S_original','S_reveal','S_matched','q_original','q_tune']:
 assert p.groupby(['system','target_T','candidate_T','p'])[key].nunique(dropna=False).max()==1
pc=p.query("reference_variant=='corrected'").copy();pc.to_csv(O/'run_register_completed.csv',index=False)
success=p[p.status=='MATCH'].copy()
def summarize(f):
 return pd.Series(dict(attempts=len(f),matched=sum(f.status=='MATCH'),original_MAE=f.loc[f.status=='MATCH','original_abs_error'].mean(),reveal_MAE=f.loc[f.status=='MATCH','reveal_abs_error'].mean(),tune_MAE=f.loc[f.status=='MATCH','tune_abs_error'].mean(),reveal_better=sum((f.status=='MATCH')&(f.tune_abs_error>f.reveal_abs_error+1e-9)),tune_better=sum((f.status=='MATCH')&(f.tune_abs_error<f.reveal_abs_error-1e-9))))
p.groupby(['reference_variant','p']).apply(summarize,include_groups=False).reset_index().to_csv(O/'path_summary.csv',index=False)
pc.groupby(['system','p']).apply(summarize,include_groups=False).reset_index().to_csv(O/'path_by_material.csv',index=False)
keys=['system','target_T','candidate_T']
pair=pc.groupby(keys).agg(matched=('status',lambda v:sum(v=='MATCH')),min_q=('q_tune','min'),max_q=('q_tune','max'),reveal=('q_reveal','first'),reference=('q_reference','first')).reset_index()
pair['sampled_span']=pair.max_q-pair.min_q
pair.to_csv(O/'pair_span.csv',index=False)
common=pair[pair.matched==5][keys];commonpc=pc.merge(common,on=keys)
commonpc.groupby('p').apply(summarize,include_groups=False).reset_index().to_csv(O/'common_success_summary.csv',index=False)
# acquisition: evaluate nearest, random, compliance gain from same candidate set
acq=[]
for v in vr:
 k=p.query("p==0.5 and reference_variant==@v").copy()
 for (s,t),g in k.groupby(['system','target_T']):
  near=g.assign(dist=abs(g.candidate_T-t)).sort_values(['dist','candidate_T']).iloc[0]
  sel=g.sort_values(['S_reveal','candidate_T']).iloc[0]
  acq.extend([dict(variant=v,system=s,T=t,selection='none',error=g.original_abs_error.iloc[0]),dict(variant=v,system=s,T=t,selection='random',error=g.reveal_abs_error.mean()),dict(variant=v,system=s,T=t,selection='nearest',error=near.reveal_abs_error),dict(variant=v,system=s,T=t,selection='compliance',error=sel.reveal_abs_error)])
acq=pd.DataFrame(acq);acq.to_csv(O/'acquisition_by_target.csv',index=False)
acq.groupby(['variant','selection']).error.mean().to_csv(O/'acquisition_summary.csv')
