from utils_tir import *
vr=['archived','corrected','Al500_unrounded']
# Full representation selection and corrected external Fig1.
rep_out=[]; cv=[]; models={}
for name,rep in reps.items():
    a,scores=select(rep);cv.extend(dict(rep=name,alpha=aa,cv_MAE=e) for aa,e in scores)
    m=build(rep,ti);fit0=fit(m,1,a);models[name]=(m,fit0,a)
    for s,t in [(s,t) for s in ['Al','Cu'] for t in [400,500,600,700]]:
        c,b=target(m,s,t);q=b+c@fit0[0]
        for v in vr:rep_out.append(dict(rep=name,alpha=a,system=s,T=t,variant=v,pred=q,reference=ref(s,t,v),abs_error=abs(q-ref(s,t,v))))
pd.DataFrame(cv).to_csv(O/'train_only_cv.csv',index=False)
reps_df=pd.DataFrame(rep_out);reps_df.to_csv(O/'external_rep_predictions.csv',index=False)
reps_df.groupby(['rep','variant']).abs_error.mean().to_csv(O/'external_rep_summary.csv')
m,f0,a0=models['full']; assert abs(a0-.01)<1e-12
