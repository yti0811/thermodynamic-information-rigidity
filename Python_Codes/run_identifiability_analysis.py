from run_representation_analysis import *
Tg={(s,t):target(m,s,t) for s in ['Al','Cu'] for t in [400,500,600,700]}
# Null directions: explicit target-coupled witness for each representation in fixed train-only scaling.
# Use actual anchor-centred non-anchor state mean rows; exact observation-preserving v is obtained by SVD.
nr=[]; vrrows=[]
for name,rep in reps.items():
 for t in [400,500,600,700]:
    for a,b in combinations(['alpha-TiAl','beta-TiV','Ti64'],2):
        mask=ti & ~(d['T'].eq(t)&d.system.isin([a,b])).to_numpy()
        mm=build(rep,mask)
        c=target(mm,a,t)[0]-target(mm,b,t)[0]
        nr.append((name,'Ti',a+'--'+b,t,mm,c))
 for s,t in Tg:
    mm=models[name][0]; c=target(mm,s,t)[0]
    nr.append((name,'AlCu',s,t,mm,c))
for name,dom,target_name,t,mm,c in nr:
    A=np.array([mm['X0'][g.index].mean(0) for _,g in d[mm['tr']&~anc].groupby(['system','T'])])
    _,sing,vt=np.linalg.svd(A,full_matrices=True)
    for tol in [1e-8,1e-10,1e-12]:
        rank=int(sum(sing>sing[0]*tol));v=vt[rank:].T@(vt[rank:]@c);rel=np.linalg.norm(v)/np.linalg.norm(c)
        ident=rel<=tol
        if not ident:
            w=v/(c@v); residual=np.max(abs(A@w));shift=c@w
        else:
            residual=shift=np.nan
        vrrows.append(dict(rep=name,domain=dom,target=target_name,T=t,rtol=tol,rank=rank,n_columns=A.shape[1],target_null_relative=rel,identifiable=ident,witness_state_max_change=residual,witness_target_shift=shift))
null=pd.DataFrame(vrrows);null.to_csv(O/'target_null_diagnostics.csv',index=False)
# explicit block-wise witness from SLE to Voronoi: old basis has unchanged scalings;
# solve A_old v_old + B v_new =0 by null projection of (I-A_old A_old^+)B.
br=[]
for name,dom,target_name,t,mm,c in nr:
 if name!='SLE_Voro':continue
 oldidx=list(range(3+6))+[14,15]; newidx=list(range(9,14))
 A=np.array([mm['X0'][g.index].mean(0) for _,g in d[mm['tr']&~anc].groupby(['system','T'])])
 Aold=A[:,oldidx]; B=A[:,newidx]; pinv=np.linalg.pinv(Aold,rcond=1e-10)
 Rb=B-Aold@pinv@B; h=c[newidx]-c[oldidx]@pinv@B
 _,s,vt=np.linalg.svd(Rb,full_matrices=True)
 rk=int(sum(s>np.linalg.norm(A,2)*1e-10)); proj=vt[rk:].T@(vt[rk:]@h)
 assert np.linalg.norm(proj)>1e-10
 u=proj/(h@proj); w=np.zeros(len(c)); w[newidx]=u; w[oldidx]=-pinv@B@u
 br.append(dict(domain=dom,target=target_name,T=t,added_block='Voronoi',residual_block_rank=rk,added_null_dimension=len(newidx)-rk,target_coupling_norm=np.linalg.norm(proj),max_training_mean_change=np.max(abs(A@w)),target_shift=c@w,old_compensating_norm=np.linalg.norm(w[oldidx]),added_norm=np.linalg.norm(u)))
pd.DataFrame(br).to_csv(O/'Voronoi_added_block_witness.csv',index=False)
