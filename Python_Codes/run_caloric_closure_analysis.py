from utils_tir import *
# physical integration using same corrected variant, linear u(T), no reversible work.
cal=[]
for s,g in d.groupby('system'):
 u=g.groupby('T').U_eVatom.mean(); temps=list(u.index)
 for v in ['archived','corrected']:
  fanchor=g[g['T']==300].FANC_eVatom.iloc[0]
  integral=0.
  for i,j in zip(temps[:-1],temps[1:]):
    slope=(u[j]-u[i])/(j-i); intercept=u[i]-slope*i
    integral+=slope*np.log(j/i)+intercept*(1/i-1/j)
    fcal=j*(fanchor/300-integral);D=1000*(fcal-fanchor)
    cal.append(dict(system=s,T=j,variant=v,caloric_D=D,reference_D=ref(s,j,v),error=D-ref(s,j,v)))
cal=pd.DataFrame(cal);cal.to_csv(O/'caloric_check.csv',index=False)


from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;I=R/'table/input';O=R/'table/generated'
d=pd.read_csv(O/'snapshot_Al500_corrected.csv')
cal=pd.read_csv(O/'caloric_check.csv').query("variant=='corrected'")
temps=np.arange(300,701,100);N=168456
u=[];err=[];blocks=[]
for t in temps:
 a=[np.loadtxt(I/f'Ti64_{t}_block{j}.txt') for j in range(1,4)]
 for j,b in enumerate(a,1):
  assert len(b)==100
  blocks.append(dict(T=t,block=j,U_eVatom=b[:,4].mean()/N))
 dd=d[(d.system=='Ti64')&(d['T']==t)].sort_values('timestep')
 assert np.array_equal(a[-1][:,0],dd.timestep.to_numpy())
 err.append(max(abs(a[-1][:,4]/N-dd.U_eVatom.to_numpy()))*1000)
 u.append(np.concatenate(a)[:,4].mean()/N)
assert max(err)<3e-5
pd.DataFrame(blocks).to_csv(O/'Ti64_production_blocks_recheck.csv',index=False)
def integral(u,i,j):
 slope=(u[j]-u[i])/(j-i);intercept=u[i]-slope*i
 return slope*np.log(j/i)+intercept*(1/i-1/j)
results=[];minimum=[];endpoint=[]
for s,g in d.groupby('system'):
 f=g.groupby('T').FANC_eVatom.first()
 energy=g.groupby('T').U_eVatom.mean()
 for t in temps[1:]:
  endpoint.append(dict(system=s,T=t,error=1000*(t*(f[300]/300-integral(energy,300,t))-f[t])))
 for scope,us in [('last100',energy)]+([('full300',pd.Series(u,index=temps))] if s=='Ti64' else []):
  acc=0; e=[0]
  for i,j in zip(temps[:-1],temps[1:]):
   acc+=integral(us,i,j);e.append(1000*(j*(f[300]/300-acc)-f[j]))
  e=np.array(e)
  # rank of four exact g(T)=f/T increments and one exact anchor
  A=np.zeros((4,5));A[np.arange(4),np.arange(4)]=-1;A[np.arange(4),np.arange(1,5)]=1
  rank=np.linalg.matrix_rank(np.vstack([A,np.eye(5)[0]]))
  # analytic minimax conditional on fixed approximate edges; each f label can move.
  v=abs(temps[None,:]*e[:,None]-temps[:,None]*e[None,:])/(temps[:,None]+temps[None,:])
  minimum.append(dict(system=s,scope=scope,anchor_edge_rank=rank,max_abs_fixed_anchor=max(abs(e)),minimax_free_anchor=v.max()))
  results.extend(dict(system=s,scope=scope,T=t,closure_meV=x) for t,x in zip(temps,e))
pd.DataFrame(results).to_csv(O/'caloric_corrected_scopes.csv',index=False)
pd.DataFrame(minimum).to_csv(O/'conditional_minimax_corrected.csv',index=False)
pd.DataFrame(endpoint).to_csv(O/'caloric_endpoint_corrected.csv',index=False)
print('snapshot match max meV/atom',max(err))
print(pd.DataFrame(minimum).to_string(index=False))
print('endpoint AlCu MAE',pd.DataFrame(endpoint).query("system in ['Al','Cu']").error.abs().mean())
