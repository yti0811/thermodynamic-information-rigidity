"""Matched-lambda decomposition using archived switching data; no MD. Run with raw archives directory as argv[1]."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,io,re,sys
R=Path(__file__).resolve().parent/'table/generated'; raw=Path(sys.argv[1]) if len(sys.argv)>1 else R.parent.parent
N=168456

def tables(txt):
 lines=iter(txt.splitlines()); out=[]
 for line in lines:
  c=line.split()
  if c[:2]!=['Step','Temp'] or 'PotEng' not in c:continue
  vals=[]
  for line in lines:
   a=line.split()
   if len(a)!=len(c):break
   try:vals.append([float(v) for v in a])
   except ValueError:break
  if vals:out.append(pd.DataFrame(vals,columns=c))
 return out
rows=[]; pts=[]; windows=[]
for T in [300,700]:
 with zipfile.ZipFile(raw/f'data{T}K.zip') as z:
  for n in sorted(z.namelist()):
   if not re.fullmatch(r'switch_\d+ps_rep_\d+/forward.dat',n):continue
   fold=n.rsplit('/',1)[0]; dur,rep=map(int,re.findall(r'\d+',fold)); tab=tables(z.read(fold+'/log.lammps').decode()); assert len(tab)==5
   arr=[]; dense=[]
   for j,side in [(2,'forward'),(4,'backward')]:
    t=tab[j]; a=np.loadtxt(io.BytesIO(z.read(fold+'/'+side+'.dat'))); assert len(a)==dur*1000+2 and np.max(abs(a[0]-a[1]))<1e-6; a=a[1:]; l=t.v_lam.to_numpy(); idx=(t.Step-t.Step.iloc[0]).astype(int).to_numpy(); assert np.max(np.abs(a[idx,1]-l))<1e-12; v=a[idx,0]; pe=t.PotEng.to_numpy(); spring=pe-v; a=a[np.argsort(a[:,1],kind='stable')]
    # Exact timestep match; interpolation only for integrating sampled branch differences.
    k=np.argsort(l,kind='stable'); l=l[k]; v=v[k]*1000/N; pe=pe[k]*1000/N; spring=spring[k]*1000/N
    dense.append(np.trapezoid(a[:,0]*1000/N,a[:,1])); arr.append((l,v,pe,spring));
    for ii in range(len(l)):pts.append(dict(T=T,duration=dur,rep=rep,side=side,lam=l[ii],integrand=v[ii],PE=pe[ii],spring=spring[ii]))
   f,b=arr; G=np.unique(np.r_[f[0],b[0]]); df=[np.interp(G,f[0],x)-np.interp(G,b[0],y) for x,y in zip(f[1:],b[1:])]; gap,pg,sg=[np.trapezoid(x,G) for x in df]; exact=dense[0]-dense[1]; assert abs(gap-pg+sg)<1e-8
   rows.append(dict(T=T,duration=dur,rep=rep,dense_signed_gap=exact,sparse_signed_gap=gap,PE_signed_gap=pg,negative_spring_signed_gap=-sg,sparse_error=gap-exact,PE_abs_gap=np.trapezoid(abs(df[1]),G),spring_abs_gap=np.trapezoid(abs(df[2]),G)))
   for cut in [.001,.01,.05,.1]:
    g=np.unique(np.r_[G[G<=cut],cut]); vals=[np.trapezoid(np.interp(g,G,x),g)/cut for x in df]; windows.append(dict(T=T,duration=dur,rep=rep,lambda_max=cut,mean_forward_minus_backward_integrand=vals[0],mean_forward_minus_backward_PE=vals[1],mean_backward_minus_forward_spring=-vals[2]))
pd.DataFrame(rows).to_csv(R/'path_component_integrals.csv',index=False);pd.DataFrame(pts).to_csv(R/'path_component_points.csv',index=False);pd.DataFrame(windows).to_csv(R/'low_lambda_windows.csv',index=False)
a=pd.DataFrame(rows); b=pd.DataFrame(windows);print(a.groupby(['T','duration']).mean(numeric_only=True).round(5).to_string());print(b.query('lambda_max==.05').groupby(['T','duration']).mean(numeric_only=True).round(5).to_string()); print('max sparse error',a.sparse_error.abs().max())
