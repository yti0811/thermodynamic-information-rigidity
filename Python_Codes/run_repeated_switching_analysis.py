"""Reintegrate original and repeated total FL work (S12); no MD."""
import argparse,io,zipfile
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('raw_dir',type=Path);a=p.parse_args()
def work(z,f,b):
    x,y=[np.loadtxt(io.BytesIO(z.read(n))) for n in (f,b)]
    return (np.trapezoid(x[:,0],x[:,1])-np.trapezoid(y[:,0],y[:,1]))/2*1000/168456
rows=[]
for T in (300,700):
    with zipfile.ZipFile(a.raw_dir/'Ti64_2_data.zip') as z:
        original=work(z,*[f'Free_Energy/data/total_{s}_{T}K.dat' for s in ('forward','backward')])
    with zipfile.ZipFile(a.raw_dir/f'data{T}K.zip') as z:
        for dur in (200,400,800):
            for rep in (1,2,3):
                f=f'switch_{dur:04d}ps_rep_{rep:02d}'
                w=work(z,f+'/forward.dat',f+'/backward.dat')
                rows.append(dict(T=T,duration_ps=dur,rep=rep,original_work=original,repeat_work=w,shift=w-original))
d=pd.DataFrame(rows); s=d.groupby(['T','duration_ps'])['shift'].agg(mean_shift='mean',min_shift='min',max_shift='max',sd='std').reset_index()
r=pd.read_csv(R/'table/reference/physical/repeat_vs_original_summary.csv'); print(s); print('max difference',np.max(abs(s.iloc[:,2:]-r.iloc[:,2:]).to_numpy())); o=R/'table/generated';o.mkdir(exist_ok=True);d.to_csv(o/'s12_repeated_work.csv',index=False);s.to_csv(o/'s12_summary.csv',index=False);assert np.allclose(s.iloc[:,2:4],r.iloc[:,2:4],atol=5e-4,rtol=0) and np.allclose(s.max_shift,r.max_shift,atol=5e-4,rtol=0)
