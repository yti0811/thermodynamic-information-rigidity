"""Validate supplied processed snapshots; does not reconstruct atomic descriptors."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('csv',type=Path,nargs='?',default=R/'table/input/F0_dF_by_snapshot.csv');a=p.parse_args()
x=pd.read_csv(a.csv);y=pd.read_csv(R/'table/input/snapshot_archived.csv'); keys=['system','T','snap'];x=x.sort_values(keys).reset_index(drop=True);y=y.sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(x,y,check_exact=True);assert not x.duplicated(keys).any();assert x.groupby(['system','T']).size().eq(100).all();o=R/'table/generated';o.mkdir(exist_ok=True);x.groupby(['system','T']).agg(rows=('snap','size'),first_step=('timestep','min'),last_step=('timestep','max'),natoms=('natoms','first')).to_csv(o/'snapshot_inventory.csv');print('PASS: exact processed snapshot equality',x.shape)
