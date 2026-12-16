"""Compare numerical outputs to retained CSVs, not merely plot images."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
pairs=[('Python_Codes/table/generated/run_register_completed.csv','Python_Codes/table/reference/results/run_register_completed.csv',['system','target_T','candidate_T','p'],['q_tune','q_reveal','S_matched']),('Python_Codes/table/generated/replay_predictions.csv','Python_Codes/table/reference/results/replay_predictions.csv',['domain','fold','target','T','rep'],['pred','reference','alpha']),('Python_Codes/table/generated/replay_common_caps.csv','Python_Codes/table/reference/results/replay_common_caps.csv',['domain','fold','target','T','rep'],['width']),('Python_Codes/table/generated/caloric_corrected_scopes.csv','Python_Codes/table/reference/results/caloric_corrected_scopes.csv',['system','scope','T'],['closure_meV'])]
if '--raw' in sys.argv: pairs.append(('Python_Codes/table/generated/path_component_integrals.csv','Python_Codes/table/reference/physical/path_component_integrals.csv',['T','duration','rep'],['dense_signed_gap','PE_signed_gap','negative_spring_signed_gap']))
for a,b,keys,cols in pairs:
    x,y=[pd.read_csv(R/p).set_index(keys).sort_index() for p in (a,b)]
    assert x.index.is_unique and x.index.equals(y.index),a
    np.testing.assert_allclose(x[cols],y[cols],rtol=1e-6,atol=1e-6)
    print('PASS',a,len(x),float(np.max(abs(x[cols]-y[cols]).to_numpy())))
