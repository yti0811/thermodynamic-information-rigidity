#!/usr/bin/env python3
"""Retrospective component diagnostics; all energies are eV/atom internally.
Read-only inputs. No Al/Cu non-anchor target enters fitting or model selection.
New implementation of the manuscript's stated nested protocol, not its original code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

STRUCT = ['SLE_mean','SLE_std','SLE_q25','SLE_q50','SLE_q75','SLE_iqr',
          'Voro_mean','Voro_q25','Voro_q50','Voro_q75','Voro_iqr',
          'q6_mean','q6_std','q6_q25','q6_q50','q6_q75','q6_iqr','q6knn_mean']
BASE = ['U_eVatom', 'TSLE_eVatom']
TI = ['alpha-TiAl', 'beta-TiV', 'Ti64']
SYSTEMS = TI + ['Al', 'Cu']
MODELS = ['baseline_input','structure_input','factorized','joint_penalized','joint_unpenalized']
KEY = ['system', 'T', 'snap']
GRID = np.logspace(-4,4,9)
T0 = 300.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(path):
    d = pd.read_csv(path)
    required = KEY + STRUCT + BASE + ['F0_eVatom','FANC_eVatom','dFraw_T0_mean','dFres_eVatom']
    require(set(required).issubset(d), f'Missing columns: {sorted(set(required)-set(d))}')
    d = d.copy().reset_index(drop=True)
    require(set(d.system) == set(SYSTEMS), f'Expected systems {SYSTEMS}; found {list(d.system.unique())}')
    require(not d.duplicated(KEY).any(), 'Duplicate system/T/snap key')
    numeric = [c for c in required if c != 'system']
    d[numeric] = d[numeric].apply(pd.to_numeric, errors='raise')
    require(not np.isinf(d[numeric].to_numpy()).any(), 'Infinite values are not allowed')
    thermo = ['T','snap'] + BASE + ['F0_eVatom','FANC_eVatom','dFraw_T0_mean','dFres_eVatom']
    require(np.isfinite(d[thermo]).all().all(), 'Missing/nonfinite thermodynamic input')
    require(np.allclose(d.F0_eVatom, d.U_eVatom-d.TSLE_eVatom, atol=1e-9, rtol=0), 'F0 != U - TSLE')
    require(np.allclose(d.FANC_eVatom, d.F0_eVatom+d.dFraw_T0_mean+d.dFres_eVatom, atol=1e-9, rtol=0), 'FANC != F0 + Cs + residual')
    for s, sub in d.groupby('system'):
        require(set(sub['T']) == {300.,400.,500.,600.,700.}, f'{s}: expected five temperatures 300--700 K')
        require(np.ptp(sub.dFraw_T0_mean) < 1e-9, f'{s}: gauge is not constant')
        anchor = sub.loc[sub['T'].eq(T0)]
        require(abs(anchor.dFres_eVatom.mean()) < 1e-9, f'{s}: nonzero anchor residual mean')
        for _, state in sub.groupby('T'):
            require(np.ptp(state.FANC_eVatom) < 1e-9, 'Reference is not state constant')
    d['group'] = d.system + '__' + d['T'].astype(int).astype(str)
    # Only calibration-ensemble feature means are used, including for external materials.
    for c in STRUCT + BASE + ['F0_eVatom']:
        means = d.loc[d['T'].eq(T0)].groupby('system')[c].mean()
        require(np.isfinite(means).all(), f'Missing anchor mean: {c}')
        d['delta_'+c] = d[c] - d.system.map(means)
    d['row_id'] = np.arange(len(d))
    return d


def weights(d):
    n = d.groupby('group')['group'].transform('size').to_numpy(float)
    w = 1/n
    return w/w.mean()


def phi(d):
    u = (d['T'].to_numpy(float)-T0)/100.
    return np.column_stack([np.ones(len(d)), u, u*u])


def ridge_solve(a, y, w, penalty, alpha):
    # Augmented least squares avoids forming ill-conditioned normal equations.
    aw = a*np.sqrt(w[:,None]); yw = y*np.sqrt(w)
    return np.linalg.lstsq(np.vstack([aw,np.diag(np.sqrt(alpha*penalty))]),
                           np.concatenate([yw,np.zeros(a.shape[1])]), rcond=None)[0]


class ComponentModel:
    def __init__(self, kind, alpha, redundant=False):
        self.kind, self.alpha, self.redundant = kind, float(alpha), redundant

    def fit(self, d):
        cols = BASE if self.kind == 'baseline_input' else STRUCT if self.kind == 'structure_input' else STRUCT+BASE
        if self.redundant:
            cols = cols + ['F0_eVatom']
        self.cols = ['delta_'+c for c in cols]
        x = d[self.cols].to_numpy(float)
        if self.kind == 'joint_penalized':
            x = np.column_stack([x,phi(d)[:,1:]])
        self.medians = np.nanmedian(x,axis=0)
        require(np.isfinite(self.medians).all(), 'All-missing training feature')
        x = np.where(np.isnan(x),self.medians,x)
        w = weights(d)
        self.mean = np.average(x,axis=0,weights=w)
        self.scale = np.sqrt(np.average((x-self.mean)**2,axis=0,weights=w))
        self.scale[self.scale < 1e-14] = 1.
        x = (x-self.mean)/self.scale
        y = d.dFres_eVatom.to_numpy(float)
        if self.kind in ('factorized','baseline_input','structure_input'):
            states = d.groupby(['system','T'],as_index=False).dFres_eVatom.mean()
            self.b = np.linalg.lstsq(phi(states),states.dFres_eVatom.to_numpy(),rcond=None)[0]
            y = y-phi(d)@self.b
            a = np.column_stack([np.ones(len(d)),x]); p = np.r_[0.,np.ones(x.shape[1])]
        elif self.kind == 'joint_unpenalized':
            a = np.column_stack([phi(d),x]); p = np.r_[np.zeros(3),np.ones(x.shape[1])]
        else:
            a = np.column_stack([np.ones(len(d)),x]); p = np.r_[0.,np.ones(x.shape[1])]
        self.coef = ridge_solve(a,y,w,p,self.alpha)
        return self

    def raw_parts(self, d):
        x = d[self.cols].to_numpy(float)
        if self.kind == 'joint_penalized':
            x = np.column_stack([x,phi(d)[:,1:]])
        x = (np.where(np.isnan(x),self.medians,x)-self.mean)/self.scale
        if self.kind in ('factorized','baseline_input','structure_input'):
            return phi(d)@self.b, self.coef[0]+x@self.coef[1:]
        if self.kind == 'joint_unpenalized':
            return phi(d)@self.coef[:3], x@self.coef[3:]
        return self.coef[0]+x[:,-2:]@self.coef[-2:], x[:,:-2]@self.coef[1:-2]

    def predict(self, d, calibration):
        g,r = self.raw_parts(d)
        ga,ra = self.raw_parts(calibration)
        a = calibration[['system']].copy(); a['g']=ga; a['r']=ra
        a = a.groupby('system')[['g','r']].mean()
        require(set(d.system).issubset(a.index), 'Calibration missing for a test system')
        # Both components separately zero at the material-specific anchor mean.
        g = g-d.system.map(a.g).to_numpy(); r = r-d.system.map(a.r).to_numpy()
        out = d[KEY+['row_id','group','FANC_eVatom','F0_eVatom','dFraw_T0_mean']].copy()
        out['thermal_eVatom']=g; out['correction_eVatom']=r
        out['backbone_eVatom']=out.F0_eVatom+out.dFraw_T0_mean+g
        out['full_eVatom']=out.backbone_eVatom+r
        out['model']=self.kind; out['alpha']=self.alpha
        return out


def state_table(pred):
    meta = ['analysis','fold','model','system','T']
    d=pred.copy()
    d['snapshot_abs_error_eVatom']=abs(d.full_eVatom-d.FANC_eVatom)
    d['snapshot_backbone_abs_error_eVatom']=abs(d.backbone_eVatom-d.FANC_eVatom)
    vals=['FANC_eVatom','F0_eVatom','dFraw_T0_mean','thermal_eVatom','correction_eVatom','backbone_eVatom','full_eVatom',
          'snapshot_abs_error_eVatom','snapshot_backbone_abs_error_eVatom','alpha']
    s=d.groupby(meta,as_index=False)[vals].mean()
    s['n_snapshots']=d.groupby(meta).size().to_numpy()
    s['required_correction_eVatom']=s.FANC_eVatom-s.backbone_eVatom
    s['signed_error_eVatom']=s.full_eVatom-s.FANC_eVatom
    s['state_abs_error_eVatom']=abs(s.signed_error_eVatom)
    s['state_backbone_abs_error_eVatom']=abs(s.backbone_eVatom-s.FANC_eVatom)
    s['benefit_eVatom']=s.state_backbone_abs_error_eVatom-s.state_abs_error_eVatom
    need=s.required_correction_eVatom.to_numpy(); actual=s.correction_eVatom.to_numpy()
    tol=1e-8  # numerical classification tolerance, NOT reference uncertainty
    s['direction_class']=np.select([abs(need)<=tol,abs(actual)<=tol,need*actual<0,abs(actual)>abs(need)+tol],
        ['reference_near_backbone','negligible_correction','opposite_direction','same_direction_overshoot'],
        default='same_direction_under_or_matched')
    s['error_effect']=np.select([s.benefit_eVatom>tol,s.benefit_eVatom<-tol],['improved','worsened'],default='unchanged')
    # Overshoot does not necessarily mean worsening: report both classifications.
    for c in list(s.columns):
        if c.endswith('_eVatom'):
            s[c.replace('_eVatom','_meVatom')]=1000*s[c]
    return s


def score(p):
    z=p.assign(error=p.full_eVatom-p.FANC_eVatom)
    return z.groupby(['system','T']).error.mean().abs().mean()


def tune(train, calibration, kind, grid):
    non=train.loc[~train['T'].eq(T0)]
    anchors=train.loc[train['T'].eq(T0)]
    splits=list(GroupKFold(n_splits=3).split(non,groups=non.group))
    rows=[]
    for alpha in grid:
        preds=[]
        for tr,va in splits:
            fit=pd.concat([anchors,non.iloc[tr]])
            preds.append(ComponentModel(kind,alpha).fit(fit).predict(non.iloc[va],calibration))
        rows.append({'alpha':float(alpha),'inner_state_MAE_eVatom':float(score(pd.concat(preds)))})
    # Exact ties prefer the larger penalty, as stated in SI.
    best=min(rows,key=lambda v:(v['inner_state_MAE_eVatom'],-v['alpha']))['alpha']
    return best,rows


def tagged(p,analysis,fold):
    p=p.copy(); p['analysis']=analysis; p['fold']=fold
    return p


def archived_diagnostics(folder,d):
    frames=[]
    for suffix in ['Ti','Al','Cu']:
        path=folder/f'piml_predictions_{suffix}.csv'
        require(path.exists(),f'Missing {path}')
        old=pd.read_csv(path)
        required=KEY+['FANC_eVatom','F0_eVatom','dFraw_T0_mean','dFres_pred_backbone','dFres_pred_correction','dFres_pred_final','Fhat_final']
        require(set(required).issubset(old),f'{path.name}: missing {set(required)-set(old)}')
        require(np.isfinite(old[[c for c in required if c!='system']]).all().all(),f'{path.name}: nonfinite value')
        require(not old.duplicated(KEY).any(),f'{path.name}: duplicate key')
        match=old.merge(d[KEY+['FANC_eVatom','F0_eVatom','dFraw_T0_mean','row_id','group']],on=KEY,validate='one_to_one',suffixes=('','_source'))
        expected=d.loc[d.system.isin(TI if suffix=='Ti' else [suffix])]
        require(len(match)==len(old)==len(expected),f'{path.name}: key coverage mismatch')
        for c in ['FANC_eVatom','F0_eVatom','dFraw_T0_mean']:
            require(np.allclose(match[c],match[c+'_source'],atol=1e-9,rtol=0),f'{path.name}: input mismatch {c}')
        g=match.dFres_pred_backbone; r=match.dFres_pred_correction
        require(np.allclose(g+r,match.dFres_pred_final,atol=1e-9,rtol=0),'Archived residual components do not sum')
        require(np.allclose(match.F0_eVatom+match.dFraw_T0_mean+g+r,match.Fhat_final,atol=1e-9,rtol=0),'Archived reconstruction mismatch')
        p=match[KEY+['row_id','group','FANC_eVatom','F0_eVatom','dFraw_T0_mean']].copy()
        p['thermal_eVatom']=g; p['correction_eVatom']=r
        p['backbone_eVatom']=p.F0_eVatom+p.dFraw_T0_mean+g
        p['full_eVatom']=match.Fhat_final; p['alpha']=1.; p['model']='retained_factorized'
        frames.append(tagged(p,'archived_convention','retained'))
        # Change the partition convention, never change the full prediction.
        q=p.copy()
        g0=q.loc[q['T'].eq(T0)].groupby('system').thermal_eVatom.mean()
        shift=q.system.map(g0)
        q['thermal_eVatom']-=shift; q['correction_eVatom']+=shift; q['backbone_eVatom']-=shift
        frames.append(tagged(q,'archived_anchor_centered','retained'))
    return pd.concat(frames,ignore_index=True)


def plot_results(states,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for analysis in ['archived_convention','full_ti_fit']:
        subset=states.loc[states.analysis.eq(analysis)&states['T'].gt(T0)]
        fig,axs=plt.subplots(1,5,figsize=(17,3.5),sharey=False)
        for ax,system in zip(axs,SYSTEMS):
            ss=subset.loc[subset.system.eq(system)]
            for name,part in ss.groupby('model'):
                if name in ('baseline_input','structure_input'): continue
                part=part.sort_values('T')
                line,=ax.plot(part['T'],part.correction_meVatom,marker='o',label=name+' applied')
                ax.plot(part['T'],part.required_correction_meVatom,ls='--',color=line.get_color(),label=name+' required')
            ax.axhline(0,color='grey',lw=.5); ax.set_title(system); ax.set_xlabel('T (K)')
        axs[0].set_ylabel('Correction (meV/atom)'); axs[-1].legend(fontsize=6)
        fig.suptitle(analysis+'; Ti full-fit results are descriptive')
        fig.tight_layout(); fig.savefig(out/f'{analysis}_components.pdf'); fig.savefig(out/f'{analysis}_components.png',dpi=160); plt.close(fig)
    sub=states.loc[states.analysis.eq('outer_external_sensitivity')&states['T'].gt(T0)]
    if len(sub):
        fig,axs=plt.subplots(1,2,figsize=(9,3.6))
        for ax,s in zip(axs,['Al','Cu']):
            for model,v in sub.loc[sub.system.eq(s)&sub.model.isin(MODELS[2:])].groupby('model'):
                z=v.groupby('T').benefit_meVatom.agg(['mean','min','max'])
                line,=ax.plot(z.index,z['mean'],marker='o',label=model)
                ax.fill_between(z.index,z['min'],z['max'],alpha=.15,color=line.get_color())
            ax.axhline(0,color='grey',lw=.7); ax.set_title(s); ax.set_xlabel('T (K)')
        axs[0].set_ylabel('State error reduction (meV/atom)'); axs[1].legend(fontsize=7)
        fig.suptitle('Across omitted Ti states: range is sensitivity, not confidence interval')
        fig.tight_layout(); fig.savefig(out/'external_sensitivity.pdf'); fig.savefig(out/'external_sensitivity.png',dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--archive-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['audit','full'],default='full')
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    require(not args.output.exists(), 'Output directory exists; use a new directory to avoid overwriting a run')
    d=load_data(args.data); out=args.output; out.mkdir(parents=True)
    d.groupby(['system','T']).size().rename('n_snapshots').to_csv(out/'input_state_counts.csv')
    d[KEY+['row_id','group']].to_csv(out/'row_keys.csv',index=False)
    archive=None; allpred=[]; searches=[]; splits=[]; checks=[]
    if args.archive_dir:
        archive=archived_diagnostics(args.archive_dir,d); allpred.append(archive)
    ti=d.loc[d.system.isin(TI)]; ext=d.loc[~d.system.isin(TI)]
    cal=d.loc[d['T'].eq(T0)]; tical=cal.loc[cal.system.isin(TI)]
    # Old production model has redundant delta F0 and fixed alpha=1.
    legacy=ComponentModel('factorized',1.,redundant=True).fit(ti).predict(d,cal)
    legacy['model']='retained_specification_refit'
    allpred.append(tagged(legacy,'retained_refit','full'))
    if archive is not None:
        old=archive.loc[archive.analysis.eq('archived_convention')]
        m=legacy.merge(old[KEY+['full_eVatom']],on=KEY,suffixes=('','_old'),validate='one_to_one')
        for s,v in m.groupby('system'):
            err=float(abs(v.full_eVatom-v.full_eVatom_old).max())
            checks.append({'check':'retained_prediction_max_difference','system':s,'value_eVatom':err,'pass':err<1e-8})
    if args.mode=='full':
        groups=sorted(ti.loc[ti['T'].gt(T0),'group'].unique())
        for outer,group in enumerate(groups):
            print(f'Outer split {outer+1}/{len(groups)}: {group}',flush=True)
            train=ti.loc[~ti.group.eq(group)]; test=ti.loc[ti.group.eq(group)]
            for g in sorted(ti.group.unique()):
                splits.append({'fold':group,'group':g,'role':'outer_test' if g==group else 'calibration_train' if g.endswith('__300') else 'outer_train'})
            # Save exact inner assignments; anchors are always in every training set.
            non=train.loc[train['T'].gt(T0)]
            for inner,(itr,iva) in enumerate(GroupKFold(3).split(non,groups=non.group)):
                for role,part in [('inner_train',non.iloc[itr]),('inner_validation',non.iloc[iva]),('inner_calibration',train.loc[train['T'].eq(T0)])]:
                    for g in sorted(part.group.unique()):
                        splits.append({'fold':group,'inner':inner,'group':g,'role':role})
            for kind in MODELS:
                a,records=tune(train,tical,kind,GRID)
                searches.extend(dict(v,fold=group,model=kind,selected=v['alpha']==a) for v in records)
                model=ComponentModel(kind,a).fit(train)
                allpred.append(tagged(model.predict(test,tical),'nested_outer',group))
                allpred.append(tagged(model.predict(ext,cal),'outer_external_sensitivity',group))
        for kind in MODELS:
            a,records=tune(ti,tical,kind,GRID)
            searches.extend(dict(v,fold='full_ti_selection',model=kind,selected=v['alpha']==a) for v in records)
            allpred.append(tagged(ComponentModel(kind,a).fit(ti).predict(d,cal),'full_ti_fit','full'))
    pred=pd.concat(allpred,ignore_index=True)
    require(np.allclose(pred.full_eVatom,pred.backbone_eVatom+pred.correction_eVatom,atol=1e-10,rtol=0),'Component closure failure')
    pred.to_csv(out/'snapshot_components.csv',index=False)
    states=state_table(pred); states.to_csv(out/'state_diagnostics.csv',index=False)
    records=[]
    for (analysis,model),v in states.groupby(['analysis','model']):
        for scope in ['all_temperatures','non_anchor']:
            v1=v if scope=='all_temperatures' else v.loc[v['T'].gt(T0)]
            domains={'Ti':TI,'Al':['Al'],'Cu':['Cu']}
            for domain,systems in domains.items():
                z=v1.loc[v1.system.isin(systems)]
                if len(z)==0: continue
                # Do not pool the correlated fold sensitivity runs into a performance score.
                if analysis=='outer_external_sensitivity': continue
                records.append(dict(analysis=analysis,model=model,scope=scope,domain=domain,n_states=len(z),
                    state_MAE_meVatom=z.state_abs_error_meVatom.mean(),
                    snapshot_MAE_meVatom=z.snapshot_abs_error_meVatom.mean(),
                    backbone_state_MAE_meVatom=z.state_backbone_abs_error_meVatom.mean(),
                    backbone_snapshot_MAE_meVatom=z.snapshot_backbone_abs_error_meVatom.mean()))
    metrics=pd.DataFrame(records); metrics.to_csv(out/'metrics.csv',index=False)
    if args.mode=='full':
        expected={'baseline_input':4.253,'structure_input':1.327,'factorized':1.041,'joint_penalized':.955,'joint_unpenalized':.916}
        for k,target in expected.items():
            val=metrics.loc[metrics.analysis.eq('nested_outer')&metrics.model.eq(k)&metrics.scope.eq('non_anchor'),'state_MAE_meVatom'].iloc[0]
            checks.append(dict(check='SI_rounded_nested_MAE',model=k,value_meVatom=val,expected_meVatom=target,pass_=abs(val-target)<.0006))
        v=states.loc[states.analysis.eq('outer_external_sensitivity')&states['T'].gt(T0)]
        rows=[]
        for key,z in v.groupby(['model','system','T']):
            row=dict(zip(['model','system','T'],key)); row['n_overlapping_fits']=len(z)
            for c in ['thermal_meVatom','correction_meVatom','signed_error_meVatom','benefit_meVatom']:
                row.update({c+'_'+stat:getattr(z[c],stat)() for stat in ['mean','std','min','max']})
            row['fraction_improved']=float((z.benefit_meVatom>1e-5).mean())
            rows.append(row)
        pd.DataFrame(rows).to_csv(out/'external_fold_sensitivity.csv',index=False)
        pd.DataFrame(searches).to_csv(out/'hyperparameter_search.csv',index=False)
        pd.DataFrame(splits).to_csv(out/'split_manifest.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'reproduction_checks.csv',index=False)
    import sklearn
    manifest={'input':str(args.data.resolve()),'sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'mode':args.mode,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
        'alpha_grid':GRID.tolist(),'anchor_K':T0,'energy_unit':'eV/atom','feature_columns':STRUCT+BASE,
        'interpretation':'Retrospective diagnostics; full-Ti fitted errors are descriptive; external fold ranges are not confidence intervals.',
        'new_component_convention':'g(T)-g(T0), r(x)-mean_anchor(r); archived_convention preserves original output allocation.',
        'warnings':[]}
    if checks and any(not c.get('pass',c.get('pass_',False)) for c in checks):
        manifest['warnings'].append('One or more reproduction checks failed. Do not substitute these results into the manuscript before reconciliation.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if not args.no_plots: plot_results(states,out)
    print(metrics.to_string(index=False))
    print('Written:',out)
    for warning in manifest['warnings']: print('WARNING:',warning)

if __name__=='__main__':
    main()
