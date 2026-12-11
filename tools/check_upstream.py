"""Verify frozen oracles or compare genuinely executed upstream CDH estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd
from didsuitepy import didsuite

ROOT=Path(__file__).resolve().parents[1]

def verify_fixtures():
    checked=[]
    for family in ('cdh','didint_common'):
        folder=ROOT/'tests/fixtures'/family
        provenance=json.loads((folder/'provenance.json').read_text())
        for name,expected in provenance['sha256'].items():
            content=(folder/name).read_bytes().replace(b'\r\n',b'\n')
            actual=hashlib.sha256(content).hexdigest()
            if actual!=expected:raise RuntimeError(f'{family}/{name}: fixture hash mismatch')
            checked.append(f'{family}/{name}')
    return checked

def sources(output):
    pins=json.loads((ROOT/'tools/upstream-pins.json').read_text())
    rows=[]
    for name,entry in pins.items():
        url=f"https://api.github.com/repos/{entry['repository']}/commits/HEAD"
        request=urllib.request.Request(url,headers={'User-Agent':'didsuite-upstream-check','Accept':'application/vnd.github+json'})
        with urllib.request.urlopen(request,timeout=60) as response:latest=json.load(response)['sha']
        rows.append(dict(estimator=name,repository=entry['repository'],pinned_commit=entry['commit'],latest_commit=latest,
                         source_changed=latest!=entry['commit'],numeric_status='PENDING_R_COMPARATOR' if name=='cdh' else 'NOT_EXECUTED_JULIA_RUNTIME_REQUIRED'))
    output.mkdir(parents=True,exist_ok=True)
    (output/'upstream-sources.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows

def compare(oracle,output,commit,tolerance=2e-8):
    output.mkdir(parents=True,exist_ok=True)
    reference=pd.read_csv(oracle)
    required={'design','adjusted','effects','deletion','estimate','native_se'}
    if not required.issubset(reference):raise ValueError('upstream CSV is missing comparator columns')
    keys=['design','adjusted','effects','deletion']
    if reference.duplicated(keys).any():raise ValueError('upstream CSV contains duplicate cases')
    expected={(design,adjusted,effects,deletion) for design in ('common','staggered','single_cohorts')
              for adjusted in (0,1) for effects in (1,2,3) for deletion in range(9)}
    observed=set(reference[keys].itertuples(index=False,name=None))
    if observed!=expected:raise ValueError(f'expected 162 upstream cases, missing={expected-observed}, extra={observed-expected}')
    rows=[];full_jackknife={}
    for case in reference.itertuples(index=False):
        frame=pd.read_csv(ROOT/'tests/fixtures/cdh'/f'{case.design}.csv')
        if case.deletion:frame=frame.loc[frame.state!=case.deletion]
        result=didsuite(frame,y='y',time='time',cluster='state',gvar='g',estimators='cdh',
                        covariates=['x1','x2'] if case.adjusted else (),inference='standard' if case.deletion==0 else 'native',
                        estimator_options={'cdh':{'effects':int(case.effects)}}).summary.iloc[0]
        if case.deletion==0:full_jackknife[(case.design,case.adjusted,case.effects)]=float(result.jackknife_se)
        for field in ('estimate','native_se'):
            actual=float(result[field]);upstream=float(getattr(case,field));gap=abs(actual-upstream)
            rows.append(dict(design=case.design,adjusted=case.adjusted,effects=case.effects,deletion=case.deletion,
                             quantity=field,python=actual,upstream=upstream,abs_gap=gap,pass_check=bool(np.isfinite(gap) and gap<=tolerance)))
    for key,group in reference.groupby(['design','adjusted','effects']):
        deleted=group.loc[group.deletion>0,'estimate'].to_numpy(dtype=float)
        upstream=float(np.sqrt((len(deleted)-1)/len(deleted)*np.sum((deleted-deleted.mean())**2)))
        actual=full_jackknife[key];gap=abs(actual-upstream)
        rows.append(dict(design=key[0],adjusted=key[1],effects=key[2],deletion=0,
                         quantity='jackknife_se',python=actual,upstream=upstream,abs_gap=gap,
                         pass_check=bool(np.isfinite(gap) and gap<=tolerance)))
    differences=pd.DataFrame(rows);differences.to_csv(output/'numeric-differences.csv',index=False)
    status='PASS' if differences.pass_check.all() else 'NUMERICAL_DRIFT'
    report={'status':status,'upstream_commit':commit,'engine':'; '.join(sorted(reference.engine.unique())) if 'engine' in reference else 'frozen official reference',
            'quantities':len(differences),'max_abs_gap':float(differences.abs_gap.max()),'tolerance':tolerance,
            'failed_quantities':int((~differences.pass_check).sum()),
            'action':'Inspect numeric-differences.csv; reproduce the exact upstream commit with tools/live_cdh_oracle.R. Do not regenerate frozen fixtures until the change is reviewed.'}
    (output/'numeric-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    source_file=output/'upstream-sources.json'
    if source_file.exists():
        records=json.loads(source_file.read_text())
        for record in records:
            if record['estimator']=='cdh' and record['latest_commit']==commit:
                record['numeric_status']=status
                record['numerical_report']='numeric-summary.json'
        source_file.write_text(json.dumps(records,indent=2)+'\n')
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['pinned','sources','latest'])
    parser.add_argument('--output',type=Path,default=Path('upstream-results'))
    parser.add_argument('--oracle',type=Path)
    parser.add_argument('--upstream-commit')
    args=parser.parse_args()
    if args.mode=='pinned':print(json.dumps({'status':'FIXTURE_HASHES_VERIFIED','files':verify_fixtures()},indent=2));return
    if args.mode=='sources':print(json.dumps(sources(args.output),indent=2));return
    if args.oracle is None or args.upstream_commit is None:parser.error('latest requires --oracle and --upstream-commit')
    report=compare(args.oracle,args.output,args.upstream_commit)
    print(json.dumps(report,indent=2))
    if report['status']!='PASS':sys.exit(1)

if __name__=='__main__':main()
