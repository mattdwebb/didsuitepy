"""Explicit method outcomes and input-versus-estimation sample diagnostics."""
import pandas as pd
from .data import COHORT

STATUS_CODES={'PASS':0,'NOT_REQUESTED':1,'NATIVE_UNAVAILABLE':2,'UNSUPPORTED':3,
              'IDENTIFICATION_FAILURE':4,'NUMERICAL_FAILURE':5}

def add_diagnostics(result,prepared,requested):
    rows=[]
    frame=prepared.data
    for index,summary in result.summary.iterrows():
        name=summary.estimator; detail=result.details[name]
        full=detail.get('point')
        sample={'input_nobs':len(frame),'input_nclusters':frame[prepared.cluster].nunique(),
                'n_control_clusters':frame.loc[frame[COHORT]==0,prepared.cluster].nunique(),
                'periods':sorted(frame[prepared.time].unique().tolist()),
                'cohorts':sorted(set(prepared.cohorts)-{0.0}),
                'estimation_nobs':summary.nobs,'estimation_nclusters':summary.nclusters,
                'comparison_support':full.get('support') if full else None}
        detail['sample_diagnostics']=sample
        for field in ('input_nobs','input_nclusters','n_control_clusters'):
            result.summary.loc[index,field]=sample[field]
        for method in ('point','native','jackknife','ri_beta','ri_t_native'):
            reason=''
            if method=='point':
                status='PASS' if full else summary.status
                reason=summary.failure_reason or '' if not full else ''
            elif method not in requested:status='NOT_REQUESTED'
            elif not full:
                status=summary.status;reason=summary.failure_reason or ''
            else:
                outcome=detail['methods'].get(method,{})
                status=outcome.get('status','NUMERICAL_FAILURE')
                reason=outcome.get('reason',outcome.get('failure_reason',''))
                if status=='UNSUPPORTED' and method in ('native','ri_t_native'):
                    status='NATIVE_UNAVAILABLE'
            # Invalid input is normally rejected before estimation; if a backend
            # rejects its options, retain the detailed text under unsupported.
            if status=='INVALID_INPUT':status='UNSUPPORTED'
            if status not in STATUS_CODES:status='NUMERICAL_FAILURE'
            code=STATUS_CODES[status]
            rows.append(dict(estimator=name,method=method,status_code=code,status=status,reason=reason))
            result.summary.loc[index,method+'_status']=status
            result.summary.loc[index,method+'_status_code']=code
        jk=detail['methods'].get('jackknife',{})
        result.summary.loc[index,'jackknife_changed_support_deletions']=sum(x is True for x in jk.get('support_changed',[]))
    result.diagnostics=pd.DataFrame(rows)
    return result
