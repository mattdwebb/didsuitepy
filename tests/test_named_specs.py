from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from didsuitepy import didsuite

FIX=Path(__file__).parent/'fixtures/cdh'
def data(): return pd.read_csv(FIX/'weighted.csv')
ARGS=dict(y='y',time='time',cluster='state',gvar='g')

def test_named_covariates_share_verified_assignments():
    specs={'unadjusted':{'estimator':'cdh','options':{'effects':2}},
           'adjusted':{'estimator':'dch','covariates':['x1','x2'],'options':{'effects':2}}}
    first=didsuite(data(),specifications=specs,inference='full',ri_reps=5,seed=721,**ARGS)
    again=didsuite(data(),specifications=specs,inference='full',ri_reps=5,seed=721,**ARGS)
    assert list(first.summary.model)==['unadjusted','adjusted']
    assert first.summary.ri_shared.all()
    assert first.assignments['unadjusted'] is first.assignments['adjusted']
    assert first.assignments['unadjusted'].rows==again.assignments['unadjusted'].rows
    for name,spec in specs.items():
        single=didsuite(data(),estimators=spec['estimator'],covariates=spec.get('covariates',()),
            estimator_options={spec['estimator']:spec['options']},inference='full',
            assignments=first.assignments[name],**ARGS)
        for field in ['estimate','native_se','jackknife_se','ri_beta_p','ri_t_native_p']:
            assert first.summary.loc[first.summary.model==name,field].iloc[0]==pytest.approx(single.summary[field].iloc[0],abs=1e-12)

def test_sample_changes_are_reported_and_do_not_share():
    d=data(); d.loc[d.state==8,'x1']=np.nan
    specs={'all':{'estimator':'cdh'},'complete':{'estimator':'cdh','covariates':['x1']}}
    result=didsuite(d,specifications=specs,inference='ri_beta',ri_reps=3,seed=12,**ARGS)
    assert not result.summary.ri_shared.any()
    assert result.sample_diagnostics.iloc[1].clusters_removed_from_first==['8']
    assert result.sample_diagnostics.iloc[1].missing_rows_removed>0
    assert not result.sample_diagnostics.iloc[1].same_sample_as_first
    with pytest.raises(ValueError,match='missing values'):
        didsuite(d,estimators='cdh',covariates=['x1'],inference='point',**ARGS)
    a=result.assignments['all']
    with pytest.raises(ValueError,match='cannot be shared'):
        didsuite(d,specifications=specs,inference='ri_beta',assignments=a,**ARGS)

def test_explicit_samples_and_bad_names():
    d=data(); mask=d.state!=8
    result=didsuite(d,specifications={'trimmed':{'estimator':'cdh','sample':mask}},inference='point',**ARGS)
    assert result.summary.sample_nobs.iloc[0]==int(mask.sum())
    with pytest.raises(ValueError,match='Boolean'):
        didsuite(d,specifications={'bad':{'estimator':'cdh','sample':list(range(len(d)))}},**ARGS)
    with pytest.raises(ValueError,match='specification keys'):
        didsuite(d,specifications={'bad':{'estimator':'cdh','typo':True}},**ARGS)

@pytest.mark.integration
def test_csdid_ra_dripw_named_comparison():
    d=data();draws=pd.read_csv(FIX/'assignments.csv',header=None).to_numpy()[:3]
    specs={'CSDID_RA':{'estimator':'csdid','covariates':['x1','x2'],'options':{'method':'reg'}},
           'CSDID_DRIPW':{'estimator':'csdid','covariates':['x1','x2'],'options':{'method':'dripw'}}}
    result=didsuite(d,specifications=specs,inference='full',assignments=draws,**ARGS)
    assert (result.summary.status=='PASS').all(),result.summary.failure_reason.to_list()
    assert result.summary.ri_shared.all()
    assert result.summary.assignment_hash.nunique()==1

@pytest.mark.parametrize('difference',['complete_cases','support'])
def test_colliding_hash_buckets_require_full_identity(monkeypatch,difference):
    from didsuitepy import models
    monkeypatch.setattr(models,'_bucket_hash',lambda value:'0'*64)
    frame=data()
    first={'estimator':'cdh','options':{'effects':1}}
    if difference=='complete_cases':
        # Remove one individual, preserving every cluster, cohort, and period.
        frame.loc[0,'x1']=np.nan
        second={'estimator':'cdh','covariates':['x1'],'options':{'effects':1}}
    else:
        second={'estimator':'cdh','options':{'effects':2}}
    specs={'first':first,'second':second,'second_copy':dict(second)}
    result=didsuite(frame,specifications=specs,inference='ri_beta',ri_reps=19,seed=721,**ARGS)
    assert result.summary.status.eq('PASS').all()
    assert result.sample_diagnostics.nclusters.eq(8).all()
    assert result.assignments['first'] is not result.assignments['second']
    assert result.assignments['second'] is result.assignments['second_copy']
    assert result.assignments['first'].rows!=result.assignments['second'].rows
    assert result.summary.ri_shared.tolist()==[False,True,True]
    with pytest.raises(ValueError,match='cannot be shared'):
        didsuite(frame,specifications=specs,inference='ri_beta',
                 assignments=result.assignments['first'],**ARGS)
