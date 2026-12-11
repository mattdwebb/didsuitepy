import math
import numpy as np
import pandas as pd
from pathlib import Path
import pytest
from didsuitepy import didsuite
from didsuitepy import adapters
from didsuitepy.data import prepare
from test_contract import fixture

@pytest.mark.integration
@pytest.mark.parametrize('name',['cdh','stacked','lpdid'])
def test_dynamic_rows_and_each_deletion_are_genuine(name):
    frame=fixture()
    args=dict(y='y',time='year',cluster='state',gvar='g',covariates=['x'])
    options={'effects':2} if name=='cdh' else {'event_window':(-1,1)}
    if name=='lpdid':args.update(unit='id',data_mode='panel')
    result=didsuite(frame,**args,estimators=name,estimator_options={name:options},event_study=True)
    assert result.summary.status.iloc[0]=='PASS'
    p=prepare(frame,**args)
    window=options.get('event_window');opts={k:v for k,v in options.items() if k!='event_window'}
    official=adapters.fit(name,p,opts,native=True,event_window=window)
    expected={e['event_time']:e for e in official['events']}
    for _,row in result.events.iterrows():
        assert row.estimate==pytest.approx(expected[row.event_time]['estimate'],abs=1e-12)
        if row.event_time==-1:
            assert row.status_code==3 and math.isnan(row.native_ll)
            continue
        assert row.native_se==pytest.approx(expected[row.event_time]['native_se'],abs=1e-12)
        deleted=[]
        for cluster in frame.state.unique():
            d=adapters.fit(name,p.without_cluster(cluster),opts,native=False,event_window=window)
            deleted.append(next(e['estimate'] for e in d['events'] if e['event_time']==row.event_time))
        se=math.sqrt(7/8*sum((np.array(deleted)-np.mean(deleted))**2))
        assert row.jackknife_se==pytest.approx(se,abs=1e-12)
        assert row.n_treated_clusters==4
        assert row.jackknife_df==7

def test_unsupported_events_are_explicit_and_named_output_is_preserved():
    frame=fixture()
    result=didsuite(frame,y='y',time='year',cluster='state',gvar='g',specifications={
        'dynamic':{'estimator':'cdh','options':{'effects':2}},'pooled':{'estimator':'twfe'}},event_study=True)
    assert result.events.model.unique().tolist()==['dynamic']
    assert result.details['pooled']['event_status']['status']=='UNSUPPORTED'
    ordinary=didsuite(frame,y='y',time='year',cluster='state',gvar='g',estimators='cdh')
    with pytest.raises(ValueError,match='event_study=True'):ordinary.plot_events()

@pytest.mark.integration
def test_unidentified_pooled_lp_target_keeps_shorter_horizons():
    frame=fixture()
    args=dict(y='y',time='year',cluster='state',gvar='g',unit='id',data_mode='panel')
    result=didsuite(frame,**args,estimators='lpdid',event_study=True,
                   estimator_options={'lpdid':{'event_window':(-1,12)}})
    assert result.summary.status.iloc[0]=='IDENTIFICATION_FAILURE'
    assert len(result.events)==14
    assert result.events.query('event_time==0').status_code.iloc[0]==0
    assert result.events.query('event_time==12').status_code.iloc[0]==1
    short=didsuite(frame,**args,estimators='lpdid',event_study=True,
                  estimator_options={'lpdid':{'event_window':(0,0)}})
    left=result.events.query('event_time==0').iloc[0]
    right=short.events.iloc[0]
    for field in ('estimate','native_se','jackknife_se'):
        assert left[field]==pytest.approx(right[field],abs=1e-12)

def test_cdh_requested_grid_keeps_unavailable_horizons():
    result=didsuite(fixture(),y='y',time='year',cluster='state',gvar='g',
        estimators='cdh',event_study=True,estimator_options={'cdh':{'effects':13}})
    assert result.summary.status.iloc[0]=='PASS'
    assert result.events.event_time.tolist()==list(range(13))
    tail=result.events.query('event_time==12').iloc[0]
    assert tail.status_code==1 and tail.n_treated_clusters==0

def test_zero_native_horizon_variance_is_not_a_degenerate_interval():
    frame=pd.read_csv(Path(__file__).parent/'fixtures/cdh/weighted.csv')
    frame['y']=(frame.time>=2004)*frame.state**2
    result=didsuite(frame,y='y',time='time',cluster='state',gvar='g',estimators='cdh',
                   estimator_options={'cdh':{'effects':3}},event_study=True)
    assert result.summary.native_se.iloc[0]>0
    zero=result.events.query('event_time==0').iloc[0]
    assert zero.native_status=='UNAVAILABLE' and math.isnan(zero.native_ll)
