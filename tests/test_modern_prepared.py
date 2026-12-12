import numpy as np
import pytest
from didsuitepy.data import prepare
from didsuitepy import adapters
from didsuitepy.prepared import make_evaluator,PreparationContext
from didsuitepy.assignments import assignment_set
from didsuitepy.inference import randomized,jackknife
from test_contract import fixture

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('name,options,window',[
    ('csdid',{'method':'reg'},None),('csdid',{'method':'dripw'},None),
    ('csdid',{'method':'reg','aggregation_weights':'comparison'},None),
    ('csdid',{'method':'dripw','aggregation_weights':'comparison'},None),
    ('lpdid',{},(0,1)),('stacked',{},(-1,1))])
def test_prepared_every_deletion_and_hit(name,options,window):
    p=prepare(fixture(),y='y',time='year',cluster='state',gvar='g',covariates=['x'],
              unit='id' if name=='lpdid' else None,data_mode='panel' if name=='lpdid' else 'rcs')
    e=make_evaluator(name,p,options,window)
    fresh=lambda q,n: adapters.fit(name,q,options,native=n,event_window=window)
    point=e(p,False)
    a=jackknife(p,e,point['estimate'],full_support=point.get('support'))
    b=jackknife(p,fresh,point['estimate'],full_support=point.get('support'))
    assert a['status']==b['status']=='PASS'
    np.testing.assert_allclose(a['delete_estimates'],b['delete_estimates'],atol=2e-10,rtol=0)
    assert a['support_changed']==b['support_changed']
    for null in (0,.5):
        draws=assignment_set(p.cohorts,units=p.units,reps=9,seed=83)
        x=randomized(p,e,draws,['ri_beta','ri_t_native'],null=null)
        y=randomized(p,fresh,draws,['ri_beta','ri_t_native'],null=null)
        for m in x:
            assert x[m]['status']==y[m]['status']=='PASS'
            assert x[m]['hits']==y[m]['hits']
            assert x[m]['p']==y[m]['p']
            np.testing.assert_allclose(x[m]['statistics'],y[m]['statistics'],atol=2e-10,rtol=0)


def test_shared_preparation_cannot_cross_samples():
    p=prepare(fixture(),y='y',time='year',cluster='state',gvar='g')
    c=PreparationContext(p)
    a=make_evaluator('twfe',p,{},context=c); b=make_evaluator('did2s',p,{},context=c)
    assert a.counts is b.counts
    with pytest.raises(ValueError,match='different sample'):
        make_evaluator('twfe',p.sharp_null_adjusted(.5),{},context=c)


@pytest.mark.parametrize('order',[('did2s','bjs'),('bjs','did2s')])
def test_compatible_raw_moments_shared_with_distinct_native_variances(order):
    p=prepare(fixture(),y='y',time='year',cluster='state',gvar='g',covariates=['x'])
    c=PreparationContext(p,share_linear=True)
    evaluators=[make_evaluator(name,p,{},context=c) for name in order]
    for e in evaluators:
        e(p,False)
        expected=adapters.fit(e.name,p,{},native=True)
        actual=e(p,True)
        assert actual['estimate']==pytest.approx(expected['estimate'],abs=1e-11)
        assert actual['native_se']==pytest.approx(expected['native_se'],abs=1e-11)
    did2s=next(e.design for e in evaluators if e.name=='did2s')
    bjs=next(e.design for e in evaluators if e.name=='bjs')
    second=evaluators[1].design
    if order[1]=='bjs':
        assert second._bjs_moments[0] is c.linear_moments._value[2]
    else:
        assert second.zsum is c.linear_moments._value[2]
    # Two estimators keep their own variance calculations and target definitions.
    assert did2s.kind=='did2s' and bjs.kind=='bjs'
    changed=p.sharp_null_adjusted(.3)
    key=c.linear_moments._key
    bad=list(key);bad[0]=key[0]+.1
    assert c.linear_moments.get(bad) is None
