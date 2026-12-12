"""Prepared inference must reproduce every required refit, not just its SE."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from didsuitepy import adapters, didsuite
from didsuitepy.data import prepare
from didsuitepy.assignments import assignment_set
from didsuitepy.inference import jackknife, randomized
from didsuitepy.prepared import make_evaluator
from didsuitepy.errors import IdentificationError

FIX = Path(__file__).parent / 'fixtures/cdh'


def prepared(weighted=False, singleton=False):
    d = pd.read_csv(FIX / ('single_cohorts.csv' if singleton else 'weighted.csv'))
    if weighted:
        d['weight'] = 1 + np.arange(len(d)) % 7 / 3
    return prepare(d, y='y', time='time', cluster='state', gvar='g',
                   covariates=['x1', 'x2'], weights='weight' if weighted else None,
                   data_mode='rcs')


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('singleton', [False, True])
@pytest.mark.parametrize('control', ['never', 'not_yet'])
def test_cdh_cached_matches_all_deleted_and_randomized_native_results(weighted, singleton, control):
    p = prepared(weighted, singleton)
    options = {'effects': 3, 'control_group': control}
    evaluate = make_evaluator('cdh', p, options)
    reference = lambda q, n: adapters.fit('cdh', q, options, native=n)
    point = evaluate(p, False)
    assert point == reference(p, False)
    a = jackknife(p, evaluate, point['estimate'], full_support=point['support'])
    b = jackknife(p, reference, point['estimate'], full_support=point['support'])
    assert a == b
    for null in (0, .7):
        draws = assignment_set(p.cohorts, units=p.units, reps=9, seed=187)
        fast = randomized(p, evaluate, draws, ['ri_beta', 'ri_t_native'], null=null)
        fresh = randomized(p, reference, draws, ['ri_beta', 'ri_t_native'], null=null)
        assert fast == fresh


def test_cdh_group_period_compilation_occurs_once_without_microdata_refits(monkeypatch):
    from didsuitepy import cdh
    calls = []
    original = cdh.compile_cells
    def counted(p):
        calls.append(p)
        return original(p)
    monkeypatch.setattr(cdh, 'compile_cells', counted)
    p = prepared(True)
    result = didsuite(p.data.drop(columns=['__didsuite_cohort__', '__didsuite_treatment__']),
                     y='y', time='time', cluster='state', gvar='g', weights='weight',
                     covariates=['x1','x2'], estimators='cdh', inference='full', ri_reps=9,
                     estimator_options={'cdh': {'effects': 3}})
    assert result.summary.iloc[0].status == 'PASS'
    assert len(calls) == 1


def test_fused_ri_uses_one_estimate_and_retains_point_on_native_failure():
    p = prepared()
    draws = assignment_set(p.cohorts, units=p.units, reps=9, seed=117)
    count = []
    def evaluator(q, native):
        count.append(native)
        return {'estimate': 1 + float(np.dot(q.cohorts, np.arange(len(q.units)))), 'native_se': 2.}
    result = randomized(p, evaluator, draws, ['ri_beta','ri_t_native'])
    assert len(count) == 10 and all(count)
    assert result['ri_beta']['hits'] == result['ri_t_native']['hits']
    count.clear()
    def fail_native(q, native):
        if native:
            raise IdentificationError('test variance failure')
        return evaluator(q, False)
    result = randomized(p, fail_native, draws, ['ri_beta','ri_t_native'])
    assert result['ri_beta']['status'] == 'PASS'
    assert result['ri_t_native']['status'] == 'IDENTIFICATION_FAILURE'
    assert len(count) == 10


def test_prepared_objects_never_reuse_other_sample_outcomes_or_options():
    p = prepared()
    cached = make_evaluator('cdh', p, {'effects': 3})
    cached(p, False)
    q = p.sharp_null_adjusted(.7)
    assert cached(q, True) == adapters.fit('cdh', q, {'effects': 3}, native=True)
    other = make_evaluator('cdh', p, {'effects': 1})
    view = other.reassigned(p, tuple(reversed(p.cohorts)))
    assert cached(view, True) == adapters.fit('cdh', view, {'effects': 3}, native=True)


def test_observed_reuse_is_isolated_from_mutable_results_and_other_assignments():
    p=prepared()
    cached=make_evaluator('cdh',p,{'effects':3})
    first=cached(p,True)
    first['native_p']=-1
    first['events'][0]['estimate']=1e6
    cached(cached.reassigned(p,tuple(reversed(p.cohorts))),True)
    assert cached(p,True)==adapters.fit('cdh',p,{'effects':3},native=True)


def test_missing_prepared_backend_retains_unsupported_status(monkeypatch):
    from didsuitepy import prepared as module
    original=module.importlib.import_module
    def missing(name,*args,**kwargs):
        if name=='fasttwfepy':
            raise ModuleNotFoundError('backend unavailable',name=name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(module.importlib,'import_module',missing)
    d=pd.read_csv(FIX/'weighted.csv')
    result=didsuite(d,y='y',time='time',cluster='state',gvar='g',estimators='twfe')
    assert result.summary.iloc[0].status=='UNSUPPORTED'
    assert 'fasttwfepy' in result.summary.iloc[0].failure_reason


@pytest.mark.parametrize('name', ['twfe','did2s','bjs','flex','undid','didint'])
def test_prepared_legacy_all_deletions_preserve_metadata_and_support(name):
    pytest.importorskip(adapters.PACKAGES[name])
    p = prepared(singleton=True)
    fast = make_evaluator(name, p, {})
    point = fast(p, False)
    reference = lambda q, n: adapters.fit(name, q, {}, native=n)
    for cluster in p.units:
        reduced = fast.without_cluster(p, cluster)
        a = fast(reduced, False)
        b = reference(p.without_cluster(cluster), False)
        assert a['estimate'] == pytest.approx(b['estimate'], abs=2e-10)
        for key in ('support','cells_used','cells_eligible','nobs','nclusters','cohorts_used','target_label'):
            assert a.get(key) == b.get(key)
    jk = jackknife(p, fast, point['estimate'], full_support=point.get('support'))
    assert jk['jackknife_df'] == len(p.units)-1
    assert len(jk['delete_estimates']) == len(p.units)


def test_flex_ill_conditioned_deletions_use_canonical_fallback():
    pytest.importorskip('fastflexpy')
    p = prepared(singleton=True)
    p.data['x2'] = p.data['x1'] + 1e-8 * np.random.default_rng(71).normal(size=len(p.data))
    fast = make_evaluator('flex', p, {})
    fast(p, False)
    assert not fast.flex_delete_safe
    for cluster in p.units:
        a = fast(fast.without_cluster(p, cluster), False)
        b = adapters.fit('flex', p.without_cluster(cluster), {})
        assert a['estimate'] == b['estimate']
