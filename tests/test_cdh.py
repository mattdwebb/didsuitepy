from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pytest
from didsuitepy import didsuite

FIX=Path(__file__).parent/'fixtures/cdh'


@pytest.mark.parametrize('selection', ['cdh', 'dch'])
@pytest.mark.parametrize('option_key', ['cdh', 'dch'])
def test_dch_alias_preserves_estimates_deletions_and_randomization(selection, option_key):
    d = pd.read_csv(FIX/'weighted.csv')
    draws = pd.read_csv(FIX/'assignments.csv', header=None).to_numpy()
    options = {option_key: {'effects': 3}}
    f = didsuite(d, y='y', time='time', cluster='state', gvar='g',
                 covariates=['x1', 'x2'], estimators=selection, inference='full',
                 assignments=draws, estimator_options=options)
    ref = pd.read_csv(FIX/'inference_reference.csv').query('setting==1').iloc[0]
    row = f.summary.iloc[0]
    assert row.estimator == 'cdh' and row.status == 'PASS'
    assert list(f.details) == ['cdh'] and set(f.events.estimator) == {'cdh'}
    for name in ['estimate', 'native_se', 'jackknife_se', 'ri_beta_p', 'ri_t_native_p']:
        assert row[name] == pytest.approx(ref[name], abs=2e-11)
    assert len(f.details['cdh']['methods']['jackknife']['delete_estimates']) == 8
    assert options == {option_key: {'effects': 3}}  # Do not mutate caller options.


def test_dch_alias_rejects_duplicate_selection_and_option_keys():
    d = pd.read_csv(FIX/'common.csv')
    args = dict(y='y', time='time', cluster='state', gvar='g', inference='point')
    with pytest.raises(ValueError, match='unique estimator'):
        didsuite(d, estimators=['cdh', 'dch'], **args)
    with pytest.raises(ValueError, match='unique after resolving aliases'):
        didsuite(d, estimators='dch', estimator_options={'cdh': {}, 'dch': {}}, **args)
    with pytest.raises(ValueError, match='unique estimator'):
        didsuite(d, estimators='dch_unknown', **args)


def test_all_includes_one_cdh_and_routes_alias_options():
    d = pd.read_csv(FIX/'common.csv')
    f = didsuite(d, y='y', time='time', cluster='state', gvar='g', estimators='all',
                 inference='point', estimator_options={'dch': {'effects': 2}})
    row = f.summary.loc[f.summary.estimator == 'cdh']
    assert len(f.summary) == 10 and len(row) == 1 and row.iloc[0].status == 'PASS'
    ref = pd.read_csv(FIX/'reference.csv').query(
        'design=="common" and adjusted==0 and effects==2 and deletion==0').iloc[0]
    assert row.iloc[0].estimate == pytest.approx(ref.estimate, abs=2e-11)

def estimate(d,adjusted=0,effects=1,inference='standard',**kw):
    return didsuite(d,y='y',time='time',cluster='state',gvar='g',estimators='cdh',
        covariates=['x1','x2'] if adjusted else (),inference=inference,
        estimator_options={'cdh':{'effects':effects}},**kw)

@pytest.mark.parametrize('design',['common','staggered','single_cohorts'])
@pytest.mark.parametrize('adjusted',[0,1])
@pytest.mark.parametrize('effects',[1,2,3])
def test_cdh_official_stata_estimate_native_and_every_deletion(design,adjusted,effects):
    data=pd.read_csv(FIX/f'{design}.csv')
    ref=pd.read_csv(FIX/'reference.csv')
    ref=ref.query('design==@design and adjusted==@adjusted and effects==@effects')
    full=estimate(data,adjusted,effects)
    assert full.summary.iloc[0].status=='PASS'
    assert full.summary.iloc[0].jackknife_df==7
    deleted=full.details['cdh']['methods']['jackknife']['delete_estimates']
    assert len(deleted)==8
    for row in ref.itertuples():
        if row.deletion==0:
            actual=full.summary.iloc[0]
            assert actual.jackknife_se==pytest.approx(row.jackknife_se,abs=2e-11)
        else:
            d=data.loc[data.state!=row.deletion]
            actual=estimate(d,adjusted,effects,'native').summary.iloc[0]
            assert deleted[row.deletion-1]==pytest.approx(row.estimate,abs=2e-11)
        assert actual.estimate==pytest.approx(row.estimate,abs=2e-11)
        assert actual.native_se==pytest.approx(row.native_se,abs=2e-10)

def test_cdh_panel_and_microdata_weight_equivalence():
    d=pd.read_csv(FIX/'staggered.csv')
    micro=estimate(d,1,3)
    cells=d.groupby(['state','time','g']).agg(y=('y','mean'),x1=('x1','mean'),x2=('x2','mean'),w=('y','size')).reset_index()
    weighted=estimate(cells,1,3,weights='w',unit='state',data_mode='panel')
    for field in ['estimate','native_se','jackknife_se','native_p','jackknife_p']:
        assert weighted.summary.iloc[0][field]==pytest.approx(micro.summary.iloc[0][field],abs=2e-12)

def test_cdh_support_changes_and_unidentified_deletion():
    d=pd.read_csv(FIX/'single_cohorts.csv')
    f=estimate(d,1,3)
    jk=f.details['cdh']['methods']['jackknife']
    assert jk['status']=='PASS' and all(np.isfinite(jk['delete_estimates']))
    assert jk['support_changed'][0] and jk['support_changed'][1]
    one=d.loc[d.state.isin([1,3,4])]
    failed=estimate(one)
    assert failed.summary.iloc[0].status=='IDENTIFICATION_FAILURE'
    assert len(failed.details['cdh']['methods']['jackknife']['delete_estimates'])==3
    assert np.isnan(failed.details['cdh']['methods']['jackknife']['delete_estimates'][0])

@pytest.mark.parametrize('change',['uneven','missing','rank'])
def test_cdh_unsupported_or_unidentified_is_explicit(change):
    d=pd.read_csv(FIX/'staggered.csv')
    if change=='uneven':
        d['time']=d.time.replace({2006:2008})
    elif change=='missing':
        d=d.loc[~((d.state==8)&(d.time==2001))]
    else:
        d['x2']=d.x1
    row=estimate(d,1,2).summary.iloc[0]
    assert row.status==('IDENTIFICATION_FAILURE' if change=='rank' else 'UNSUPPORTED')

def _seeded(_):
    d=pd.read_csv(FIX/'staggered.csv')
    f=estimate(d,1,2,'full',ri_reps=19,seed=871)
    row=f.summary.iloc[0]
    assert row.status=='PASS'
    return tuple(row[q] for q in ['estimate','native_se','jackknife_se','ri_beta_p','ri_t_native_p','assignment_hash'])

def test_cdh_seeded_serial_parallel_and_assignment_studentizers():
    serial=_seeded(None)
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(_seeded,[0,1]))==[serial,serial]
    f=estimate(pd.read_csv(FIX/'staggered.csv'),1,2,'full',ri_reps=19,seed=871)
    raw=f.details['cdh']['methods']['ri_beta']['statistics']
    stud=f.details['cdh']['methods']['ri_t_native']['statistics']
    assert np.std(np.asarray(raw)/np.asarray(stud))>1e-4

@pytest.mark.parametrize('setting',range(4))
def test_shared_assignments_weights_controls_and_all_deletions_against_official(setting):
    d=pd.read_csv(FIX/'weighted.csv')
    assignments=pd.read_csv(FIX/'assignments.csv',header=None).to_numpy()
    options={'effects':3,'control_group':'never' if setting==2 else 'not_yet'}
    f=didsuite(d,y='y',time='time',cluster='state',gvar='g',estimators='cdh',
        covariates=['x1','x2'] if setting else (),weights='w' if setting==3 else None,
        inference='full',assignments=assignments,estimator_options={'cdh':options})
    row=f.summary.iloc[0]
    assert row.status=='PASS'
    ref=pd.read_csv(FIX/'inference_reference.csv').query('setting==@setting').iloc[0]
    for name in ['estimate','native_se','jackknife_se','ri_beta_p','ri_t_native_p']:
        assert row[name]==pytest.approx(ref[name],abs=2e-11)
    ext=pd.read_csv(FIX/'extended_reference.csv').query('setting==@setting')
    methods=f.details['cdh']['methods']
    for q in ext.itertuples():
        if q.draw<0:
            value=methods['jackknife']['delete_estimates'][-q.draw-1]
        elif q.draw>0:
            value=methods['ri_beta']['statistics'][q.draw-1]
            assert methods['ri_t_native']['statistics'][q.draw-1]==pytest.approx(q.estimate/q.native_se,abs=2e-11)
        else:
            value=row.estimate
        assert value==pytest.approx(q.estimate,abs=2e-11)
