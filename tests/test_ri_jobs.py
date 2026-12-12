import json
import numpy as np
import pytest
from didsuitepy import didsuite
from didsuitepy.data import prepare
from didsuitepy.assignments import assignment_set
from didsuitepy.prepared import make_evaluator
from didsuitepy.inference import randomized
from didsuitepy import ri_jobs
from test_contract import fixture


def inputs():
    d=fixture()
    p=prepare(d,y='y',time='year',cluster='state',gvar='g',covariates=['x'])
    draws=assignment_set(p.cohorts,units=p.units,reps=33,seed=83)
    return p,draws


@pytest.mark.parametrize('name,options',[('cdh',{'effects':1}),
    pytest.param('did2s',{},marks=pytest.mark.integration),
    pytest.param('stacked',{},marks=pytest.mark.integration)])
def test_serial_parallel_restart_identical(tmp_path,name,options):
    p,draws=inputs(); window=(-1,1) if name=='stacked' else None
    def run(**kw):
        return randomized(p,make_evaluator(name,p,options,window),draws,['ri_beta','ri_t_native'],**kw)
    serial=run()
    parallel=run(ri_workers=2,ri_checkpoint=tmp_path)
    assert serial==parallel
    assert run(ri_workers=1,ri_checkpoint=tmp_path)==serial
    blocks=sorted(tmp_path.rglob('block-*.json')); assert len(blocks)==3
    # Simulate interruption after any completed block, without replacing draws.
    blocks[-1].unlink()
    assert run(ri_workers=2,ri_checkpoint=tmp_path)==serial
    assert len(list(tmp_path.rglob('block-*.json')))==3


def test_checkpoint_identity_data_software_and_corruption(tmp_path,monkeypatch):
    p,draws=inputs(); e=make_evaluator('cdh',p,{'effects':1})
    methods=['ri_beta']; rows=draws.rows
    base=ri_jobs.run_draws(p,e,rows,methods,checkpoint=tmp_path)
    q=p.sharp_null_adjusted(.1)
    with pytest.raises(ValueError,match='identity mismatch'):
        ri_jobs.run_draws(q,make_evaluator('cdh',q,{'effects':1}),rows,methods,checkpoint=tmp_path)
    original=ri_jobs._source_identity
    monkeypatch.setattr(ri_jobs,'_source_identity',lambda name:('changed',original(name)))
    with pytest.raises(ValueError,match='identity mismatch'):
        ri_jobs.run_draws(p,e,rows,methods,checkpoint=tmp_path)
    monkeypatch.setattr(ri_jobs,'_source_identity',original)
    path=next(tmp_path.rglob('block-*.json')); content=json.loads(path.read_text())
    content['data'][0]['index']=99;path.write_text(json.dumps(content))
    with pytest.raises(ValueError,match='checksum'):
        ri_jobs.run_draws(p,e,rows,methods,checkpoint=tmp_path)
    assert ri_jobs.run_draws(p,e,rows,methods,checkpoint=tmp_path,resume=False)==base
    assert len(list(tmp_path.rglob('previous-*')))==1


def test_checkpoint_full_key_not_hash_only(tmp_path,monkeypatch):
    p,draws=inputs(); e=make_evaluator('cdh',p,{'effects':1})
    # Force model-directory collisions; full manifest still distinguishes names.
    class Collision:
        def hexdigest(self):return 'a'*64
    monkeypatch.setattr(ri_jobs.hashlib,'sha256',lambda *args:Collision())
    ri_jobs.run_draws(p,e,draws.rows,['ri_beta'],checkpoint=tmp_path,model='model'+'x'*12000)
    with pytest.raises(ValueError,match='identity mismatch'):
        ri_jobs.run_draws(p,e,draws.rows,['ri_beta'],checkpoint=tmp_path,model='other')


@pytest.mark.integration
def test_failure_blocks_and_progress(tmp_path,capsys):
    p,draws=inputs(); e=make_evaluator('undid',p,{})
    rows=ri_jobs.run_draws(p,e,draws.rows,['ri_beta','ri_t_native'],checkpoint=tmp_path,progress=True)
    assert all('ri_t_native' in r['errors'] for r in rows)
    assert all('ri_beta' in r['values'] for r in rows)
    assert ri_jobs.run_draws(p,e,draws.rows,['ri_beta','ri_t_native'],checkpoint=tmp_path)==rows
    assert '33/33 assignments complete' in capsys.readouterr().err


@pytest.mark.integration
def test_partial_status_and_named_checkpoint_dirs(tmp_path):
    r=didsuite(fixture(),y='y',time='year',cluster='state',gvar='g',estimators='undid',inference='standard')
    assert r.summary.iloc[0].status=='PARTIAL'
    assert r.summary.iloc[0].jackknife_status=='PASS'
    specs={'first':{'estimator':'cdh'},'second':{'estimator':'cdh','options':{'effects':2}}}
    kw=dict(y='y',time='year',cluster='state',gvar='g',specifications=specs,inference='ri_beta',ri_reps=3,ri_checkpoint=tmp_path)
    a=didsuite(fixture(),**kw); b=didsuite(fixture(),**kw)
    assert len(list(tmp_path.rglob('manifest.bin')))==2
    np.testing.assert_array_equal(a.summary.ri_beta_p,b.summary.ri_beta_p)


@pytest.mark.parametrize('workers',[0,True,1.2,65])
def test_worker_validation(workers):
    with pytest.raises(ValueError,match='ri_workers'):
        didsuite(fixture(),y='y',time='year',cluster='state',gvar='g',ri_workers=workers)
