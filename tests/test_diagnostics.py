from pathlib import Path
import pandas as pd
import pytest
from didsuitepy import didsuite

FIX=Path(__file__).parent/'fixtures/cdh'
ARGS=dict(y='y',time='time',cluster='state',gvar='g')

@pytest.mark.integration
def test_method_codes_do_not_conflate_missing_inference_with_failure():
    frame=pd.read_csv(FIX/'weighted.csv')
    point=didsuite(frame,estimators='cdh',inference='point',**ARGS)
    assert point.diagnostics.status_code.tolist()==[0,1,1,1,1]
    standard=didsuite(frame,estimators=['cdh','undid'],**ARGS)
    assert standard.diagnostics.query("estimator=='undid' and method=='native'").status_code.iloc[0]==2
    assert 'Native inference is unavailable' in str(standard)
    assert standard.summary.input_nobs.eq(len(frame)).all()
    assert standard.summary.n_control_clusters.eq(4).all()

def test_surviving_aggregate_reports_changed_support_and_all_deletions():
    frame=pd.read_csv(FIX/'weighted.csv')
    frame.loc[frame.state==2,'g']=0
    result=didsuite(frame,estimators='cdh',estimator_options={'cdh':{'effects':2}},**ARGS)
    jk=result.details['cdh']['methods']['jackknife']
    assert jk['status']=='PASS'
    assert len(jk['delete_estimates'])==8
    assert any(row['removed_cohorts'] for row in jk['deletion_diagnostics'])
    assert all(row['weights_recomputed'] for row in jk['deletion_diagnostics'])
    assert any(row['lost_support'] for row in jk['deletion_diagnostics'])
    assert result.summary.jackknife_status_code.iloc[0]==0
