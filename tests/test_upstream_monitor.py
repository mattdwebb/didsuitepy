from pathlib import Path
import importlib.util
import json
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('suite_upstream_check',ROOT/'tools/check_upstream.py')
monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)

def test_frozen_oracle_integrity_and_actionable_numeric_drift(tmp_path):
    assert len(monitor.verify_fixtures())==16
    reference=ROOT/'tests/fixtures/cdh/reference.csv'
    (tmp_path/'pass').mkdir()
    (tmp_path/'pass/upstream-sources.json').write_text(json.dumps([{'estimator':'cdh','latest_commit':'fixture-check','numeric_status':'PENDING_R_COMPARATOR'}]))
    passed=monitor.compare(reference,tmp_path/'pass','fixture-check')
    assert passed['status']=='PASS' and passed['quantities']==342
    assert json.loads((tmp_path/'pass/upstream-sources.json').read_text())[0]['numeric_status']=='PASS'
    changed=pd.read_csv(reference)
    changed.loc[0,'estimate']+=.01
    changed.to_csv(tmp_path/'changed.csv',index=False)
    drift=monitor.compare(tmp_path/'changed.csv',tmp_path/'drift','intentional-test-drift')
    assert drift['status']=='NUMERICAL_DRIFT' and drift['failed_quantities']==1
    diffs=pd.read_csv(tmp_path/'drift/numeric-differences.csv')
    failure=diffs.loc[~diffs.pass_check].iloc[0]
    assert failure.design=='common' and failure.quantity=='estimate'

def test_incomplete_upstream_execution_is_not_a_pass(tmp_path):
    reference=pd.read_csv(ROOT/'tests/fixtures/cdh/reference.csv').iloc[:-1]
    reference.to_csv(tmp_path/'missing.csv',index=False)
    with pytest.raises(ValueError,match='expected 162'):
        monitor.compare(tmp_path/'missing.csv',tmp_path/'diff','missing-case')
