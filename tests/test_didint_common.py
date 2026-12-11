from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from didsuitepy import didsuite

pytestmark=pytest.mark.integration
FIX=Path(__file__).parent/'fixtures/didint_common'

@pytest.mark.parametrize('name',['common','common_sparse','single_cohorts'])
@pytest.mark.parametrize('adjusted',[False,True])
def test_suite_retains_upstream_adoption_rule_for_all_deletions(name,adjusted):
    pytest.importorskip('didintpy')
    d=pd.read_csv(FIX/f'{name}.csv')
    ref=pd.read_csv(FIX/'internal_jackknife.csv').query('design==@name and adjusted==@adjusted and ccc=="int"')
    result=didsuite(d,y='y',time='time',cluster='state',gvar='g',estimators='didint',
        covariates=['x1','x2'] if adjusted else [],inference='jackknife')
    row=result.summary.iloc[0]
    assert row.status=='PASS'
    assert row.estimate==pytest.approx(ref.loc[ref.deletion==0,'estimate'].iloc[0],abs=2e-11)
    assert row.jackknife_se==pytest.approx(ref.loc[ref.deletion==0,'jackknife_se'].iloc[0],abs=2e-11)
    assert row.jackknife_df==7
    jk=result.details['didint']['methods']['jackknife']
    np.testing.assert_allclose(jk['delete_estimates'],ref.loc[ref.deletion>0,'estimate'],atol=2e-11,rtol=0)

def test_suite_common_assignment_specific_standardization():
    pytest.importorskip('didintpy')
    d=pd.read_csv(FIX/'common.csv')
    ref=pd.read_csv(FIX/'common_ri.csv').query('adjusted and draw>0')
    summary=pd.read_csv(FIX/'common_ri_summary.csv').query('adjusted').iloc[0]
    result=didsuite(d,y='y',time='time',cluster='state',gvar='g',estimators='didint',
        covariates=['x1','x2'],inference='ri_beta',
        assignments=pd.read_csv(FIX/'common_assignments.csv',header=None).to_numpy())
    m=result.details['didint']['methods']['ri_beta']
    np.testing.assert_allclose(m['statistics'],ref.estimate,atol=2e-11,rtol=0)
    assert result.summary.iloc[0].ri_beta_p==summary.p_value
