from pathlib import Path
from statistics import NormalDist
import pandas as pd
import pytest
from didsuitepy import didsuite
from didsuitepy.reporting import critical

def result():
    data=pd.read_csv(Path(__file__).parent/'fixtures/cdh/weighted.csv')
    return didsuite(data,y='y',time='time',cluster='state',gvar='g',specifications={
        'A_50% & B|C':{'estimator':'cdh'},'Adjusted':{'estimator':'cdh','covariates':['x1','x2']}},level=.90)

def test_reference_quantiles_and_intervals():
    # Independently checked with R qt(.975,7) and scipy.stats.t.ppf.
    assert critical(.95,7)==pytest.approx(2.3646242515927836,abs=1e-12)
    f=result();r=f.summary.iloc[0]
    assert r.native_ci_upper==pytest.approx(r.estimate+NormalDist().inv_cdf(.95)*r.native_se)
    assert r.jackknife_ci_upper==pytest.approx(r.estimate+critical(.9,7)*r.jackknife_se)
    assert len(f.table().columns)<len(f.table(full=True).columns)

def test_exports_escape_names_and_prevent_overwrite(tmp_path):
    f=result();md=f.to_markdown(tmp_path/'table.md');tex=f.to_latex(tmp_path/'table.tex')
    assert r'B\|C' in md and 'CI lower' in md
    assert r'\toprule' in tex and r'A\_50\% \& B|C' in tex and 'CDH' in tex
    assert 'average total effect' in tex
    with pytest.raises(FileExistsError):f.to_markdown(tmp_path/'table.md')
    f.to_markdown(tmp_path/'table.md',replace=True)

def test_invalid_confidence_level():
    with pytest.raises(ValueError):critical(1.0)
