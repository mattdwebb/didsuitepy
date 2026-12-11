"""Built-in CDH: no external estimator packages are required."""
from pathlib import Path
import pandas as pd
from didsuitepy import didsuite

data = pd.read_csv(Path(__file__).with_name("school_policy.csv"))
result = didsuite(data, y="test_score", time="year", cluster="school",
                  gvar="first_treat", covariates=["baseline_score"],
                  data_mode="rcs", estimators="dch", inference="standard",
                  estimator_options={"dch": {"effects": 2}})
columns = ["estimator", "estimate", "native_se", "native_p", "jackknife_se",
           "jackknife_p", "status"]
print(result.summary[columns].to_string(index=False, float_format=lambda x: f"{x:.8f}"))
assert result.summary.iloc[0].estimator == "cdh"
assert result.summary.iloc[0].status == "PASS", result.summary.failure_reason.to_list()
assert result.summary.iloc[0].jackknife_df == 11
