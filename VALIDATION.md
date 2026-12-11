# Validation

The 0.2.0 local final checkpoint passed **142 tests with zero skipped** on
Python 3.14.4, NumPy 2.4.4, and pandas 3.0.2. A clean wheel installation into
an empty target imported version 0.2.0 and executed named specifications,
diagnostics, and genuine event output. The generated three-model LaTeX
comparison compiled as one readable page without overfull boxes; the event
plot was rendered and inspected.

Changes were checked sequentially: release baseline 122 tests; named models
126; intervals/tables 129; diagnostics 131; initial events 135; final upstream
monitor and event-support edge cases 140; forced hash-collision regressions 142.
No prior numerical regression was
removed. This records local execution, not an assertion that new hosted
workflows have already completed.

Coverage includes multiset assignment enumeration, deterministic large-space
sampling, supplied matrices, absorbing histories, strict panel restrictions,
independent explicit-dummy OLS and clustered covariance, scalar estimates,
every cluster deletion, and assignment-by-assignment native studentization.
An estimable surviving aggregate remains valid after a cohort disappears;
failed required deletions are retained and invalidate the requested jackknife.

Named-model tests cover paired CSDID RA/DRIPW, changed samples and missing
covariates, deterministic shared or independent draws, and unsafe sharing
rejection. Interval quantiles are checked independently against base R and
normal probabilities. Export tests cover escaped model labels and overwrite
protection. Event tests compare each actual backend coefficient, native SE,
all deleted estimates, contributing cluster count, and pointwise interval.
Long unsupported horizons are explicit rows; shorter identified LP horizons
survive an unidentified pooled target. Zero horizon variance is unavailable,
not a zero-width confidence interval.

Forced assignment-cache digest collisions cannot combine different complete-case
samples or supported comparisons, even when cluster and cohort counts agree.
Identical complete identities still share draws; one supplied matrix is rejected
for unequal identities. A before/after seeded four-model comparison confirmed
unchanged assignments, estimates, standard errors, and inference.

The matched three-language RA/DRIPW/CDH fixture comparison uses identical
19-row supplied assignments, no observation weights, and x1/x2 adjustment.
All 99 scalar, SE, confidence-limit, and p-value comparisons passed, with
maximum absolute difference below `3.2e-12`; the RI p-values agree exactly.
This is a defined fixture comparison, not a claim that all distinct estimator
targets or unsupported data types have been harmonized.

Against the current official CDH R source at
`ead294efe15c36af83091a1ec68edda4145e35c5`, 324 full/deletion estimates and native
standard errors plus 18 complete jackknife SEs agreed within `5.8e-15`. The local official run sourced the
unmodified upstream R implementation with its explicit non-Rcpp option.
The latest workflow installs that package normally on a hosted Linux runner.
Pinned independent Stata and Julia fixture regressions remain separate; see
[upstream compatibility](UPSTREAM_COMPATIBILITY.md) for exact revisions,
which checks are blocking, and the latest-Julia limitation.

Run `python -m pytest -q -ra`; set `RSCRIPT` to an installed Rscript for the
independent probability oracle and install the nine locked backend packages.
R is used only for validation and the scheduled upstream comparison, not by
the production Python estimator API.
