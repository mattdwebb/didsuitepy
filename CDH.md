# CDH dynamic difference-in-differences

Select `cdh` to use de Chaisemartin–D'Haultfœuille's dynamic DiD estimator in
the suite. The implementation is native to each language and is included with
the suite. It does not require R from Python, Python from Stata, or the official
CDH package at runtime.

`dch` is an alias for `cdh`. It is accepted in estimator selections and option
keys; results keep the canonical name `cdh`. Selecting both spellings or supplying
both option keys is an error. The `all` selection includes CDH once.

## Target and controls

This implementation covers **binary, absorbing treatment** on a complete,
equally spaced group-period grid. Every treated group has a pre-treatment period.
Never-treated groups have cohort zero. Individual observations are first reduced
to group-period means, with cell mass equal to the observation count or the sum
of supplied positive observation weights.

For horizon h = 1, 2, ..., compare a switching group's change from the period
before adoption to the h-th period starting at adoption with the same change in
eligible control groups. Default controls have not yet adopted by the endpoint;
the `never` option restricts them to never-treated groups. Control means use
endpoint cell masses. Switching groups' horizon effects use their endpoint cell
masses as weights.

The scalar is the official `did_multiplegt_dyn` **average total effect** over the
requested horizons. For binary absorbing treatment, the treatment-increment
denominator is one, so it is the cell-mass-weighted average of the supported
post-adoption comparisons. It is not the normalized event-study effect (which
has a different treatment-dose denominator), and it need not equal another
estimator's aggregate under heterogeneous treatment effects.

`effects=1` (Stata: `cdheffects(1)`) is the default, matching the official command.
It estimates the adoption-period effect. Two effects include adoption and the
following period. A post window `(0,H)` selects H+1 effects. Specify either the
window or the effect count, not both. Unsupported horizons contribute no terms;
remaining eligible terms are reweighted. The estimate fails when no comparison
remains. Event-level estimates are retained in the native implementation output.

## Covariates and inference

Covariates enter as changes in group-period means. The nuisance regression uses
untreated first differences and period effects, weighted by endpoint cell mass.
It is re-estimated when treatment is reassigned or a group is deleted, including
under the never-treated comparison option. Requested rank-deficient nuisance
regressions fail explicitly; covariates are not silently discarded.

Native inference implements the official group-level analytic variance, including
its cohort demeaning, finite-cohort adjustments, singleton-pool fallback, and
estimated-covariate-regression contribution. Native p-values use a normal reference.
The standalone cluster jackknife uses all G deletions, mean-deletion centering,
and Student t(G-1). A deletion may remove a cohort or horizon: any estimable
surviving aggregate is reweighted and retained. An unavailable required deletion
invalidates the jackknife; it is never dropped from the variance calculation.

Coefficient RI and native-studentized RI use the suite's shared assignments and
existing inclusive-tail and plus-one conventions. Native SEs are recalculated
under every assignment. No additional inference procedure is introduced.

## Scope

Both panel and repeated-cross-section inputs are accepted after the suite's
usual checks. Assignment groups must also be the inference clusters. Missing
group-period cells, uneven time spacing, nonbinary/nonabsorbing treatment,
placebo leads, normalized effects, `same_switchers`, linear/nonparametric trend
options, and coarser clustering are not implemented. Unsupported inputs and
options are reported explicitly. Use the official package for its broader API.
Python and R retain their existing optional fixed-support jackknife policy;
Stata retains its existing changing-support policy.

## Numerical validation and attribution

The independent reference is the official
[`did_multiplegt_dyn` source](https://github.com/Credible-Answers/did_multiplegt_dyn),
commit `ead294efe15c36af83091a1ec68edda4145e35c5` (7 December 2026).
It was executed in licensed Stata 18 SE with `set type double`, `graph_off`,
and `_no_updates`. Automatic upstream installation/update was disabled.

The 162 principal reference rows cover three adoption schedules, two covariate
arms, three horizon counts, and every deletion of eight groups. Estimates,
native SEs, and complete jackknife SEs agree across R, Stata, Python, and the
official command to numerical precision (less than 1e-11 on these fixtures).
Further checks use shared assignments, never-treated controls, unequal observation
weights, panel/cell-mass equivalence, and serial/parallel reproducibility.
The test fixtures are synthetic; no CPS or other research microdata are included.

`tests/fixtures/cdh/PROVENANCE.json` records source identity and SHA-256 checksums.
The repository regression tests check the official full/deleted results directly.
This comparison certifies the stated binary absorbing specification on the tested
designs; it is not a claim to implement every option in the official package.

The estimator and variance definitions are due to de Chaisemartin and
D'Haultfœuille. The suite contains an independent implementation of their
published method and the pinned official command's conventions, not an endorsed
replacement for the authors' package.

The extended oracle has 112 rows: 19 shared alternative assignments, the observed assignment, and eight deletions, under four specifications. `inference_reference.csv` derives jackknife SEs and RI hit counts from those official estimates. From `tests/`, `do generate_cdh_oracle.do "path/to/pinned/Stata"` regenerates the principal oracle as `cdh_generated.csv`; install gtools in a separate Stata library first. It does not overwrite the frozen reference.
