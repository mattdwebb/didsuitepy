# Prepared estimation

This update extends the existing per-call inference engine. The observed result
keeps its normal event and native-variance metadata. Alternative assignments and
cluster deletions can use smaller internal calculations:

- LP-DiD caches actual panel lead/lag indices and outcome/covariate differences.
  It calculates only the requested scalar regression and skips native scores
  when no native standard error is needed.
- Stacked DiD caches weighted state-period QR factors and cross-products. Each
  assignment rebuilds stack membership, corrective weights, and regression
  transforms. Native inference retains the original stacked observation count
  and original clustering. Ill-conditioned or cancellation-prone calculations
  use the observation-level reference path.
- CSDID uses a prepared coefficient kernel for deletions and coefficient RI.
  Outcome/propensity regressions, overlap decisions, cell identification, and
  aggregation weights remain assignment-specific. Nonlinear nuisance fits are
  recomputed rather than approximated by a fixed first stage.
- All selected estimators share immutable sample counts and time ownership.
  Compatible unweighted did2s/BJS specifications additionally share primitive
  cross-products after complete equality checks on outcomes, covariates,
  weights, labels, row indexing, and time basis. Their nuisance solves and
  native variance calculations remain separate.

Every original-cluster deletion remains in the jackknife. A changed cohort or
comparison set is permitted under the supported changing-support rule whenever
the surviving ATT is estimable; its weights are recomputed. A failed required
deletion invalidates the jackknife rather than being omitted. Native failures
remain separate from otherwise valid coefficient RI.

## Numerical checks

Regression tests compare fresh versus prepared estimates for every deletion,
every fixed RI assignment, native standard errors, support diagnostics, and
final hit counts. They cover weights, covariates, control rules, missing periods,
single-cohort deletions, nonzero sharp-null adjustments, rank/cancellation edges,
owned sample snapshots, and distinct specifications. Separate job tests cover
serial/process equality, complete failure retention, restart, exact checkpoint
identity, checksum failures, and directory-hash collisions.

## Illustrative complete-command timings

The reference is the previous suite commit
`518fc1031a5028ef1133d052e9ce64461d9d816c` with its contemporaneous backends.
The synthetic benchmark has 20 states and 8 periods, two early and two late
adopters, and two covariates. Larger samples repeat synthetic rows; these are
timing fixtures, not independent Monte Carlo replications. LP-DiD uses genuine
panel identifiers; the other rows use repeated cross sections.

Each timing covers preparation, point estimation, native inference, all 20
deletions, coefficient RI, and native-studentized RI. Values are medians of three
runs after a warm-up, with one numerical-library thread. Process startup and
file loading are outside the timed command. Other local validation jobs were
active, and the reference was timed first; small differences should not be
interpreted as stable gains.

| Estimator | Observations | RI alternatives | Previous seconds | Prepared seconds | Ratio |
|---|---:|---:|---:|---:|---:|
| LP-DiD | 1,600 | 19 | 2.185 | 0.260 | 8.40 |
| Stacked | 1,600 | 19 | 2.762 | 0.918 | 3.01 |
| CSDID RA | 1,600 | 19 | 0.608 | 0.338 | 1.80 |
| CSDID DRIPW | 1,600 | 19 | 0.893 | 0.562 | 1.59 |
| LP-DiD | 16,000 | 99 | 11.760 | 1.059 | 11.11 |
| Stacked | 16,000 | 99 | 63.031 | 3.254 | 19.37 |
| CSDID RA | 16,000 | 99 | 3.362 | 2.595 | 1.30 |
| CSDID DRIPW | 16,000 | 99 | 6.867 | 5.410 | 1.27 |

Already-prepared estimators had similar small-fixture timings, with ratios
between 0.88 and 1.03. These timings do not imply a gain for every estimator or
dataset. [Parallel RI jobs](RI_JOBS.md) can help larger workloads but add process
startup overhead and should be benchmarked separately.
