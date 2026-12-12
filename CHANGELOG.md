# Changes

## Unreleased: prepared estimation and RI jobs

Added prepared LP-DiD/stacked/CSDID evaluation, shared immutable sample and compatible linear moments, deterministic process RI with atomic checkpoint/restart, and consistent PARTIAL summaries for unavailable requested inference.


## Unreleased

- CDH prepares weighted group-period primitives once per model and reuses them
  across randomization assignments, cluster deletions, and event inference.
- Prepared backend objects retain exact regression and local-comparison caches;
  sensitive FLEX deletions and deletions changing the time grid use fresh
  canonical estimation.
- Coefficient and native-studentized randomization inference share successful
  evaluations. A native-variance failure no longer prevents otherwise estimable
  coefficient inference; method-specific failure diagnostics remain explicit.
- Public point/event metadata, original sample counts, supported aggregation,
  assignment streams, jackknife variance and degrees of freedom are preserved.
  See [PERFORMANCE.md](PERFORMANCE.md) for the scope and fallbacks.

## 0.2.0

- Named specifications compare adjustment choices and explicit samples, with
  checked assignment sharing and reported sample differences.
- Assignment-sharing caches compare complete identities within hash buckets;
  digest collisions cannot share different samples or support. Ordinary seeded
  assignment streams and numerical results are unchanged.
- Native and jackknife confidence intervals, compact/full tables, Markdown and
  LaTeX exports, and method-level diagnostic codes are available.
- Opt-in CDH, stacked, and LP event tables/plots include native uncertainty,
  every cluster deletion, contributing treated counts, and unavailable horizons.
- Blocking pinned upstream regressions are accompanied by a separate scheduled
  official R CDH numerical monitor with row-level differences.

### Numerical change: DID-INT common adoption

Common adoption now follows the pinned development definition of DiDInt.jl
0.12.0: an all-period state/year regression with cell-count weights and
assignment-specific covariate standardization. The prior version compared
outcomes with the last pre-treatment period. On the published synthetic common-
adoption verification fixture, the unadjusted estimate changes from
-1.8473486749 to -1.9609142968. This is an intentional target/definition change.
Old and new common-adoption estimates need not match. Staggered analyses retain
their surviving-term aggregation during cluster deletion, even if a cohort
disappears. Record suite and backend versions when comparing results.

### Estimator and interface additions

- Built-in binary absorbing-treatment CDH dynamic estimator (`cdh`; alias `dch`).
- Native and complete delete-cluster jackknife inference, shared coefficient
  and native-studentized randomization inference, and explicit unsupported cases.
- Independent pinned full/deletion/assignment reference checks and executable
  school-policy examples in the ordinary suite interface.

See `METHOD_SPECIFICATION.md`, `CDH.md`, and the pinned backend lock for scope.
