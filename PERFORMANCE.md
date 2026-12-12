# Prepared jackknife and randomization inference

The ordinary `didsuite(...)` call prepares reusable estimator inputs once per
model. No new option is needed. Preparation is local to the call, so different
samples, outcomes, controls, weights, and specifications cannot share a stale
estimator. A nonzero sharp null prepares its adjusted outcomes separately.

CDH saves weighted group-period outcome means, covariate means, and observation
mass. Alternative assignments and cluster deletions use these small arrays
instead of regrouping the original observations. Every assignment still
re-estimates the untreated first-difference regression and reconstructs its
eligible comparisons, horizon weights, and native variance. Internal point-only
deletions and coefficient draws omit unused variance calculations. The public
point and event results retain their event standard errors and original sample
counts.

TWFE, two-stage DiD, BJS, FLEX, UN-DID, and DID-INT retain their backend `Design`
objects. This preserves the backends' state-period moments, subtraction updates,
and local-regression caches. Their native variance formulas remain separate.
FLEX deletions with poorly conditioned or rank-deficient cell moments use fresh
canonical estimation, because deletion changes its covariate scaling. Deleting
the only cluster observed in a period also uses a fresh time grid.

When both randomization statistics are requested, one successful native
evaluation supplies the coefficient and its own standard error. If the native
evaluation fails, coefficient inference is attempted separately. Every requested
assignment remains in the result, including failures; no failed assignment is
replaced. This shared evaluation also benefits CSDID, stacked DiD, and LP-DiD.

Jackknife aggregation continues to use every required cluster deletion. An
estimable surviving aggregate is valid under the changing-support default, even
when a cohort disappears and weights change. A missing required deletion still
invalidates the jackknife. The variance, Student reference degrees of freedom,
tie tolerance, assignment generator, and plus-one randomization p-value are
unchanged.

The optimization does not replace propensity estimation with linearized
deletions or freeze assignment-dependent control groups. The fresh adapter path
remains available internally as the numerical reference. Regression tests compare
individual deletion estimates, assignment statistics, support, hit counts,
failure outcomes, and nonzero-null adjustments, including weighted and poorly
conditioned examples.
