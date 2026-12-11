# Adapter specifications

The harness contains no substitute DiD estimator. It calls each same-language
package, preserving its target. Six historical packages use `Design(...).point()`
and `.native_cluster()` where defined. Point and inference definitions are pinned
by package provenance in the master certification registry, not by a shared VCE.

- TWFE: ordinary treatment coefficient with state/time FE; state CR1 and t(G-1).
- did2s: untreated first stage and corrected two-stage native sandwich; normal
  historical primary convention.
- BJS: imputation ATT and historical imputation clustered VCE; normal convention.
- FLEX: historical FLEX with unconditional composition and coefficient uncertainty.
- UN-DID/DID-INT: historical aggregation and covariate logic; native VCE N/A.
- CSDID/Stacked/LP-DiD: dedicated native `fit` adapters under integration validation.

The data gate verifies absorbing assignments and stable cohorts at assignment-unit
level, positive weights, complete requested fields, and panel nesting when applicable.
RCS mode never takes individual longitudinal differences. `auto` selects panel only
when a supplied panel identifier repeats; otherwise RCS.

Covariate transformations are estimator-specific and must be recorded. The harness
does not freeze time-varying covariates or infer a scientifically equivalent target.

## CDH dynamic DiD

The built-in `cdh` row implements the binary absorbing-treatment average total effect. [CDH.md](CDH.md) specifies its horizons, weights, covariate regression, native variance, changing-support jackknife, and pinned independent numerical validation. It is the tenth family; the nine external backend pins remain separate.

## DID-INT common adoption

The pinned DID-INT backend uses the current upstream all-period state-year regression for common adoption. With integrated covariates, it re-evaluates cell outcomes at the treated post-treatment population under each assignment and deletion. A staggered-adoption jackknife retains its parent aggregation after a cohort disappears. The wrapper passes this context explicitly. Common adoption reports regression-cell support, not invented ATT(s,t) subaggregates.
