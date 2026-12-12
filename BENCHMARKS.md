# Inference benchmarks

The prepared implementation was compared with the unchanged v0.2.0 source on
Windows, Python 3.14.4, NumPy 2.4.4, and pandas 3.0.2. Timings include the entire
single-estimator suite command: preparation, the observed estimate, native
inference, all cluster deletions, both RI methods, and reporting. Each number is
the median of three runs after a warmup, with one BLAS/OpenMP thread.

The synthetic example has 20 states, eight periods, two covariates, two early
adopters, two late adopters, and 16 never-treated states. Its base sample contains
1,600 observations. Larger samples repeat those rows to measure processing cost;
they do not represent additional independent Monte Carlo evidence. Both versions
use identical supplied assignments, excluding the observed assignment.

| Estimator | Observations | RI alternatives | v0.2.0 seconds | Prepared seconds | Speed ratio |
|---|---:|---:|---:|---:|---:|
| CDH, three horizons | 1,600 | 19 | 3.961 | 0.123 | 32.2 |
| CDH, three horizons | 16,000 | 99 | 14.513 | 0.212 | 68.5 |
| CDH, three horizons | 80,000 | 99 | 17.611 | 0.221 | 79.6 |
| TWFE | 16,000 | 99 | 4.146 | 1.517 | 2.7 |
| did2s | 16,000 | 99 | 3.044 | 0.070 | 43.6 |
| BJS | 16,000 | 99 | 1.377 | 0.121 | 11.4 |
| FLEX | 16,000 | 99 | 2.122 | 0.123 | 17.2 |

All 17 timed cases matched coefficients, native and jackknife SEs, every deleted
estimate, and every available RI statistic within an absolute tolerance of
2e-10, with identical hit counts. The cases also include CSDID RA/DRIPW, UN-DID,
DID-INT, stacked DiD, and LP-DiD; LP uses genuine individual panel identifiers.

These ratios describe this workload and machine, not a general guarantee. Other
validation workers could be active, so small timing differences should not be
interpreted. Larger covariate sets, more clusters, ill-conditioned samples, and
nonlinear nuisance estimation can change the balance substantially. In
particular, FLEX's conditioning fallback deliberately prioritizes canonical
numerical behavior over speed. See [PERFORMANCE.md](PERFORMANCE.md) for the
implemented paths and their safeguards.
