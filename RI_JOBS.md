# Parallel and restartable randomization inference

Assignments are generated and validated before workers start. Each draw retains
its original index. Changing the worker count or resuming completed blocks does
not change the draw set, inclusive tie rule, plus-one p-value, or failure policy.
The serial default remains `ri_workers=1`.

Use a script with the usual multiprocessing entry-point guard on Windows:

```python
from didsuitepy import didsuite

def main():
    # Load your analysis DataFrame as `data` here.
    result = didsuite(
        data, y="outcome", time="year", cluster="state", gvar="first_treat",
        estimators="cdh", inference=["ri_beta", "ri_t_native"],
        estimator_options={"cdh": {"effects": 2}},
        ri_reps=999, seed=2026, ri_workers=4,
        ri_checkpoint="checkpoints/my_analysis", ri_resume=True,
        ri_progress=True,
    )
    print(result)

if __name__ == "__main__":
    main()
```

`ri_workers` accepts 1–64 processes. Each worker owns its estimator and receives
the immutable sample once. Numerical-library thread limits are one per worker.
The parent process's environment is restored after the pool finishes. Process
startup can outweigh any benefit on small examples; benchmark your workload.

Checkpoint blocks are committed atomically and include failed statistical draws.
Failures are never replaced with different assignments. A job interruption keeps
completed blocks; rerun the same call to finish the rest. Changing the worker
count is allowed. Corrupt blocks or changes to the complete sample, specification,
assignment list, methods, or backend source are rejected. Such job failures raise
an error rather than returning a test based on only completed assignments.

Each estimator or named specification has its own directory. Short directory
hashes locate the full identity record; complete identity bytes must match before
any result is reused. Checkpoint result files are checksummed JSON. Opaque
manifest bytes are compared directly and never loaded as Python objects. A file
lock prevents concurrent writers. `ri_resume=False` preserves the previous
generation in a separate subdirectory and starts the requested calculation again.

Keep checkpoints private if the analysis data are confidential: the identity
record includes an exact serialization of the analysis sample. Checkpoints are
for the same Python environment, not a cross-language interchange format.

Only built-in prepared suite estimators support this job interface. The normal
serial inference helper can still evaluate custom callable adapters. Event-study
inference and standalone jackknife calculations retain their existing execution
paths.
