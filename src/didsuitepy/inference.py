import math
import numpy as np
from .errors import IdentificationError
from .probability import student_two_sided


def jackknife(prepared, evaluator, estimate, *, null=0, support="changing", full_support=None):
    if support not in ("changing", "fixed"):
        raise ValueError("jackknife support must be changing or fixed")
    clusters = tuple(prepared.data[prepared.cluster].unique())
    count = len(clusters)
    if count < 2:
        raise IdentificationError("jackknife requires at least two clusters")
    required_cohorts = set(prepared.cohorts) - {0.0}
    deleted, failures, support_changed, deletion_diagnostics = [], [], [], []
    for cluster in clusters:
        changed = None
        diagnostic={'cluster':str(cluster),'removed_cohorts':[],
                    'lost_support':None,'gained_support':None,'weights_recomputed':False}
        try:
            reduced = evaluator.without_cluster(prepared, cluster) if hasattr(evaluator, 'without_cluster') else prepared.without_cluster(cluster)
            diagnostic['removed_cohorts']=sorted(required_cohorts-(set(reduced.cohorts)-{0.0}))
            changed = (set(reduced.cohorts) - {0.0}) != required_cohorts
            if support == "fixed" and full_support is None and changed:
                raise IdentificationError("deletion removes a requested treatment cohort")
            if full_support is not None:
                changed = None  # Actual comparison support is unknown until the refit succeeds.
            fitted = evaluator(reduced, False)
            if full_support is not None:
                changed = fitted["support"] != full_support
                full_terms={repr(term) for term in full_support}
                reduced_terms={repr(term) for term in fitted['support']}
                diagnostic['lost_support']=sorted(full_terms-reduced_terms)
                diagnostic['gained_support']=sorted(reduced_terms-full_terms)
            if support == "fixed" and changed:
                raise IdentificationError("deletion changed required ATT support under fixed policy")
            value = float(fitted["estimate"])
            if not math.isfinite(value):
                raise IdentificationError("deletion aggregate is unidentified")
            deleted.append(value)
            diagnostic['weights_recomputed']=True
            diagnostic['status']='PASS'
        except Exception as exc:
            deleted.append(float("nan"))
            failures.append({"cluster": str(cluster), "reason": str(exc)})
            diagnostic.update(status='IDENTIFICATION_FAILURE',reason=str(exc))
        support_changed.append(changed)
        diagnostic['support_changed']=changed
        deletion_diagnostics.append(diagnostic)
    result = {"delete_clusters": list(map(str, clusters)), "delete_estimates": deleted,
              "jackknife_df": count - 1, "failures": failures,
              "jackknife_support": support, "support_changed": support_changed,
              "deletion_diagnostics":deletion_diagnostics}
    if failures:
        result.update(status="IDENTIFICATION_FAILURE", failure_reason="one or more required deletions failed")
        return result
    variance = (count - 1) / count * np.sum((np.array(deleted) - np.mean(deleted)) ** 2)
    se = math.sqrt(float(variance))
    noise_floor = 64 * np.finfo(float).eps * max(1.0, abs(estimate), float(np.max(np.abs(deleted))))
    if se <= noise_floor or not math.isfinite(se):
        result.update(status="IDENTIFICATION_FAILURE", failure_reason="zero, roundoff-scale, or nonfinite jackknife variance")
        return result
    statistic = (estimate - null) / se
    result.update(status="PASS", jackknife_se=se, jackknife_t=statistic,
                  jackknife_p=student_two_sided(statistic, count - 1))
    return result


def randomized(prepared, evaluator, assignments, methods, *, null=0, jackknife_support="changing",
               ri_workers=1, ri_checkpoint=None, ri_resume=True, ri_progress=False, model=None):
    # A nonzero sharp null changes outcomes once, before every reassignment/refit.
    adjusted = prepared.sharp_null_adjusted(null) if null else prepared
    if null and hasattr(evaluator, 'for_sample'):
        evaluator = evaluator.for_sample(adjusted)
    methods = tuple(methods)
    observed = {}
    stats = {method: [] for method in methods}
    failures = {method: [] for method in methods}

    if set(methods) - {'ri_beta', 'ri_t_native'}:
        raise ValueError('Unsupported randomization statistic')

    observed, errors = evaluate_statistics(adjusted, evaluator, methods)
    for method, reason in errors.items():
        failures[method].append({'assignment': 'observed', 'reason': reason})
    active = tuple(m for m in methods if m in observed)
    if ri_workers != 1 or ri_checkpoint is not None or ri_progress:
        from .ri_jobs import run_draws, RIJobError
        try:
            completed = run_draws(adjusted,evaluator,assignments.rows,active,
                workers=ri_workers,checkpoint=ri_checkpoint,resume=ri_resume,progress=ri_progress,model=model)
        except Exception as exc:
            raise RIJobError(str(exc)) from exc
    else:
        completed=[]
        for index,row in enumerate(assignments.rows):
            reassigned = evaluator.reassigned(adjusted,row) if hasattr(evaluator,'reassigned') else adjusted.reassigned(row)
            values,errors = evaluate_statistics(reassigned,evaluator,active)
            completed.append(dict(index=index,values=values,errors=errors))
    for item in completed:
        index,values,errors=item['index'],item['values'],item['errors']
        for method in active:
            if method in errors:
                stats[method].append(float("nan"))
                failures[method].append({"assignment":index,"reason":errors[method]})
            else:
                stats[method].append(values[method])
    results = {}
    for method in methods:
        values = np.asarray(stats[method])
        if failures[method]:
            results[method] = dict(status="IDENTIFICATION_FAILURE", p=None,
                                   statistics=stats[method], failures=failures[method])
        else:
            threshold = abs(observed[method])
            tolerance = 64 * np.finfo(float).eps * np.maximum(1, np.maximum(np.abs(values), threshold))
            hits = int(np.count_nonzero(np.abs(values) >= threshold - tolerance))
            results[method] = dict(status="PASS", p=(1 + hits) / (len(values) + 1),
                                   hits=hits, observed_statistic=observed[method],
                                   statistics=stats[method], failures=[],
                                   tail="inclusive absolute; numerical ties within 64 eps * max(1, magnitudes)")
    return results


def evaluate_statistics(p, evaluator, active):
    values, errors, native_result = {}, {}, None
    if 'ri_t_native' in active:
        try:
            native_result = evaluator(p, True)
            value = float(native_result['estimate'] / native_result['native_se'])
            if not math.isfinite(value):
                raise IdentificationError('nonfinite randomized statistic')
            values['ri_t_native'] = value
        except Exception as exc:
            native_result = None
            errors['ri_t_native'] = str(exc)
    if 'ri_beta' in active:
        try:
            result = native_result if native_result is not None else evaluator(p, False)
            value = float(result['estimate'])
            if not math.isfinite(value):
                raise IdentificationError('nonfinite randomized statistic')
            values['ri_beta'] = value
        except Exception as exc:
            errors['ri_beta'] = str(exc)
    return values, errors
