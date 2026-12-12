"""CDH dynamic DiD for a balanced grid and binary, absorbing treatment.

Native implementation of the restricted did_multiplegt_dyn specification documented
in CDH.md. The scalar is the official average total effect across the requested
effects; for binary absorbing treatment its denominator is one. It is not the
normalized event-study effect. No upstream runtime or language bridge is used.
"""
import math
import numpy as np
from .data import COHORT
from .errors import IdentificationError, UnsupportedError


def cell_estimate(y, x, weight, first, *, effects=1, only_never=False, variance=True):
    """Estimate from group-period means, positive cell masses, and switch indices."""
    groups, periods = y.shape
    k = x.shape[2]
    theta = np.zeros(k)
    theta_scores = np.zeros((groups, k))
    if k:
        dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
        xx = np.zeros((k, k)); xy = np.zeros(k)
        centered = np.zeros_like(dx); residual = np.zeros_like(dy)
        eligible = first[:, None] > np.arange(1, periods)
        for t in range(periods-1):
            c = eligible[:, t]
            if not np.any(c):
                continue
            w = weight[c, t+1]
            z = dx[c, t] - np.average(dx[c, t], axis=0, weights=w)
            centered[c, t] = z
            xx += z.T @ (w[:, None] * z)
            xy += z.T @ (w * dy[c, t])
        if np.linalg.matrix_rank(xx) != k:
            raise IdentificationError('CDH control first-difference regression is rank deficient')
        inv = np.linalg.inv(xx)
        theta = inv @ xy
        if variance:
            for t in range(periods-1):
                c = eligible[:, t]
                n = int(c.sum())
                if not n:
                    continue
                w = weight[c, t+1]
                adjusted = dy[c, t] - dx[c, t] @ theta
                # Upstream uses a fitted-value subtraction and a cohort DOF factor.
                residual[c, t] = adjusted - np.average(adjusted, weights=w) if n >= 2 else dy[c, t]
                factor = math.sqrt(n/(n-1)) if n >= 2 else 1.0
                theta_scores[c] += w[:, None] * centered[c, t] * residual[c, t, None] * factor
            theta_scores = theta_scores @ inv
            theta_scores[first < 2] = 0.0
            theta_scores -= theta / groups
    events = []; contributions = []; supports = []
    for h in range(1, effects+1):
        a = np.zeros((groups, periods))
        center = np.zeros_like(a); dof = np.ones_like(a)
        delta = np.zeros_like(a); dxlong = np.zeros_like(x)
        mass = 0.0
        for t in range(h, periods):
            s = first == t-h+1
            c = first > t
            if only_never:
                c &= first >= periods
            ns, nc = int(s.sum()), int(c.sum())
            if not ns or not nc:
                continue
            w = weight[:, t]
            treated_mass, control_mass = w[s].sum(), w[c].sum()
            mass += treated_mass
            a[s, t] = w[s]
            a[c, t] = -treated_mass * w[c] / control_mass
            delta[:, t] = y[:, t] - y[:, t-h]
            if k:
                dxlong[:, t] = x[:, t] - x[:, t-h]
                delta[:, t] -= dxlong[:, t] @ theta
            if variance:
                for mask, n in ((s, ns), (c, nc)):
                    pool = mask if n >= 2 else (s | c)
                    count = int(pool.sum())
                    center[mask, t] = np.average(delta[pool, t], weights=w[pool])
                    dof[mask, t] = math.sqrt(count/(count-1))
            supports.extend((g, t, h) for g in np.flatnonzero(s))
        if mass == 0:
            continue
        a /= mass
        estimate = float(np.sum(a * delta))
        score = np.zeros(groups)
        if variance:
            score = np.sum(a * dof * (delta-center), axis=1)
            if k:
                m = np.sum(a[:, :, None] * dxlong, axis=(0, 1))
                score -= theta_scores @ m
        events.append({'event_time': h-1, 'estimate': estimate, 'mass': float(mass),
                       'native_se': float(np.linalg.norm(score)) if variance else None})
        contributions.append(score)
    if not events:
        raise IdentificationError('CDH has no estimable switcher/control comparison')
    masses = np.array([event['mass'] for event in events])
    agg_weights = masses/masses.sum()
    native_contribution = np.asarray(contributions).T @ agg_weights
    estimate = float(agg_weights @ [event['estimate'] for event in events])
    return estimate, float(np.linalg.norm(native_contribution)), events, supports, theta


def fit(prepared, options, *, native=False, event_window=None, _cells=None, _variance=True):
    p = prepared
    allowed = {'effects', 'control_group', 'jackknife_support'}
    if set(options)-allowed:
        raise UnsupportedError(f'unsupported CDH options: {sorted(set(options)-allowed)}')
    if p.assignment_unit != p.cluster:
        raise UnsupportedError('CDH currently requires assignment_unit == cluster')
    effects = options.get('effects', 1)
    if event_window is not None:
        if 'effects' in options or len(event_window) != 2 or event_window[0] != 0:
            raise UnsupportedError('CDH accepts a post window (0, H), or effects, but not both')
        effects = event_window[1]+1
    if isinstance(effects, bool) or not isinstance(effects, (int, np.integer)) or effects < 1:
        raise ValueError('CDH effects must be a positive integer')
    control = options.get('control_group', 'not_yet')
    if control not in ('never', 'not_yet'):
        raise UnsupportedError('CDH control_group must be never or not_yet')
    support = options.get('jackknife_support', 'changing')
    if support not in ('changing', 'fixed'):
        raise ValueError('jackknife_support must be changing or fixed')
    if _cells is None:
        times, y, x, weight = compile_cells(p)
    else:
        times, y, x, weight = _cells
    gcount, tcount = y.shape
    ti = {v:i for i,v in enumerate(times)}
    first = np.array([ti[g] if g else tcount for g in p.cohorts])
    estimate,se,events,used,theta = cell_estimate(y,x,weight,first,effects=int(effects),only_never=control=='never',variance=native or _variance)
    result = dict(estimate=estimate, nobs=p.nobs if hasattr(p, "nobs") else len(p.data), nclusters=gcount,
                  target_label='CDH average total effect (binary absorbing treatment)',
                  weighting_scheme='treated group-period mass across supported horizons',
                  covariate_mode='untreated first differences with period effects',
                  control_group=control, jackknife_support=support,
                  support=tuple((str(p.units[g]),float(times[t]),h) for g,t,h in used),
                  events=events, nuisance_coefficients=theta.tolist(),
                  target_compatible=False)
    if native:
        if not np.isfinite(se) or se <= 0:
            raise IdentificationError('CDH native variance is zero or nonfinite')
        stat=estimate/se
        result.update(native_se=se,native_df=float('inf'),native_stat=stat,
                      native_p=math.erfc(abs(stat)/math.sqrt(2)),native_distribution='normal',
                      native_method='CDH dynamic group-level analytic normal')
    return result


def compile_cells(p):
    """Compile assignment-independent weighted group-period primitives once."""
    times = np.sort(p.data[p.time].unique())
    if len(times)<2 or not np.allclose(np.diff(times), np.diff(times)[0], rtol=0, atol=1e-10):
        raise UnsupportedError('CDH requires an equally spaced time grid')
    gcount, tcount = len(p.units), len(times)
    y = np.zeros((gcount,tcount)); x = np.zeros((gcount,tcount,len(p.covariates)))
    weight = np.zeros_like(y)
    gi = {v:i for i,v in enumerate(p.units)}; ti = {v:i for i,v in enumerate(times)}
    for (group, time), block in p.data.groupby([p.assignment_unit,p.time], observed=True):
        i,j = gi[group],ti[time]
        w = block[p.weights].to_numpy() if p.weights else np.ones(len(block))
        weight[i,j] = w.sum()
        y[i,j] = np.average(block[p.y],weights=w)
        if p.covariates:
            x[i,j] = np.average(block[list(p.covariates)],weights=w,axis=0)
    if np.any(weight <= 0):
        raise UnsupportedError('CDH currently requires observations in every group-period cell')
    return times, y, x, weight
