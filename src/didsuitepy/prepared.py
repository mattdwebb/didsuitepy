"""Per-call prepared estimators with a transparent fresh-estimation fallback.

Objects belong to one validated sample and one complete estimator specification.
There is no process-global result cache, hash-only identity, or shared mutable
estimator state between suite calls. Alternative labels do not copy microdata.
"""
from dataclasses import dataclass
from copy import deepcopy
import importlib
import math
import numpy as np
from . import adapters
from .errors import IdentificationError, UnsupportedError


@dataclass(frozen=True)
class _View:
    owner: object
    cohorts: tuple
    omit: object = None

    @property
    def units(self):
        return tuple(u for u in self.owner.source.units if u != self.omit)

    @property
    def cluster_deletion(self):
        return self.omit is not None

    @property
    def parent_cohorts(self):
        return self.owner.source.cohorts if self.cluster_deletion else None

    @property
    def nobs(self):
        return self.owner.nobs - self.owner.counts.get(self.omit, 0)

    @property
    def data(self):
        # Materialize only when a fresh canonical fallback really needs rows.
        p = self.owner.source
        if self.cluster_deletion:
            return p.without_cluster(self.omit).data
        return p.reassigned(self.cohorts).data

    def __getattr__(self, name):
        return getattr(self.owner.source, name)


class PreparedEvaluator:
    def __init__(self, name, source, options, event_window=None):
        self.name, self.source = name, source
        self.options = dict(options)
        self.window = event_window
        self.nobs = len(source.data)
        self.counts = source.data.groupby(source.cluster, observed=True).size().to_dict()
        period_owners = source.data.groupby(source.time, observed=True)[source.cluster].unique()
        self.unique_time_owners = {owners[0] for owners in period_owners if len(owners) == 1}
        self.design = None
        self.cells = None
        self.event_variance = False
        self.observed_results = {}
        self.flex_delete_safe = False
        self.enabled = name == 'cdh' or name in adapters.LEGACY

    def for_sample(self, source):
        # In particular, nonzero sharp nulls require new outcome primitives.
        return type(self)(self.name, source, self.options, self.window)

    def reassigned(self, p, labels):
        if self.enabled and p is self.source:
            labels = tuple(float(v) for v in labels)
            if len(labels) != len(p.units):
                raise ValueError('assignment length differs from assignment units')
            return _View(self, labels)
        return p.reassigned(labels)

    def without_cluster(self, p, label):
        if self.enabled and p is self.source and p.assignment_unit == p.cluster:
            cohorts = tuple(g for u,g in zip(p.units,p.cohorts) if u != label)
            return _View(self, cohorts, label)
        return p.without_cluster(label)

    def _legacy(self, p, native, omit):
        if self.design is None:
            try:
                module = importlib.import_module(adapters.PACKAGES[self.name])
            except ModuleNotFoundError as exc:
                raise UnsupportedError(f'{adapters.PACKAGES[self.name]} or a dependency is not installed: {exc.name}') from exc
            self.design = adapters._legacy_design(self.name, self.source, self.options, module, self.window)
            if tuple(self.design.states) != self.source.units:
                raise ValueError('prepared backend assignment ordering differs from the suite')
            if self.name == 'flex':
                # Deletion changes the canonical centering/scaling basis. Keep
                # fresh QR/SVD rank decisions for ill-conditioned/sparse cells.
                blocks = self.design.vv
                eigen = np.linalg.eigvalsh(blocks)
                self.flex_delete_safe = bool(np.all(eigen[..., 0] > 1e-8 * np.maximum(1., eigen[..., -1])))
        if omit is not None and (native or omit in self.unique_time_owners or
                                 (self.name == 'flex' and not self.flex_delete_safe)):
            return adapters.fit(self.name, p, self.options, native=native, event_window=self.window)
        assignment = np.asarray(self.source.cohorts if omit is not None else p.cohorts, float)
        self.design.assignment = assignment.copy()
        # CDH-style assignment counts are fixed by the RI generator, but honor
        # the actual parent definition even for directly supplied internal views.
        if self.name == 'didint':
            self.design.adoption = 'common' if len(set(assignment)-{0.}) == 1 else 'staggered'
        index = self.source.units.index(omit) if omit is not None else None
        return adapters._legacy_result(self.name, p, self.options, self.design, native, assignment, index)

    def __call__(self, p, native):
        owned = p is self.source or isinstance(p, _View) and p.owner is self
        if not self.enabled or not owned:
            return adapters.fit(self.name, p, self.options, native=native, event_window=self.window)
        if p is self.source and native in self.observed_results:
            return deepcopy(self.observed_results[native])
        omit = p.omit if isinstance(p, _View) else None
        if self.name == 'cdh':
            from . import cdh
            if self.cells is None:
                self.cells = cdh.compile_cells(self.source)
                for value in self.cells:
                    value.setflags(write=False)
            cells = self.cells
            if omit is not None:
                keep = np.array([u != omit for u in self.source.units])
                cells = (cells[0], *(value[keep] for value in cells[1:]))
            result = cdh.fit(p, self.options, native=native, event_window=self.window,
                             _cells=cells, _variance=p is self.source or self.event_variance)
        else:
            result = self._legacy(p, native, omit)
        if not math.isfinite(result['estimate']):
            raise IdentificationError('nonfinite estimate')
        if native and (not math.isfinite(result['native_se']) or result['native_se'] <= 0):
            raise IdentificationError('zero or nonfinite native standard error')
        if p is self.source:
            self.observed_results[native] = deepcopy(result)
        return result


def make_evaluator(name, prepared, options, event_window=None):
    return PreparedEvaluator(name, prepared, options, event_window)
