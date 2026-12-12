"""Call-owned exact sharing of linear-estimator primitive cross-products."""
import numpy as np


class LinearMoments:
    """At most one compatible sample per invocation; no hash-only identity.

    Covariate order, outcome, observation weights, row indexing, state labels
    and time basis must all agree. Assignment-specific models are not cached.
    """
    def __init__(self):
        self._key = self._value = None

    def get(self, key):
        if self._key is None or len(key) != len(self._key):
            return None
        return self._value if all(np.array_equal(a,b) for a,b in zip(key,self._key)) else None

    def put(self, key, value):
        if self._key is not None:
            return
        self._key = tuple(np.array(v,copy=True) for v in key)
        self._value = tuple(np.array(v,copy=True) for v in value)
        for a in self._key+self._value:a.setflags(write=False)
