"""Public interface to RTIC-R1. Each class has an ordered matrix of embeddings."""
from dataclasses import dataclass
import numpy as np
from cross.public.readouts import choose
from revision.public.kernels import scan


def _unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("Expected a nonempty matrix of embeddings")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Every vector must have a finite positive norm")
    return np.ascontiguousarray(x / norms)


@dataclass(frozen=True)
class Decision:
    label: str
    scores: dict
    vertices: dict


class RTIC:
    """Labels break ties in insertion order. Each class uses local indices."""

    def __init__(self, registry):
        self._data = {}
        self.dim = None
        for name, matrix in registry.items():
            self.add(name, matrix)
        if not self._data:
            raise ValueError("Empty catalog")

    def add(self, label, embeddings):
        """Append a new intent. Preprocessing only touches its own examples."""
        if not isinstance(label, str) or not label or label in self._data:
            raise ValueError("Use a new nonempty string label")
        x = _unit_rows(embeddings)
        if self.dim is not None and x.shape[1] != self.dim:
            raise ValueError("Mismatched dimensions")
        L = np.maximum(0., 2. - 2. * (x @ x.T))
        np.fill_diagonal(L, 0.)
        self.dim = x.shape[1]
        self._data[label] = (x, L)

    def _classes(self, query):
        q = _unit_rows([query])[0]
        if q.size != self.dim:
            raise ValueError("Mismatched dimensions")
        for c, (x, L) in self._data.items():
            yield c, np.ascontiguousarray(2. - 2. * (x @ q)), L, x, q

    def classify(self, query):
        """Algorithm 1. Scores are squared distances on normalized inputs."""
        scores, vertices = {}, {}
        for c, d, L, x, q in self._classes(query):
            dist, i, j, k = choose(d, L, 4, 6, x, q)
            scores[c] = float(dist)
            vertices[c] = tuple(int(t) for t in (i, j, k) if t >= 0)
        return Decision(min(scores, key=scores.get), scores, vertices)

    def compare(self, query):
        """Return per-class scores from each matched variant."""
        scores = {key:{} for key in ('NE','NS','NT','RE','RS','RT')}
        for c, d, L, x, q in self._classes(query):
            for prefix, mode, size in [('N',0,3), ('R',2,len(d))]:
                boundary, line, filled, _, _ = scan(d,L,mode,size,False,x,q)
                for suffix, val in zip('EST', (boundary,line,filled)):
                    scores[prefix+suffix][c] = float(val)
        return scores

    def certificate(self, query):
        """Sufficient test for agreement with C. Inconclusive returns False."""
        scores, bounds = {}, {}
        for c, d, L, x, q in self._classes(query):
            _, _, scores[c], bounds[c], _ = scan(d, L, 2, len(d), True, x, q)
        winner = min(scores, key=scores.get)
        if any(not np.isfinite(scores[c]) or not np.isfinite(bounds[c]) for c in scores):
            return winner, False, -np.inf
        margin = min((scores[c]-scores[winner]-bounds[c]
                      for c in scores if c != winner), default=np.inf)
        return winner, bool(margin > 1e-10), float(margin)
