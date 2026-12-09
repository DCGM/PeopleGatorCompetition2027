"""One-to-one matching on a matrix of pairwise scores.

The same abstraction matches predicted boxes to ground-truth boxes (scores are IoU) and
participants' new identities to hidden ground-truth identities (scores are shared boxes).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from peoplegator_competition.core.boxes import ScoreMatrix

type IndexArray = NDArray[np.intp]
type Threshold = float | NDArray[np.float64]
"""One threshold, or an array of thresholds that broadcasts to the score matrix."""


class ScoreMatrixError(ValueError):
    """The score matrix is not 2-D."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__(f"expected a 2-D score matrix, got shape {shape}")


@dataclass(frozen=True, slots=True)
class Matching:
    """Matched ``(row, col)`` pairs with their scores, for a matrix of ``shape``."""

    rows: IndexArray
    cols: IndexArray
    scores: NDArray[np.float64]
    shape: tuple[int, int]

    def __len__(self) -> int:
        return len(self.rows)

    def pairs(self) -> list[tuple[int, int, float]]:
        """The matched pairs as ``(row, col, score)`` tuples."""
        return [
            (int(r), int(c), float(s))
            for r, c, s in zip(self.rows, self.cols, self.scores, strict=True)
        ]

    def unmatched_rows(self) -> IndexArray:
        return np.setdiff1d(np.arange(self.shape[0], dtype=np.intp), self.rows)

    def unmatched_cols(self) -> IndexArray:
        return np.setdiff1d(np.arange(self.shape[1], dtype=np.intp), self.cols)


class Matcher(Protocol):
    """Pairs rows with columns one-to-one, given their pairwise scores.

    Only pairs with ``score >= threshold`` (and ``score > 0``) are eligible to be matched.
    ``threshold`` is one number, or an array that broadcasts to ``scores``, e.g. one
    threshold per row with shape ``(n_rows, 1)``.
    """

    def match(self, scores: ScoreMatrix, *, threshold: Threshold) -> Matching: ...


@dataclass(frozen=True, slots=True)
class HungarianMatcher:
    """Maximum total score matching over the eligible pairs, with a fixed tie-break.

    Only pairs with ``score >= threshold`` and ``score > 0`` may be matched. Among those, the
    matching has the largest total score (Hungarian algorithm). When several matchings reach
    that total, rows are settled in order and each takes the first column that still allows
    the optimal total. The result therefore does not depend on which optimal solution a
    solver happens to return.
    """

    def match(self, scores: ScoreMatrix, *, threshold: Threshold) -> Matching:
        if scores.ndim != 2:  # noqa: PLR2004 (2-D)
            raise ScoreMatrixError(scores.shape)
        n_rows, n_cols = scores.shape
        eligible = (scores >= threshold) & (scores > 0)
        weights = np.where(eligible, scores, 0.0)

        pairs: list[tuple[int, int]] = []
        for rows, cols in _components(eligible):
            sub = weights[np.ix_(rows, cols)]
            pairs += [(rows[r], cols[c]) for r, c in _first_optimal_assignment(sub)]
        pairs.sort()
        row_index = np.array([r for r, _ in pairs], dtype=np.intp)
        col_index = np.array([c for _, c in pairs], dtype=np.intp)
        return Matching(
            row_index, col_index, scores[row_index, col_index].astype(np.float64), (n_rows, n_cols)
        )


def _components(eligible: NDArray[np.bool_]) -> list[tuple[list[int], list[int]]]:
    """Split the eligible pairs into independent groups (connected components)."""
    n_rows = eligible.shape[0]
    parent = list(range(n_rows + eligible.shape[1]))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_rows, edge_cols = np.nonzero(eligible)
    for r, c in zip(edge_rows.tolist(), edge_cols.tolist(), strict=True):
        parent[find(r)] = find(n_rows + c)

    groups: dict[int, tuple[list[int], list[int]]] = {}
    for r in sorted(set(edge_rows.tolist())):
        groups.setdefault(find(r), ([], []))[0].append(r)
    for c in sorted(set(edge_cols.tolist())):
        groups.setdefault(find(n_rows + c), ([], []))[1].append(c)
    return list(groups.values())


def _optimum(weights: NDArray[np.float64]) -> float:
    if weights.size == 0 or not weights.any():
        return 0.0
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return float(weights[rows, cols].sum())


def _first_optimal_assignment(weights: NDArray[np.float64]) -> list[tuple[int, int]]:
    """The optimal assignment that, row by row, takes the earliest possible column."""
    n_rows, n_cols = weights.shape
    if n_rows == 1 and n_cols == 1:
        return [(0, 0)] if weights[0, 0] > 0 else []
    best = _optimum(weights)
    tolerance = 1e-9 * max(1.0, best)
    free_rows, free_cols = list(range(n_rows)), list(range(n_cols))
    fixed: list[tuple[int, int]] = []
    fixed_total = 0.0
    for r in range(n_rows):
        free_rows.remove(r)
        for c in free_cols:
            if weights[r, c] <= 0:
                continue
            rest = [x for x in free_cols if x != c]
            total = fixed_total + weights[r, c] + _optimum(weights[np.ix_(free_rows, rest)])
            if total >= best - tolerance:
                fixed.append((r, c))
                fixed_total += float(weights[r, c])
                free_cols = rest
                break
    return fixed
