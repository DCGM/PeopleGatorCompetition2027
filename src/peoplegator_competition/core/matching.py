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
    """Maximum total score matching over the eligible pairs.

    Only pairs with ``score >= threshold`` and ``score > 0`` may be matched. Among those,
    the Hungarian algorithm picks the one-to-one matching with the largest total score.
    """

    def match(self, scores: ScoreMatrix, *, threshold: Threshold) -> Matching:
        if scores.ndim != 2:  # noqa: PLR2004 (2-D)
            raise ScoreMatrixError(scores.shape)
        n_rows, n_cols = scores.shape
        if n_rows == 0 or n_cols == 0:
            empty = np.zeros(0, dtype=np.intp)
            return Matching(empty, empty, np.zeros(0, dtype=np.float64), (n_rows, n_cols))

        eligible = (scores >= threshold) & (scores > 0)
        weights = np.where(eligible, scores, 0.0)
        rows, cols = linear_sum_assignment(weights, maximize=True)
        keep = eligible[rows, cols]
        rows, cols = rows[keep].astype(np.intp), cols[keep].astype(np.intp)
        return Matching(rows, cols, scores[rows, cols].astype(np.float64), (n_rows, n_cols))
