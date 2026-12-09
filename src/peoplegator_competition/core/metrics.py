"""Counts, F1 and averaging over labels.

Every predicted box that is paired with a ground-truth box is ``correct`` or ``wrong``.
Every ground-truth box that is not found correctly is ``missed``. Unpaired predictions
are not counted at all, because the data is not annotated exhaustively.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Averaging(StrEnum):
    """How results are combined into one F1: per label, or per unit such as a page."""

    MICRO = "micro"
    """Sum the counts, then compute F1: every box weighs the same."""

    MACRO = "macro"
    """Compute F1 per label (or unit), then take the mean: every label (or unit) weighs the same."""


@dataclass(frozen=True, slots=True)
class Counts:
    correct: int = 0
    wrong: int = 0
    missed: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.correct + other.correct, self.wrong + other.wrong, self.missed + other.missed
        )

    @property
    def is_empty(self) -> bool:
        return self.correct == self.wrong == self.missed == 0

    @property
    def precision(self) -> float:
        return _ratio(self.correct, self.correct + self.wrong)

    @property
    def recall(self) -> float:
        return _ratio(self.correct, self.correct + self.missed)

    @property
    def f1(self) -> float:
        """``2 * correct / (2 * correct + wrong + missed)``; 0 when there is nothing to count."""
        return _ratio(2 * self.correct, 2 * self.correct + self.wrong + self.missed)


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def total[L](counts: Iterable[Mapping[L, Counts]]) -> dict[L, Counts]:
    """Sum per-label counts, for example over pages."""
    result: dict[L, Counts] = {}
    for by_label in counts:
        for label, value in by_label.items():
            result[label] = result.get(label, Counts()) + value
    return result


def average_f1[L](by_label: Mapping[L, Counts], averaging: Averaging) -> float:
    """Combine per-label counts into one F1.

    Labels with nothing to count (no ground truth and no paired predictions) are left out
    of the macro average.
    """
    counted = [c for c in by_label.values() if not c.is_empty]
    if not counted:
        return 0.0
    if averaging is Averaging.MICRO:
        return sum(counted, Counts()).f1
    return _mean(c.f1 for c in counted)


def average_over_units[L](
    units: Iterable[Mapping[L, Counts]], unit_averaging: Averaging, label_averaging: Averaging
) -> float:
    """Combine the per-label counts of several units (pages, documents, ...) into one F1.

    * ``unit_averaging=MICRO``: pool the counts of all units, then combine the labels.
    * ``unit_averaging=MACRO``: score every unit on its own, then take the mean.
      Units with nothing to count are left out.
    """
    units = list(units)
    if unit_averaging is Averaging.MICRO:
        return average_f1(total(units), label_averaging)
    scored = [u for u in units if any(not c.is_empty for c in u.values())]
    if not scored:
        return 0.0
    return _mean(average_f1(u, label_averaging) for u in scored)


def _mean(values: Iterable[float]) -> float:
    return float(np.mean(np.fromiter(values, dtype=np.float64)))
