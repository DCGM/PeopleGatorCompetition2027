"""Axis-aligned boxes as NumPy arrays and vectorised IoU."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

type BoxArray = NDArray[np.float64]
"""Boxes as an ``(n, 4)`` float array of ``top, left, height, width`` rows."""

type ScoreMatrix = NDArray[np.float64]
"""A 2-D float array of pairwise scores, rows by columns."""

BOX_FIELDS = 4


class BoxShapeError(ValueError):
    """An array that should hold boxes does not have shape ``(n, 4)``."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__(f"expected boxes with shape (n, {BOX_FIELDS}), got {shape}")


def as_box_array(boxes: Iterable[tuple[float, float, float, float]]) -> BoxArray:
    """Stack ``(top, left, height, width)`` tuples into a :data:`BoxArray`."""
    array = np.asarray(list(boxes), dtype=np.float64)
    if array.size == 0:
        return np.zeros((0, BOX_FIELDS), dtype=np.float64)
    return validate_boxes(array)


def validate_boxes(boxes: NDArray[np.float64]) -> BoxArray:
    """Check that ``boxes`` has shape ``(n, 4)`` and return it unchanged."""
    if boxes.ndim != 2 or boxes.shape[1] != BOX_FIELDS:  # noqa: PLR2004 (2-D)
        raise BoxShapeError(boxes.shape)
    return boxes


def iou_matrix(a: BoxArray, b: BoxArray) -> ScoreMatrix:
    """Intersection over union of every box in ``a`` with every box in ``b``.

    Returns an ``(len(a), len(b))`` array. Boxes with zero area have IoU 0 with everything.
    """
    a, b = validate_boxes(a), validate_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    a_top, a_left, a_height, a_width = (a[:, i, np.newaxis] for i in range(BOX_FIELDS))
    b_top, b_left, b_height, b_width = (b[np.newaxis, :, i] for i in range(BOX_FIELDS))

    top = np.maximum(a_top, b_top)
    left = np.maximum(a_left, b_left)
    bottom = np.minimum(a_top + a_height, b_top + b_height)
    right = np.minimum(a_left + a_width, b_left + b_width)

    intersection = np.clip(bottom - top, 0.0, None) * np.clip(right - left, 0.0, None)
    union = a_height * a_width + b_height * b_width - intersection
    result: ScoreMatrix = np.zeros_like(intersection)
    _ = np.divide(intersection, union, out=result, where=union > 0)
    return result
