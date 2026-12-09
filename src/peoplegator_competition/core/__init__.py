"""Format-independent building blocks: boxes and IoU, matching, metrics."""

from peoplegator_competition.core.boxes import (
    BoxArray,
    BoxShapeError,
    ScoreMatrix,
    as_box_array,
    iou_matrix,
    validate_boxes,
)
from peoplegator_competition.core.matching import (
    HungarianMatcher,
    Matcher,
    Matching,
    ScoreMatrixError,
    Threshold,
)
from peoplegator_competition.core.metrics import (
    Averaging,
    Counts,
    average_f1,
    average_over_units,
    total,
)

__all__ = [
    "Averaging",
    "BoxArray",
    "BoxShapeError",
    "Counts",
    "HungarianMatcher",
    "Matcher",
    "Matching",
    "ScoreMatrix",
    "ScoreMatrixError",
    "Threshold",
    "as_box_array",
    "average_f1",
    "average_over_units",
    "iou_matrix",
    "total",
    "validate_boxes",
]
