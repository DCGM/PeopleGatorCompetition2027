"""Default evaluation settings, read from ``evaluation_defaults.json``.

That file is the single place to change the defaults. The evaluator reads it here, and the
competition website reads the same file (``web/evaluation_defaults.json`` links to it).
"""

from importlib.resources import files
from typing import Annotated

from pydantic import Field

from peoplegator_competition.io.records import Record

DEFAULTS_FILE = "evaluation_defaults.json"

type Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class IouThresholdRecord(Record):
    """Minimum IoU for a pair to be eligible, by the type of the ground-truth box."""

    face: Fraction
    mention: Fraction


class EvaluationDefaults(Record):
    iou_threshold: IouThresholdRecord
    min_shared_boxes: Annotated[float, Field(ge=0.0)]
    """A new ID can only be mapped to a hidden person it shares at least this many boxes with."""


def load_defaults() -> EvaluationDefaults:
    text = files("peoplegator_competition").joinpath(DEFAULTS_FILE).read_text(encoding="utf-8")
    return EvaluationDefaults.model_validate_json(text)


DEFAULTS = load_defaults()
