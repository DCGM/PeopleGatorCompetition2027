"""Pydantic models for one line of each competition file.

* ``document_id/page_id.jsonl`` in a submission: one :class:`PredictionRecord` per line.
* ``document_id/page_id.jsonl`` in the ground truth: one :class:`GroundTruthRecord` per line,
  the prediction format plus the ``type`` of the box.
* ``metadata.jsonl``: one :class:`IdentityRecord` per known person.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveFloat

type Label = Literal["face", "mention"]
"""What a box shows: a face, or a mention of the person in the text."""

LABELS: tuple[Label, ...] = ("face", "mention")


class Record(BaseModel):
    """Common settings: immutable, no unknown keys, no type coercion."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class BoxRecord(Record):
    """A box in pixels of the page image (decimals allowed), with the identity it is assigned to."""

    id: int
    top: NonNegativeFloat
    left: NonNegativeFloat
    height: PositiveFloat
    width: PositiveFloat

    def as_tuple(self) -> tuple[float, float, float, float]:
        """``(top, left, height, width)``, the row layout of a box array."""
        return (self.top, self.left, self.height, self.width)


class PredictionRecord(BoxRecord):
    """One predicted box. ``id`` is a ``metadata.jsonl`` ID or the participant's own new ID."""


class GroundTruthRecord(BoxRecord):
    """One annotated box. ``id`` is the internal reference ID of the person."""

    type: Label


class IdentityRecord(Record):
    """One known person from ``metadata.jsonl``."""

    id: int
    name: str
    wikidata_id: str | None
    nlcr_aut: str | None
    short_description: str
