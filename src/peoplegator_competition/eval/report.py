"""The evaluation result as a serializable Pydantic report.

Save it with ``report.model_dump_json(indent=2)`` and read it back with
``EvaluationReport.model_validate_json(text)``.
"""

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from peoplegator_competition.core.metrics import Averaging, Counts
from peoplegator_competition.eval.evaluate import (
    Decision,
    EvaluationResult,
    PageResult,
    Pooling,
    Status,
)
from peoplegator_competition.io.dataset import Annotation, IdentitySplit
from peoplegator_competition.io.records import BoxRecord, Label


class ReportModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BoxReport(ReportModel):
    """A box and the file and line it came from."""

    file: str
    line: int
    id: int
    top: float
    left: float
    height: float
    width: float

    @classmethod
    def of(cls, box: Annotation[BoxRecord]) -> "BoxReport":
        r = box.record
        return cls(
            file=box.source.file,
            line=box.source.line,
            id=r.id,
            top=r.top,
            left=r.left,
            height=r.height,
            width=r.width,
        )


class DecisionReport(ReportModel):
    status: Status
    label: Label | None
    iou: float | None
    resolved_id: int | None
    ground_truth: BoxReport | None
    prediction: BoxReport | None

    @classmethod
    def of(cls, d: Decision) -> "DecisionReport":
        return cls(
            status=d.status,
            label=d.label,
            iou=d.iou,
            resolved_id=d.resolved_id,
            ground_truth=BoxReport.of(d.gt) if d.gt is not None else None,
            prediction=BoxReport.of(d.pred) if d.pred is not None else None,
        )


class CountsReport(ReportModel):
    correct: int
    wrong: int
    missed: int
    f1: float

    @classmethod
    def of(cls, c: Counts) -> "CountsReport":
        return cls(correct=c.correct, wrong=c.wrong, missed=c.missed, f1=c.f1)


class PageReport(ReportModel):
    document_id: UUID
    page_id: UUID
    f1: float
    ignored: int
    counts: dict[Label, CountsReport]
    decisions: list[DecisionReport]

    @classmethod
    def of(cls, page: PageResult, label_averaging: Averaging) -> "PageReport":
        return cls(
            document_id=page.page.document_id,
            page_id=page.page.page_id,
            f1=page.f1(label_averaging),
            ignored=page.ignored,
            counts={label: CountsReport.of(c) for label, c in page.counts.items()},
            decisions=[DecisionReport.of(d) for d in page.decisions],
        )


class ConfigReport(ReportModel):
    iou_thresholds: dict[Label, float]
    min_shared: float
    label_averaging: Averaging
    pooling: Pooling


class IdentityMapping(ReportModel):
    """One of the participant's new IDs and the hidden person it was matched to."""

    new_id: int
    hidden_id: int


class IdentitiesReport(ReportModel):
    known: list[int]
    hidden: list[int]
    mapping: list[IdentityMapping]


class InputsReport(ReportModel):
    ground_truth: str
    predictions: str
    metadata: str
    """The public metadata.jsonl whose IDs count as known."""


class EvaluationReport(ReportModel):
    f1: float
    """The final score, averaged as set in ``config``."""
    config: ConfigReport
    counts: dict[Label, CountsReport]
    """Counts per label over the whole dataset."""
    ignored: int
    """Predictions paired with no ground-truth box, over the whole dataset (not counted)."""
    identities: IdentitiesReport
    inputs: InputsReport
    extra_pages: list[str]
    """Predicted pages that are not in the ground truth (not evaluated)."""
    pages: list[PageReport]

    @classmethod
    def of(
        cls, result: EvaluationResult, identities: IdentitySplit, inputs: InputsReport
    ) -> "EvaluationReport":
        config = result.config
        pages = [PageReport.of(p, config.label_averaging) for p in result.pages.values()]
        return cls(
            f1=result.f1,
            config=ConfigReport(
                iou_thresholds=config.iou_thresholds.as_dict(),
                min_shared=config.min_shared,
                label_averaging=config.label_averaging,
                pooling=config.pooling,
            ),
            counts={label: CountsReport.of(c) for label, c in result.counts.items()},
            ignored=sum(p.ignored for p in pages),
            identities=IdentitiesReport(
                known=sorted(identities.known_ids),
                hidden=sorted(identities.hidden_ids),
                mapping=[
                    IdentityMapping(new_id=n, hidden_id=h)
                    for n, h in sorted(result.identity_map.items())
                ],
            ),
            inputs=inputs,
            extra_pages=[str(p) for p in result.extra_pages],
            pages=pages,
        )
