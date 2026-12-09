"""Evaluate predictions against the ground truth, page by page.

1. :func:`match_page` pairs predicted boxes with ground-truth boxes on one page
   (IoU threshold, then maximum total IoU).
2. :func:`map_new_identities` matches the participant's new IDs to the hidden people,
   across the whole collection, by how many paired boxes they share.
3. :func:`score_page` decides every box: correct, wrong ID, missed or ignored.
4. :func:`evaluate` runs all three and adds up the counts per label.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

import numpy as np

from peoplegator_competition.core.boxes import as_box_array, iou_matrix
from peoplegator_competition.core.matching import HungarianMatcher, Matcher
from peoplegator_competition.core.metrics import (
    Averaging,
    Counts,
    average_f1,
    average_over_units,
    total,
)
from peoplegator_competition.eval.defaults import DEFAULTS
from peoplegator_competition.io.dataset import (
    Annotation,
    GroundTruth,
    PageAnnotations,
    PageKey,
    Predictions,
)
from peoplegator_competition.io.records import (
    LABELS,
    GroundTruthRecord,
    Label,
    PredictionRecord,
)


@dataclass(frozen=True, slots=True)
class IouThresholds:
    """Minimum IoU for a predicted box to be paired with a ground-truth box of each type."""

    face: float = DEFAULTS.iou_threshold.face
    mention: float = DEFAULTS.iou_threshold.mention

    def for_label(self, label: Label) -> float:
        return self.face if label == "face" else self.mention

    def as_dict(self) -> dict[Label, float]:
        return {label: self.for_label(label) for label in LABELS}


type GroundTruthBox = Annotation[GroundTruthRecord]
type PredictedBox = Annotation[PredictionRecord]


class Pooling(StrEnum):
    """Over which units the dataset-level F1 is computed."""

    DATASET = "dataset"
    """Pool all boxes of the dataset, then compute F1 (micro): every box weighs the same."""

    DOCUMENT = "document"
    """Compute F1 per document, then take the mean (macro): every document weighs the same."""

    PAGE = "page"
    """Compute F1 per page, then take the mean (macro): every page weighs the same."""


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Settings of :func:`evaluate`."""

    iou_thresholds: IouThresholds = field(default_factory=IouThresholds)
    """Boxes can only be paired if their IoU is at least the threshold of the ground-truth type."""
    min_shared: float = DEFAULTS.min_shared_boxes
    """A new ID can only be mapped to a hidden person it shares at least this many boxes with."""
    matcher: Matcher = field(default_factory=HungarianMatcher)
    """Used for both the box matching and the identity mapping."""
    label_averaging: Averaging = Averaging.MACRO
    """How faces and mentions are combined into one F1."""
    pooling: Pooling = Pooling.DATASET
    """Over which units the final F1 is computed: the whole dataset, documents or pages."""


class Status(StrEnum):
    CORRECT = "correct"
    """Paired with a ground-truth box, and the (mapped) ID is right."""

    WRONG_ID = "wrong_id"
    """Paired with a ground-truth box, but the (mapped) ID is wrong."""

    MISSED = "missed"
    """A ground-truth box with no paired prediction."""

    IGNORED = "ignored"
    """A prediction paired with no ground-truth box. Not counted: data is not exhaustive."""


@dataclass(frozen=True, slots=True)
class BoxPair:
    gt: GroundTruthBox
    pred: PredictedBox
    iou: float


@dataclass(frozen=True, slots=True)
class PageMatch:
    """The box matching of one page."""

    page: PageKey
    pairs: tuple[BoxPair, ...]
    unmatched_gt: tuple[GroundTruthBox, ...]
    unmatched_pred: tuple[PredictedBox, ...]


@dataclass(frozen=True, slots=True)
class Decision:
    """The outcome for one box, traceable to its source lines."""

    status: Status
    gt: GroundTruthBox | None
    pred: PredictedBox | None
    iou: float | None = None
    resolved_id: int | None = None
    """The prediction's ID after new IDs are mapped; ``None`` if it maps to no one."""

    @property
    def label(self) -> Label | None:
        return self.gt.record.type if self.gt is not None else None


@dataclass(frozen=True, slots=True)
class PageResult:
    page: PageKey
    decisions: tuple[Decision, ...]
    counts: Mapping[Label, Counts]

    @property
    def ignored(self) -> int:
        return sum(d.status is Status.IGNORED for d in self.decisions)

    def f1(self, label_averaging: Averaging = Averaging.MACRO) -> float:
        """F1 of this page; faces and mentions combined by ``label_averaging``."""
        return average_f1(self.counts, label_averaging)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    pages: Mapping[PageKey, PageResult]
    identity_map: Mapping[int, int]
    """Participant's new ID -> hidden ground-truth ID."""
    counts: Mapping[Label, Counts]
    """Counts per label, summed over all pages."""
    config: EvaluationConfig = field(default_factory=EvaluationConfig)
    """The settings the evaluation ran with, including how :attr:`f1` is averaged."""
    extra_pages: tuple[PageKey, ...] = field(default=())
    """Predicted pages that are not in the ground truth (not evaluated)."""

    @property
    def documents(self) -> dict[UUID, dict[Label, Counts]]:
        """Counts per label, summed over the pages of each document."""
        by_document: dict[UUID, list[Mapping[Label, Counts]]] = defaultdict(list)
        for key, page in self.pages.items():
            by_document[key.document_id].append(page.counts)
        return {doc: total(pages) for doc, pages in sorted(by_document.items())}

    @property
    def f1(self) -> float:
        """The final F1, averaged as set in :attr:`config`.

        ``config.pooling`` chooses the units: the whole dataset (micro), or documents or pages
        (macro, each unit weighs the same). Within a unit, faces and mentions are combined
        by ``config.label_averaging``.
        """
        label_averaging, pooling = self.config.label_averaging, self.config.pooling
        if pooling is Pooling.DATASET:
            return average_f1(self.counts, label_averaging)
        units = (
            self.documents.values()
            if pooling is Pooling.DOCUMENT
            else (p.counts for p in self.pages.values())
        )
        return average_over_units(units, Averaging.MACRO, label_averaging)


def match_page(
    gt: PageAnnotations[GroundTruthRecord],
    pred: PageAnnotations[PredictionRecord] | None,
    matcher: Matcher,
    *,
    iou_thresholds: IouThresholds | None = None,
) -> PageMatch:
    """Pair the predicted boxes of one page with its ground-truth boxes.

    One joint matching over faces and mentions, so a prediction pairs with at most one box;
    each ground-truth box only accepts predictions above the threshold for its type.
    """
    thresholds = iou_thresholds or IouThresholds()
    gt_boxes = gt.boxes
    pred_boxes = pred.boxes if pred is not None else ()
    scores = iou_matrix(
        as_box_array(b.record.as_tuple() for b in gt_boxes),
        as_box_array(b.record.as_tuple() for b in pred_boxes),
    )
    per_row = np.array(
        [thresholds.for_label(b.record.type) for b in gt_boxes], dtype=np.float64
    ).reshape(-1, 1)
    matching = matcher.match(scores, threshold=per_row)
    return PageMatch(
        page=gt.page,
        pairs=tuple(BoxPair(gt_boxes[r], pred_boxes[c], s) for r, c, s in matching.pairs()),
        unmatched_gt=tuple(gt_boxes[int(i)] for i in matching.unmatched_rows()),
        unmatched_pred=tuple(pred_boxes[int(i)] for i in matching.unmatched_cols()),
    )


def map_new_identities(
    matches: Iterable[PageMatch],
    known_ids: Collection[int],
    matcher: Matcher,
    *,
    min_shared: float = DEFAULTS.min_shared_boxes,
) -> dict[int, int]:
    """Match the participant's new IDs one-to-one to the hidden ground-truth people.

    The score of a pair (new ID, hidden ID) is how many paired boxes they share over the
    whole collection; the matching maximises the total.
    """
    shared: Counter[tuple[int, int]] = Counter()
    for match in matches:
        for pair in match.pairs:
            if pair.pred.record.id not in known_ids and pair.gt.record.id not in known_ids:
                shared[pair.pred.record.id, pair.gt.record.id] += 1
    if not shared:
        return {}

    new_ids = sorted({n for n, _ in shared})
    hidden_ids = sorted({h for _, h in shared})
    row_of_new_id = {new_id: row for row, new_id in enumerate(new_ids)}
    col_of_hidden_id = {hidden_id: col for col, hidden_id in enumerate(hidden_ids)}
    scores = np.zeros((len(new_ids), len(hidden_ids)), dtype=np.float64)
    for (new_id, hidden_id), count in shared.items():
        scores[row_of_new_id[new_id], col_of_hidden_id[hidden_id]] = count

    matching = matcher.match(scores, threshold=min_shared)
    return {new_ids[r]: hidden_ids[c] for r, c, _ in matching.pairs()}


def score_page(
    match: PageMatch, known_ids: Collection[int], identity_map: Mapping[int, int]
) -> PageResult:
    """Decide every box of one page and count the decisions per label."""

    def resolve(pred_id: int) -> int | None:
        return pred_id if pred_id in known_ids else identity_map.get(pred_id)

    decisions: list[Decision] = []
    for pair in match.pairs:
        resolved = resolve(pair.pred.record.id)
        status = Status.CORRECT if resolved == pair.gt.record.id else Status.WRONG_ID
        decisions.append(Decision(status, pair.gt, pair.pred, pair.iou, resolved))
    decisions.extend(Decision(Status.MISSED, gt, None) for gt in match.unmatched_gt)
    decisions.extend(
        Decision(Status.IGNORED, None, pred, resolved_id=resolve(pred.record.id))
        for pred in match.unmatched_pred
    )
    return PageResult(match.page, tuple(decisions), _count(decisions))


def _count(decisions: Iterable[Decision]) -> dict[Label, Counts]:
    correct: Counter[Label] = Counter()
    wrong: Counter[Label] = Counter()
    found_wrong_or_missing: Counter[Label] = Counter()
    for d in decisions:
        label = d.label
        if label is None:
            continue
        if d.status is Status.CORRECT:
            correct[label] += 1
        else:
            found_wrong_or_missing[label] += 1
            if d.status is Status.WRONG_ID:
                wrong[label] += 1
    return {
        label: Counts(correct[label], wrong[label], found_wrong_or_missing[label])
        for label in LABELS
    }


def evaluate(
    ground_truth: GroundTruth,
    predictions: Predictions,
    known_ids: Collection[int],
    config: EvaluationConfig | None = None,
) -> EvaluationResult:
    """Evaluate a submission. ``known_ids`` are the IDs listed in ``metadata.jsonl``."""
    config = config or EvaluationConfig()
    known = frozenset(known_ids)
    matches = [
        match_page(gt, predictions.get(key), config.matcher, iou_thresholds=config.iou_thresholds)
        for key, gt in ground_truth.items()
    ]
    identity_map = map_new_identities(matches, known, config.matcher, min_shared=config.min_shared)
    pages = {m.page: score_page(m, known, identity_map) for m in matches}
    return EvaluationResult(
        pages=pages,
        identity_map=identity_map,
        counts=total(p.counts for p in pages.values()),
        config=config,
        extra_pages=tuple(sorted(set(predictions) - set(ground_truth))),
    )
