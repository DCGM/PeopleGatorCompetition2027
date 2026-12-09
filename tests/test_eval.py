import json
from pathlib import Path

import pytest

from demo import DOCUMENT, GROUND_TRUTH, PAGE, write_jsonl
from peoplegator_competition.core import Averaging, Counts
from peoplegator_competition.eval import (
    DEFAULTS,
    EvaluationConfig,
    IouThresholds,
    Pooling,
    Status,
    evaluate,
)
from peoplegator_competition.io import load_ground_truth, load_identities, load_predictions


def test_website_example(gt_dir: Path, pred_dir: Path, public_metadata: Path) -> None:
    """The numbers shown by the demo on the competition website."""
    gt, pred = load_ground_truth(gt_dir), load_predictions(pred_dir)
    known = load_identities(public_metadata).keys()
    result = evaluate(gt, pred, known)

    assert result.counts == {"face": Counts(4, 1, 2), "mention": Counts(5, 1, 1)}
    assert result.f1 == pytest.approx(0.78, abs=0.005)
    micro = evaluate(gt, pred, known, EvaluationConfig(label_averaging=Averaging.MICRO))
    assert micro.f1 == pytest.approx(18 / 23)
    assert result.identity_map == {101: 7, 102: 8}

    (page,) = result.pages.values()
    assert page.ignored == 1
    ignored = next(d for d in page.decisions if d.status is Status.IGNORED)
    assert ignored.pred is not None
    assert ignored.pred.source.line == 5
    wrong = [d for d in page.decisions if d.status is Status.WRONG_ID]
    assert sorted((d.pred.record.id, d.gt.record.id) for d in wrong if d.pred and d.gt) == [
        (5, 3),
        (103, 8),
    ]


def test_missing_prediction_file_counts_everything_as_missed(gt_dir: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = evaluate(load_ground_truth(gt_dir), load_predictions(empty), [1, 2, 3, 4, 5, 6])
    assert result.counts == {"face": Counts(0, 0, 6), "mention": Counts(0, 0, 6)}
    assert result.f1 == 0.0


def test_perfect_prediction(gt_dir: Path, tmp_path: Path) -> None:
    # The ground truth as a submission, with the hidden people 7 and 8 under new IDs.
    new_ids: dict[object, object] = {7: 107, 8: 108}
    rows: list[dict[str, object]] = []
    for row in GROUND_TRUTH:
        pred = {k: v for k, v in row.items() if k != "type"}
        pred["id"] = new_ids.get(pred["id"], pred["id"])
        rows.append(pred)
    write_jsonl(tmp_path / "pred" / DOCUMENT / f"{PAGE}.jsonl", rows)
    result = evaluate(
        load_ground_truth(gt_dir), load_predictions(tmp_path / "pred"), [1, 2, 3, 4, 5, 6]
    )
    assert result.f1 == 1.0
    assert result.identity_map == {107: 7, 108: 8}


def test_iou_threshold_is_passed_to_the_matcher(gt_dir: Path, pred_dir: Path) -> None:
    gt, pred = load_ground_truth(gt_dir), load_predictions(pred_dir)
    known = [1, 2, 3, 4, 5, 6]
    # At the defaults (face 0.3, mention 0.2), 11 of the 12 predictions pair. At 0.9 the three
    # looser face boxes (IoU 0.80-0.85) drop out too: 4 predictions ignored, 4 faces missed.
    strict = evaluate(gt, pred, known, EvaluationConfig(IouThresholds(face=0.9, mention=0.9)))
    assert strict.counts == {"face": Counts(2, 0, 4), "mention": Counts(5, 1, 1)}
    (page,) = strict.pages.values()
    assert page.ignored == 4


def test_pooling_over_dataset_documents_and_pages(gt_dir: Path, pred_dir: Path) -> None:
    # Document 1: the demo page, plus a one-face page predicted perfectly.
    # Document 2: a one-mention page that is missed.
    page_2 = "11111111-1111-4111-8111-111111111111"
    doc_2, page_3 = "22222222-2222-4222-8222-222222222222", "33333333-3333-4333-8333-333333333333"
    face = {"id": 1, "top": 0, "left": 0, "height": 100, "width": 100}
    mention = {"id": 3, "top": 200, "left": 0, "height": 20, "width": 200}
    write_jsonl(gt_dir / DOCUMENT / f"{page_2}.jsonl", [face | {"type": "face"}])
    write_jsonl(gt_dir / doc_2 / f"{page_3}.jsonl", [mention | {"type": "mention"}])
    write_jsonl(pred_dir / DOCUMENT / f"{page_2}.jsonl", [face])

    gt, pred = load_ground_truth(gt_dir), load_predictions(pred_dir)

    def f1(pooling: Pooling) -> float:
        config = EvaluationConfig(label_averaging=Averaging.MICRO, pooling=pooling)
        return evaluate(gt, pred, range(1, 7), config).f1

    page_1_f1, page_2_f1, page_3_f1 = 18 / 23, 1.0, 0.0
    # Dataset: pool all boxes. Correct 9 + 1, wrong 2, missed 3 + 1.
    assert f1(Pooling.DATASET) == pytest.approx(20 / 26)
    # Documents: document 1 pools pages 1 and 2 (20 / 25), document 2 scores 0.
    assert f1(Pooling.DOCUMENT) == pytest.approx((20 / 25 + 0.0) / 2)
    # Pages: every page weighs the same.
    assert f1(Pooling.PAGE) == pytest.approx((page_1_f1 + page_2_f1 + page_3_f1) / 3)


def test_default_config_averages_labels_macro_over_the_dataset(
    gt_dir: Path, pred_dir: Path
) -> None:
    result = evaluate(load_ground_truth(gt_dir), load_predictions(pred_dir), range(1, 7))
    assert result.config.label_averaging is Averaging.MACRO
    assert result.config.pooling is Pooling.DATASET
    assert result.f1 == pytest.approx((8 / 11 + 10 / 12) / 2)


def test_default_thresholds(gt_dir: Path, tmp_path: Path) -> None:
    # A loose box on Kollár's face: IoU 0.31, just above the default face threshold of 0.3.
    loose = {"id": 6, "top": 560, "left": 640, "height": 250, "width": 200}
    write_jsonl(tmp_path / "pred" / DOCUMENT / f"{PAGE}.jsonl", [loose])
    gt, pred = load_ground_truth(gt_dir), load_predictions(tmp_path / "pred")

    default = evaluate(gt, pred, range(1, 7))
    assert default.config.iou_thresholds == IouThresholds(face=0.3, mention=0.2)
    assert default.counts["face"].correct == 1

    at_half = evaluate(
        gt, pred, range(1, 7), EvaluationConfig(IouThresholds(face=0.5, mention=0.5))
    )
    assert at_half.counts["face"].correct == 0
    (page,) = at_half.pages.values()
    assert page.ignored == 1


def test_faces_and_mentions_have_separate_thresholds(gt_dir: Path, pred_dir: Path) -> None:
    gt, pred = load_ground_truth(gt_dir), load_predictions(pred_dir)
    # Strict for faces, loose for mentions: the three looser face boxes (IoU 0.80-0.85) no
    # longer pair; mentions are as before.
    config = EvaluationConfig(IouThresholds(face=0.9, mention=0.1))
    result = evaluate(gt, pred, range(1, 7), config)
    assert result.counts == {"face": Counts(2, 0, 4), "mention": Counts(5, 1, 1)}
    # And the other way round: faces as before, every mention box (IoU 0.90-0.94) too loose.
    config = EvaluationConfig(IouThresholds(face=0.1, mention=0.95))
    result = evaluate(gt, pred, range(1, 7), config)
    assert result.counts == {"face": Counts(4, 1, 2), "mention": Counts(0, 0, 6)}


def test_defaults_come_from_the_json_file() -> None:
    text = (
        Path(__file__).parents[1] / "src/peoplegator_competition/evaluation_defaults.json"
    ).read_text()
    data = json.loads(text)
    assert DEFAULTS.iou_threshold.face == data["iou_threshold"]["face"]
    assert DEFAULTS.iou_threshold.mention == data["iou_threshold"]["mention"]
    assert IouThresholds() == IouThresholds(
        face=data["iou_threshold"]["face"], mention=data["iou_threshold"]["mention"]
    )
    assert EvaluationConfig().min_shared == data["min_shared_boxes"]


def test_ties_go_to_the_smaller_new_id_and_the_earlier_line(gt_dir: Path, tmp_path: Path) -> None:
    gt_rows = {(r["id"], r["type"]): r for r in GROUND_TRUTH}

    def box(person: int, label: str, new_id: int) -> dict[str, object]:
        return {k: v for k, v in gt_rows[person, label].items() if k != "type"} | {"id": new_id}

    # Havlíček (hidden 8) split: his face under 200, his name under 103, one box each, so both
    # mappings tie; the smaller new ID wins. The same box twice (ID 3, then ID 5): the earlier line
    # pairs.
    rows = [box(8, "face", 200), box(8, "mention", 103), box(3, "face", 3), box(3, "face", 5)]
    write_jsonl(tmp_path / "pred" / DOCUMENT / f"{PAGE}.jsonl", rows)
    result = evaluate(load_ground_truth(gt_dir), load_predictions(tmp_path / "pred"), range(1, 7))
    assert result.identity_map == {103: 8}
    assert result.counts["face"].correct == 1  # Jungmann's face, from the earlier line (ID 3)
    assert result.counts["mention"].correct == 1  # Havlíček's name, under 103


def test_decimal_coordinates_are_accepted(gt_dir: Path, tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for r in GROUND_TRUTH:
        if r["id"] in (1, 3):
            row = {k: v for k, v in r.items() if k != "type"}
            row["top"] = float(str(r["top"])) + 0.4
            row["left"] = float(str(r["left"])) + 0.4
            rows.append(row)
    write_jsonl(tmp_path / "pred" / DOCUMENT / f"{PAGE}.jsonl", rows)
    result = evaluate(load_ground_truth(gt_dir), load_predictions(tmp_path / "pred"), range(1, 7))
    assert result.counts["face"].correct == 2
    assert result.counts["mention"].correct == 2
