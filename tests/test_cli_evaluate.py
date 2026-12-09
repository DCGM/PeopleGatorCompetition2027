import json
from pathlib import Path

import pytest

from demo import DOCUMENT, PAGE, write_jsonl
from peoplegator_competition.cli.evaluate import EXIT_DATA_ERROR, EXIT_OUTPUT_ERROR, main
from peoplegator_competition.eval import EvaluationReport, Status, evaluate_folders
from peoplegator_competition.io import DataFormatError, MissingFileError


def test_evaluate_folders_with_public_metadata(
    gt_dir: Path, pred_dir: Path, public_metadata: Path
) -> None:
    report = evaluate_folders(gt_dir, pred_dir, public_metadata)
    assert report.f1 == pytest.approx(0.78, abs=0.005)
    assert report.identities.known == [1, 2, 3, 4, 5, 6]
    assert report.identities.hidden == [7, 8]
    assert [(m.new_id, m.hidden_id) for m in report.identities.mapping] == [(101, 7), (102, 8)]
    assert report.ignored == 1

    (page,) = report.pages
    wrong = [d for d in page.decisions if d.status is Status.WRONG_ID]
    assert [
        (d.prediction.line, d.ground_truth.line) for d in wrong if d.prediction and d.ground_truth
    ] == [
        (3, 3),
        (12, 12),
    ]


def test_report_round_trips_through_json(
    gt_dir: Path, pred_dir: Path, public_metadata: Path
) -> None:
    report = evaluate_folders(gt_dir, pred_dir, public_metadata)
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report


def test_public_metadata_can_sit_in_the_predictions_folder(
    gt_dir: Path, pred_dir: Path, public_metadata: Path
) -> None:
    _ = (pred_dir / "metadata.jsonl").write_text(public_metadata.read_text())
    assert (
        evaluate_folders(gt_dir, pred_dir).f1
        == evaluate_folders(gt_dir, pred_dir, public_metadata).f1
    )


def test_missing_public_metadata_is_an_error(gt_dir: Path, pred_dir: Path) -> None:
    with pytest.raises(MissingFileError, match="no known identities"):
        _ = evaluate_folders(gt_dir, pred_dir)


def test_ground_truth_ids_must_be_in_its_metadata(
    gt_dir: Path, pred_dir: Path, public_metadata: Path
) -> None:
    write_jsonl(
        gt_dir / DOCUMENT / f"{PAGE}.jsonl",
        [{"id": 99, "top": 0, "left": 0, "height": 1, "width": 1, "type": "face"}],
    )
    with pytest.raises(DataFormatError, match="id 99 is not in the ground-truth metadata"):
        _ = evaluate_folders(gt_dir, pred_dir, public_metadata)


def test_cli_prints_summary_and_writes_report(
    gt_dir: Path,
    pred_dir: Path,
    public_metadata: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out" / "report.json"
    argv = [str(gt_dir), str(pred_dir), "-m", str(public_metadata), "-o", str(out)]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    assert "F1 = 0.7803" in printed
    assert "new ids matched to hidden people: 101->7, 102->8" in printed
    saved = json.loads(out.read_text())
    assert saved["counts"]["face"] == {"correct": 4, "wrong": 1, "missed": 2, "f1": 8 / 11}


def test_cli_options_reach_the_config(
    gt_dir: Path, pred_dir: Path, public_metadata: Path, tmp_path: Path
) -> None:
    out = tmp_path / "report.json"
    argv = [str(gt_dir), str(pred_dir), "-m", str(public_metadata), "-o", str(out)]
    assert (
        main(
            [
                *argv,
                "--label-averaging",
                "micro",
                "--pooling",
                "page",
                "--iou-face",
                "0.9",
                "--iou-mention",
                "0.3",
            ]
        )
        == 0
    )
    report = EvaluationReport.model_validate_json(out.read_text())
    assert report.config.label_averaging == "micro"
    assert report.config.pooling == "page"
    assert report.config.iou_thresholds == {"face": 0.9, "mention": 0.3}


def test_cli_reports_data_errors(
    gt_dir: Path, pred_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(gt_dir), str(pred_dir)]) == EXIT_DATA_ERROR
    assert "no known identities" in capsys.readouterr().err


def test_cli_reports_an_unwritable_output(
    gt_dir: Path,
    pred_dir: Path,
    public_metadata: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    blocker = tmp_path / "not-a-folder"
    _ = blocker.write_text("")
    argv = [str(gt_dir), str(pred_dir), "-m", str(public_metadata), "-o", str(blocker / "r.json")]
    assert main(argv) == EXIT_OUTPUT_ERROR
    assert "cannot write the report" in capsys.readouterr().err
