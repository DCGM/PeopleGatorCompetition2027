"""``peoplegator-evaluate``: evaluate a predictions folder against a ground-truth folder.

Also runnable as ``python -m peoplegator_competition.cli.evaluate``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from peoplegator_competition.core.metrics import Averaging
from peoplegator_competition.eval.defaults import DEFAULTS, DEFAULTS_FILE
from peoplegator_competition.eval.evaluate import EvaluationConfig, IouThresholds, Pooling
from peoplegator_competition.eval.report import EvaluationReport
from peoplegator_competition.eval.run import evaluate_folders
from peoplegator_competition.io.dataset import DataFormatError

EXIT_DATA_ERROR = 2
EXIT_OUTPUT_ERROR = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peoplegator-evaluate",
        description=(
            "Evaluate predictions against the ground truth of the ICDAR 2027 Competition on "
            "Person Identity Discovery in Historical Documents. Both inputs are directories "
            "or zips with one document_id/page_id.jsonl per page."
        ),
    )
    _ = parser.add_argument(
        "ground_truth",
        type=Path,
        help="ground truth: page files with 'type', and metadata.jsonl listing every person",
    )
    _ = parser.add_argument("predictions", type=Path, help="predictions: one file per page")
    _ = parser.add_argument(
        "-m",
        "--metadata",
        type=Path,
        help="public metadata.jsonl (known IDs); default: PREDICTIONS/metadata.jsonl",
    )
    _ = parser.add_argument(
        "-o", "--output", type=Path, help="write the full report as JSON to this file"
    )
    _ = parser.add_argument(
        "--iou-face",
        type=float,
        default=DEFAULTS.iou_threshold.face,
        help=f"minimum IoU to pair with a face box (default from {DEFAULTS_FILE}: %(default)s)",
    )
    _ = parser.add_argument(
        "--iou-mention",
        type=float,
        default=DEFAULTS.iou_threshold.mention,
        help=f"minimum IoU to pair with a mention box (default from {DEFAULTS_FILE}: %(default)s)",
    )
    _ = parser.add_argument(
        "--min-shared",
        type=float,
        default=DEFAULTS.min_shared_boxes,
        help="boxes a new ID must share with a hidden person to be mapped (default: %(default)s)",
    )
    _ = parser.add_argument(
        "--label-averaging",
        type=Averaging,
        choices=list(Averaging),
        default=Averaging.MACRO,
        help="how faces and mentions are combined (default: macro)",
    )
    _ = parser.add_argument(
        "--pooling",
        type=Pooling,
        choices=list(Pooling),
        default=Pooling.DATASET,
        help="units the F1 is computed over (default: dataset)",
    )
    return parser


def summary(report: EvaluationReport) -> str:
    """A short human-readable summary of the report."""
    config = report.config
    settings = (
        f"labels: {config.label_averaging}, pooling: {config.pooling}, "
        f"IoU >= {config.iou_thresholds['face']} face, {config.iou_thresholds['mention']} mention"
    )
    lines = [
        f"F1 = {report.f1:.4f}  ({settings})",
        "",
        f"{'label':<8} {'correct':>8} {'wrong':>8} {'missed':>8} {'F1':>8}",
    ]
    lines += [
        f"{label:<8} {c.correct:>8} {c.wrong:>8} {c.missed:>8} {c.f1:>8.4f}"
        for label, c in report.counts.items()
    ]
    mapping = ", ".join(f"{m.new_id}->{m.hidden_id}" for m in report.identities.mapping)
    lines += [
        "",
        f"pages: {len(report.pages)}, ignored predictions: {report.ignored}",
        f"known ids: {len(report.identities.known)}, hidden ids: {len(report.identities.hidden)}",
        f"new ids matched to hidden people: {mapping or 'none'}",
    ]
    if report.extra_pages:
        lines.append(f"predicted pages not in the ground truth: {len(report.extra_pages)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ground_truth: Path = args.ground_truth
    predictions: Path = args.predictions
    metadata: Path | None = args.metadata
    output: Path | None = args.output
    config = EvaluationConfig(
        iou_thresholds=IouThresholds(face=float(args.iou_face), mention=float(args.iou_mention)),
        min_shared=float(args.min_shared),
        label_averaging=Averaging(args.label_averaging),
        pooling=Pooling(args.pooling),
    )

    try:
        report = evaluate_folders(ground_truth, predictions, metadata, config)
    except DataFormatError as error:
        _ = sys.stderr.write(f"error: {error}\n")
        return EXIT_DATA_ERROR

    _ = sys.stdout.write(summary(report) + "\n")
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            _ = output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            _ = sys.stderr.write(f"error: cannot write the report to {output}: {error.strerror}\n")
            return EXIT_OUTPUT_ERROR
        _ = sys.stdout.write(f"report written to {output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
