"""Evaluate a predictions folder against a ground-truth folder, end to end.

* ``ground_truth``: a directory or zip with ``metadata.jsonl`` listing **every** person
  (known and hidden) and one ``document_id/page_id.jsonl`` per page, boxes with ``type``.
* ``predictions``: a directory or zip with one ``document_id/page_id.jsonl`` per page.
* ``metadata``: the public ``metadata.jsonl`` given to participants with the test data;
  its IDs are the known ones. If left out, ``predictions/metadata.jsonl`` is used.
"""

from pathlib import Path

from peoplegator_competition.eval.evaluate import EvaluationConfig, evaluate
from peoplegator_competition.eval.report import EvaluationReport, InputsReport
from peoplegator_competition.io.dataset import (
    METADATA_FILE,
    MissingFileError,
    check_ground_truth_ids,
    load_ground_truth,
    load_identities,
    load_predictions,
    split_identities,
)


def evaluate_folders(
    ground_truth: Path,
    predictions: Path,
    metadata: Path | None = None,
    config: EvaluationConfig | None = None,
) -> EvaluationReport:
    """Load, validate and evaluate; return the serializable report."""
    config = config or EvaluationConfig()
    public = metadata if metadata is not None else predictions

    try:
        known = load_identities(public)
    except MissingFileError as error:
        if metadata is not None:
            raise
        problem = f"no known identities: pass the public {METADATA_FILE} or put it in this folder"
        raise MissingFileError(str(predictions), problem) from error

    identities = split_identities(load_identities(ground_truth), known)
    gt = load_ground_truth(ground_truth)
    check_ground_truth_ids(gt, identities)
    result = evaluate(gt, load_predictions(predictions), identities.known_ids, config)

    inputs = InputsReport(
        ground_truth=str(ground_truth),
        predictions=str(predictions),
        metadata=str(public if public.name == METADATA_FILE else public / METADATA_FILE),
    )
    return EvaluationReport.of(result, identities, inputs)
