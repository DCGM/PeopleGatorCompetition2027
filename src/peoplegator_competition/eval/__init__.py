"""Evaluation of predictions against the ground truth, with per-page, traceable results."""

from peoplegator_competition.eval.defaults import DEFAULTS, EvaluationDefaults
from peoplegator_competition.eval.evaluate import (
    BoxPair,
    Decision,
    EvaluationConfig,
    EvaluationResult,
    IouThresholds,
    PageMatch,
    PageResult,
    Pooling,
    Status,
    evaluate,
    map_new_identities,
    match_page,
    score_page,
)
from peoplegator_competition.eval.report import (
    BoxReport,
    ConfigReport,
    CountsReport,
    DecisionReport,
    EvaluationReport,
    IdentitiesReport,
    IdentityMapping,
    InputsReport,
    PageReport,
)
from peoplegator_competition.eval.run import evaluate_folders

__all__ = [
    "DEFAULTS",
    "BoxPair",
    "BoxReport",
    "ConfigReport",
    "CountsReport",
    "Decision",
    "DecisionReport",
    "EvaluationConfig",
    "EvaluationDefaults",
    "EvaluationReport",
    "EvaluationResult",
    "IdentitiesReport",
    "IdentityMapping",
    "InputsReport",
    "IouThresholds",
    "PageMatch",
    "PageReport",
    "PageResult",
    "Pooling",
    "Status",
    "evaluate",
    "evaluate_folders",
    "map_new_identities",
    "match_page",
    "score_page",
]
