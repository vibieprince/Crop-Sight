"""
Evaluation package initialization.
"""

from agritrust.evaluation.metrics import (
    evaluate_predictions,
    compute_ece,
    compute_nll,
    compute_brier_score,
    compute_aurc
)
from agritrust.evaluation.bootstrap import (
    cluster_bootstrap_metrics,
    paired_cluster_bootstrap_test
)

__all__ = [
    "evaluate_predictions",
    "compute_ece",
    "compute_nll",
    "compute_brier_score",
    "compute_aurc",
    "cluster_bootstrap_metrics",
    "paired_cluster_bootstrap_test"
]
