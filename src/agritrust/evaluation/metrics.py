"""
Comprehensive scientific evaluation metrics for classification and reliability under domain shift.
Computes Macro-F1, Balanced Accuracy, ECE, Brier score, NLL, and AURC.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) across equal-width probability bins.
    probs: (N, C) softmax probabilities
    targets: (N,) ground-truth class indices
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_samples = len(targets)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        # Include lower bound, and upper bound on last bin
        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)
            
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_size / n_samples) * np.abs(bin_acc - bin_conf)

    return float(ece)


def compute_nll(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-12) -> float:
    """Computes Negative Log-Likelihood (cross-entropy)."""
    probs_clipped = np.clip(probs, eps, 1.0)
    n_samples = len(targets)
    correct_probs = probs_clipped[np.arange(n_samples), targets]
    return float(-np.mean(np.log(correct_probs)))


def compute_brier_score(probs: np.ndarray, targets: np.ndarray, num_classes: int = 12) -> float:
    """Computes multi-class Brier score."""
    n_samples = len(targets)
    one_hot = np.zeros((n_samples, num_classes))
    one_hot[np.arange(n_samples), targets] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_aurc(probs: np.ndarray, targets: np.ndarray) -> float:
    """
    Computes Area Under the Risk-Coverage Curve (AURC) for selective classification.
    Sorts predictions by descending maximum confidence.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == targets).astype(float)
    
    # Sort descending by confidence
    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    
    n = len(targets)
    coverages = np.arange(1, n + 1) / n
    cumulative_correct = np.cumsum(sorted_correct)
    risks = 1.0 - (cumulative_correct / np.arange(1, n + 1))
    
    # Trapezoidal integration of risk over coverage
    aurc = float(np.trapz(risks, coverages))
    return aurc


def evaluate_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 12,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes full scientific metric suite for multi-class classification and reliability.
    probs: (N, C) softmax probabilities
    targets: (N,) ground-truth class labels
    """
    preds = np.argmax(probs, axis=1)
    
    all_classes = np.arange(num_classes)
    macro_f1 = f1_score(targets, preds, labels=all_classes, average="macro", zero_division=0)
    balanced_acc = balanced_accuracy_score(targets, preds)
    top1_acc = accuracy_score(targets, preds)
    
    per_class_p = precision_score(targets, preds, labels=all_classes, average=None, zero_division=0)
    per_class_r = recall_score(targets, preds, labels=all_classes, average=None, zero_division=0)
    per_class_f = f1_score(targets, preds, labels=all_classes, average=None, zero_division=0)
    cm = confusion_matrix(targets, preds, labels=all_classes)
    
    ece = compute_ece(probs, targets, n_bins=10)
    nll = compute_nll(probs, targets)
    brier = compute_brier_score(probs, targets, num_classes=num_classes)
    aurc = compute_aurc(probs, targets)
    
    counts = np.bincount(targets, minlength=num_classes)
    
    per_class_dict = {}
    for c in range(num_classes):
        cname = class_names[c] if class_names and c < len(class_names) else f"class_{c}"
        per_class_dict[cname] = {
            "class_id": c,
            "precision": float(per_class_p[c]),
            "recall": float(per_class_r[c]),
            "f1": float(per_class_f[c]),
            "support": int(counts[c])
        }
        
    return {
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_acc),
        "top1_accuracy": float(top1_acc),
        "expected_calibration_error": float(ece),
        "negative_log_likelihood": float(nll),
        "brier_score": float(brier),
        "aurc": float(aurc),
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "total_samples": int(len(targets))
    }
