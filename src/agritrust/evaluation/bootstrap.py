"""
Statistical bootstrapping and paired hypothesis testing for domain shift benchmarks.
Respects parent-image cluster structure and computes paired differences and confidence intervals.
"""

from typing import Dict, Any, List, Tuple, Callable
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from scipy import stats
from agritrust.evaluation.metrics import evaluate_predictions, compute_ece, compute_aurc


def cluster_bootstrap_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    cluster_ids: List[Any],
    num_classes: int = 12,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Computes cluster-level bootstrap confidence intervals for target evaluations.
    Samples unique clusters (parent photographs) with replacement to prevent leakage.
    """
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)
    
    # Pre-index clusters to sample rows
    cluster_to_indices = {cid: np.where(np.array(cluster_ids) == cid)[0] for cid in unique_clusters}
    
    boot_macro_f1 = []
    boot_top1_acc = []
    boot_ece = []
    boot_aurc = []
    all_classes = np.arange(num_classes)
    
    for _ in range(n_bootstraps):
        sampled_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        sampled_indices = np.concatenate([cluster_to_indices[cid] for cid in sampled_clusters])
        
        y_samp = targets[sampled_indices]
        p_samp = probs[sampled_indices]
        preds_samp = np.argmax(p_samp, axis=1)
        
        mf1 = f1_score(y_samp, preds_samp, labels=all_classes, average="macro", zero_division=0)
        top1 = accuracy_score(y_samp, preds_samp)
        ece = compute_ece(p_samp, y_samp, n_bins=10)
        aurc = compute_aurc(p_samp, y_samp)
        
        boot_macro_f1.append(mf1)
        boot_top1_acc.append(top1)
        boot_ece.append(ece)
        boot_aurc.append(aurc)
        
    alpha = 1.0 - confidence_level
    lower_pct = 100 * (alpha / 2.0)
    upper_pct = 100 * (1.0 - alpha / 2.0)
    
    results = {}
    for name, arr in [
        ("macro_f1", boot_macro_f1),
        ("top1_accuracy", boot_top1_acc),
        ("expected_calibration_error", boot_ece),
        ("aurc", boot_aurc)
    ]:
        mean_val = float(np.mean(arr))
        ci_lower = float(np.percentile(arr, lower_pct))
        ci_upper = float(np.percentile(arr, upper_pct))
        results[name] = {
            "mean": mean_val,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "std": float(np.std(arr))
        }
        
    return results


def paired_cluster_bootstrap_test(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    targets: np.ndarray,
    cluster_ids: List[Any],
    num_classes: int = 12,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Computes paired cluster bootstrap difference: Delta = Metric(A) - Metric(B).
    Provides exact two-tailed empirical p-value and confidence interval of the difference.
    """
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)
    cluster_to_indices = {cid: np.where(np.array(cluster_ids) == cid)[0] for cid in unique_clusters}
    all_classes = np.arange(num_classes)
    
    diff_macro_f1 = []
    diff_top1_acc = []
    diff_ece = []
    
    for _ in range(n_bootstraps):
        sampled_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        sampled_indices = np.concatenate([cluster_to_indices[cid] for cid in sampled_clusters])
        
        y_samp = targets[sampled_indices]
        p_a = probs_a[sampled_indices]
        p_b = probs_b[sampled_indices]
        
        pred_a = np.argmax(p_a, axis=1)
        pred_b = np.argmax(p_b, axis=1)
        
        f1_a = f1_score(y_samp, pred_a, labels=all_classes, average="macro", zero_division=0)
        f1_b = f1_score(y_samp, pred_b, labels=all_classes, average="macro", zero_division=0)
        diff_macro_f1.append(f1_a - f1_b)
        
        acc_a = accuracy_score(y_samp, pred_a)
        acc_b = accuracy_score(y_samp, pred_b)
        diff_top1_acc.append(acc_a - acc_b)
        
        ece_a = compute_ece(p_a, y_samp, n_bins=10)
        ece_b = compute_ece(p_b, y_samp, n_bins=10)
        diff_ece.append(ece_a - ece_b)
        
    diff_f1_arr = np.array(diff_macro_f1)
    diff_acc_arr = np.array(diff_top1_acc)
    
    alpha = 1.0 - confidence_level
    lower_pct = 100 * (alpha / 2.0)
    upper_pct = 100 * (1.0 - alpha / 2.0)
    
    # Two-sided empirical p-value for H0: Delta = 0
    p_val_f1 = float(2 * min(np.mean(diff_f1_arr <= 0), np.mean(diff_f1_arr >= 0)))
    p_val_acc = float(2 * min(np.mean(diff_acc_arr <= 0), np.mean(diff_acc_arr >= 0)))
    
    return {
        "delta_macro_f1": {
            "mean": float(np.mean(diff_f1_arr)),
            "ci_lower": float(np.percentile(diff_f1_arr, lower_pct)),
            "ci_upper": float(np.percentile(diff_f1_arr, upper_pct)),
            "p_value": p_val_f1
        },
        "delta_top1_accuracy": {
            "mean": float(np.mean(diff_acc_arr)),
            "ci_lower": float(np.percentile(diff_acc_arr, lower_pct)),
            "ci_upper": float(np.percentile(diff_acc_arr, upper_pct)),
            "p_value": p_val_acc
        }
    }
