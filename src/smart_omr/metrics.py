"""Quantitative evaluation metrics for SmartOMR ablation & risk-coverage studies."""

from typing import Dict, List, Sequence

import numpy as np

from .layout import (
    BUBBLE_CLASSES,
    CLASS_BLANK,
    CLASS_CROSSED,
    CLASS_ERASED,
    CLASS_FILLED,
)


def compute_bubble_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_four_class: bool = True,
) -> Dict[str, object]:
    """Compute comprehensive bubble-level classification & OMR-safety metrics.

    Note: Traditional threshold baselines output only {0: Blank, 1: Filled}.
    To compare all 4 methods apples-to-apples, we ALWAYS compute:
      - Effective-Fill Precision / Recall / F1 (Filled vs Non-Filled = Blank|Erased|Crossed)
      - Erased-Smudge False Positive Rate (fraction of Erased bubbles wrongly judged Filled)
      - Crossed-Out False Positive Rate (fraction of Crossed bubbles wrongly judged Filled)
      - Plus 4-class Accuracy & Macro-F1 for 4-class deep learning models.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    # Effective-Fill binary evaluation (critical for exam grading accuracy!)
    t_fill = yt == CLASS_FILLED
    p_fill = yp == CLASS_FILLED
    tp = int(np.logical_and(t_fill, p_fill).sum())
    fp = int(np.logical_and(~t_fill, p_fill).sum())
    fn = int(np.logical_and(t_fill, ~p_fill).sum())
    tn = int(np.logical_and(~t_fill, ~p_fill).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    bin_acc = (tp + tn) / max(len(yt), 1)

    # Specific industrial failure modes
    erased_mask = yt == CLASS_ERASED
    crossed_mask = yt == CLASS_CROSSED
    erased_fpr = float(p_fill[erased_mask].mean()) if erased_mask.any() else 0.0
    crossed_fpr = float(p_fill[crossed_mask].mean()) if crossed_mask.any() else 0.0

    out: Dict[str, object] = {
        "effective_fill_acc": float(bin_acc),
        "effective_fill_precision": float(prec),
        "effective_fill_recall": float(rec),
        "effective_fill_f1": float(f1),
        "erased_fpr": erased_fpr,
        "crossed_fpr": crossed_fpr,
        "total_bubbles": int(len(yt)),
    }

    if is_four_class:
        cm = np.zeros((4, 4), dtype=np.int64)
        for t, p in zip(yt, yp):
            if 0 <= t < 4 and 0 <= p < 4:
                cm[t, p] += 1
        per_class_f1 = []
        for c in range(4):
            c_tp = cm[c, c]
            c_fp = cm[:, c].sum() - c_tp
            c_fn = cm[c, :].sum() - c_tp
            c_p = c_tp / max(c_tp + c_fp, 1)
            c_r = c_tp / max(c_tp + c_fn, 1)
            per_class_f1.append(float(2 * c_p * c_r / max(c_p + c_r, 1e-12)))
        out["four_class_acc"] = float((yt == yp).mean())
        out["macro_f1"] = float(np.mean(per_class_f1))
        out["per_class_f1"] = {BUBBLE_CLASSES[c]: per_class_f1[c] for c in range(4)}
        out["confusion_matrix"] = cm.tolist()

    return out


def compute_risk_coverage(
    item_correct: Sequence[bool],
    item_confidence: Sequence[float],
    thresholds: Sequence[float] = (0.0, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99),
) -> List[Dict[str, float]]:
    """Evaluate selective grading accuracy vs automation coverage across confidence thresholds."""
    corr = np.asarray(item_correct, dtype=np.bool_)
    conf = np.asarray(item_confidence, dtype=np.float64)
    n = len(corr)
    rows: List[Dict[str, float]] = []
    for tau in thresholds:
        accepted = conf >= tau
        cov = float(accepted.mean()) if n > 0 else 0.0
        review_rate = 1.0 - cov
        auto_acc = float(corr[accepted].mean()) if accepted.any() else 1.0
        auto_err = 1.0 - auto_acc
        rows.append(
            {
                "threshold": float(tau),
                "coverage": cov,
                "review_rate": review_rate,
                "auto_accuracy": auto_acc,
                "auto_error_rate": auto_err,
            }
        )
    return rows
