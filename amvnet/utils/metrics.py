from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    include_kappa: bool = False,
) -> Dict:
    """
    Unified multi-class classification evaluation suite:
      ACC, BA (Macro-Recall), Macro-F1, Macro-Pre, Macro-Rec, MCC, mAUC,
      optional Cohen's Kappa & Quadratic Weighted Kappa (for GAMMA),
      per-class P/R/F1, and confusion matrix.
    """
    y_pred = np.argmax(y_prob, axis=1)
    num_classes = len(class_names)

    acc = float(accuracy_score(y_true, y_pred))
    ba = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_pre = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    try:
        mauc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        mauc = float("nan")

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    per_class = {}
    for i, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": float(per_p[i]),
            "recall": float(per_r[i]),
            "f1": float(per_f1[i]),
            "support": int(per_sup[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist()

    result = {
        "ACC": acc,
        "BA": ba,
        "Macro_F1": macro_f1,
        "Macro_Pre": macro_pre,
        "Macro_Rec": macro_rec,
        "MCC": mcc,
        "mAUC": mauc,
        "per_class": per_class,
        "confusion_matrix": cm,
    }
    if include_kappa:
        result["Kappa"] = float(cohen_kappa_score(y_true, y_pred))
        result["QWK"] = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    return result
