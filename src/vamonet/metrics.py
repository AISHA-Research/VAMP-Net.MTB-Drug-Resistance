import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    matthews_corrcoef,
    cohen_kappa_score,
    classification_report,
    brier_score_loss,
)


def safe_div(a, b):
    return a / b if b != 0 else 0.0


def compute_binary_metrics(y_true, y_pred, y_proba):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0

    specificity = safe_div(tn, tn + fp)
    npv = safe_div(tn, tn + fn)
    tpr = safe_div(tp, tp + fn)
    tnr = specificity
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    fdr = safe_div(fp, fp + tp)
    forate = safe_div(fn, fn + tn)
    plr = safe_div(tpr, fpr) if fpr != 0 else np.inf
    nlr = safe_div(fnr, tnr) if tnr != 0 else np.inf
    informedness = tpr + tnr - 1
    markedness = precision + npv - 1
    prevalence = safe_div(np.sum(y_true == 1), len(y_true))
    brier = brier_score_loss(y_true, y_proba) if len(np.unique(y_true)) > 1 else np.nan

    try:
        roc_auc = roc_auc_score(y_true, y_proba)
    except Exception:
        roc_auc = np.nan

    try:
        ap = average_precision_score(y_true, y_proba)
    except Exception:
        ap = np.nan

    try:
        pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(pr_recall, pr_precision)
    except Exception:
        pr_auc = np.nan

    report = classification_report(
        y_true, y_pred,
        target_names=["Susceptible", "Resistant"],
        zero_division=0,
        output_dict=False
    ) if len(np.unique(y_true)) > 0 else "N/A"

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "npv": npv,
        "tpr": tpr,
        "tnr": tnr,
        "fpr": fpr,
        "fnr": fnr,
        "fdr": fdr,
        "for": forate,
        "plr": plr,
        "nlr": nlr,
        "mcc": mcc,
        "kappa": kappa,
        "roc_auc": roc_auc,
        "auprc": ap,
        "pr_auc": pr_auc,
        "brier": brier,
        "prevalence": prevalence,
        "confusion_matrix": cm,
        "classification_report": report,
    }
