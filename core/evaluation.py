import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)




def classification(actual, predicted, scores):
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision": float(precision_score(actual, predicted, zero_division=0)),
        "Recall": float(recall_score(actual, predicted, zero_division=0)),
        "F1-score": float(f1_score(actual, predicted, zero_division=0)),
        "False positives": fp, "False negatives": fn,
        "ROC-AUC": float(roc_auc_score(actual, scores)) if len(set(actual)) > 1 else None,
        "Confusion matrix": [[tn, fp], [fn, tp]],
    }


def regression(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    errors = actual - predicted
    total = np.abs(actual).sum()
    return {
        "MAE": float(np.abs(errors).mean()),
        "RMSE": float(np.sqrt(np.square(errors).mean())),
        "WAPE (%)": float(100 * np.abs(errors).sum() / total) if total else None,
    }


def comparison(result):
    rows = []
    for key, model in result["model_metrics"].items():
        if key == "Confusion matrix":
            continue
        baseline = result["baseline_metrics"].get(key)
        direction = ("Lower" if key in {"MAE", "RMSE", "WAPE (%)", "False positives", "False negatives"}
                     else "Context" if key.endswith("rows") else "Higher")
        difference = model - baseline if model is not None and baseline is not None else None
        rows.append(dict(UseCase=result["use_case"], Metric=key, Baseline=baseline, Difference=difference,
                         **{"ML Model": model, "Preferred Direction": direction}))
    return pd.DataFrame(rows, columns=["UseCase", "Metric", "Baseline", "ML Model", "Difference",
                                      "Preferred Direction"])


def improvement(baseline, model):
    return (baseline - model) / baseline * 100 if baseline else None
