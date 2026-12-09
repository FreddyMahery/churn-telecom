"""Métriques, choix du seuil de décision et intervalles bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics_at(y, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "seuil": threshold,
        "précision": precision_score(y, pred, zero_division=0),
        "rappel": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "clients ciblés": int(tp + fp),
        "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn),
    }


def threshold_curve(y, proba, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    return pd.DataFrame([metrics_at(y, proba, t) for t in grid])


def choose_thresholds(y_oof, p_oof, cost_ratios=(1, 2, 5, 10), min_recall=0.80) -> pd.DataFrame:
    """Seuils candidats, choisis UNIQUEMENT sur les prédictions hors-pli de l'apprentissage.

    ``cost_ratios`` = coût d'un client perdu non détecté (FN) / coût d'une action de
    rétention inutile (FP). Les vrais montants (en ariary) restent à fixer par le métier.
    """
    curve = threshold_curve(y_oof, p_oof)
    rows = [("Par défaut (0,50)", 0.50)]
    rows.append(("F1 maximal", float(curve.loc[curve["F1"].idxmax(), "seuil"])))
    ok = curve[curve["rappel"] >= min_recall]
    if len(ok):
        rows.append((f"Rappel ≥ {min_recall:.0%}, précision max",
                     float(ok.loc[ok["précision"].idxmax(), "seuil"])))
    for r in cost_ratios:
        cost = curve["FP"] + r * curve["FN"]
        rows.append((f"Coût min. (FN = {r} × FP)", float(curve.loc[cost.idxmin(), "seuil"])))
    return pd.DataFrame(rows, columns=["règle", "seuil"])


def bootstrap_ci(y, proba, metric, n=2000, seed=0, alpha=0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y, proba = np.asarray(y), np.asarray(proba)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        stats.append(metric(y[idx], proba[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, proba)), float(lo), float(hi)


def ranking_scores(y, proba) -> dict:
    auc = bootstrap_ci(y, proba, roc_auc_score)
    ap = bootstrap_ci(y, proba, average_precision_score)
    return {
        "ROC AUC": auc[0], "ROC AUC IC95 bas": auc[1], "ROC AUC IC95 haut": auc[2],
        "PR AUC (AP)": ap[0], "AP IC95 bas": ap[1], "AP IC95 haut": ap[2],
        "taux de churn (AP du hasard)": float(np.mean(y)),
    }
