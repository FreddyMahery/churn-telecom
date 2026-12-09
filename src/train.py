"""Pipeline complet : python src/train.py

1. Montre l'écart entre le protocole initial (SMOTE + scaler avant la CV) et une CV propre.
2. Compare baselines et modèles en validation croisée stratifiée (apprentissage 80 % seul).
3. Règle XGBoost (SMOTE oui/non inclus dans la recherche).
4. Choisit les seuils de décision sur les prédictions hors-pli (jamais sur le test).
5. Évalue UNE fois sur le fichier test 20 %, avec intervalles bootstrap.
Sorties : reports/results/*.csv|json et reports/figures/*.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, f1_score, make_scorer,
                             precision_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score, cross_validate)
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from churn import data as D  # noqa: E402
from churn import evaluation as E  # noqa: E402
from churn import models as M  # noqa: E402

OUT = D.ROOT / "reports"
RES, FIG = OUT / "results", OUT / "figures"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=M.SEED)
SCORING = {"roc_auc": "roc_auc", "ap": "average_precision",
           "f1": make_scorer(f1_score, zero_division=0), "recall": "recall",
           "precision": make_scorer(precision_score, zero_division=0)}


def original_protocol_gap(X, y) -> pd.DataFrame:
    """Reproduit la CV du notebook initial et la compare à une CV propre, à hyperparamètres égaux."""
    Xo = X.drop(columns=["Area code"]).copy()
    Xo["State"] = Xo["State"].astype("category").cat.codes
    for c in D.BINARY:
        Xo[c] = Xo[c].map({"No": 0, "Yes": 1})
    params = dict(n_estimators=100, max_depth=10, learning_rate=0.3)

    # Protocole initial : SMOTE puis MinMaxScaler sur tout l'apprentissage, PUIS validation croisée
    X_res, y_res = SMOTE(random_state=M.SEED).fit_resample(Xo, y)
    X_res = MinMaxScaler().fit_transform(X_res)
    leaky = cross_val_score(M.xgb(**params), X_res, y_res, cv=CV, scoring="roc_auc")

    # Protocole corrigé : mêmes paramètres, SMOTE + prétraitement dans chaque pli
    pipe = M.make_pipeline(M.xgb(**params), D.numeric_columns(X), smote=True)
    clean = cross_val_score(pipe, X, y, cv=CV, scoring="roc_auc")
    return pd.DataFrame({
        "protocole": ["Initial : SMOTE + scaler avant la CV", "Corrigé : SMOTE + scaler dans chaque pli"],
        "ROC AUC CV moyenne": [leaky.mean(), clean.mean()],
        "écart-type": [leaky.std(), clean.std()],
    })


def compare_models(X, y) -> pd.DataFrame:
    rows = []
    for name, pipe in M.candidates(D.numeric_columns(X)).items():
        cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
        row = {"modèle": name}
        for k in SCORING:
            row[f"{k} moy."] = cv[f"test_{k}"].mean()
            row[f"{k} é.-t."] = cv[f"test_{k}"].std()
        rows.append(row)
        print(f"  {name:45s} AUC={row['roc_auc moy.']:.3f}  AP={row['ap moy.']:.3f}  F1={row['f1 moy.']:.3f}")
    return pd.DataFrame(rows)


def tune_xgb(X, y) -> RandomizedSearchCV:
    pipe = M.make_pipeline(M.xgb(), D.numeric_columns(X), smote=False)
    search = RandomizedSearchCV(pipe, M.XGB_SEARCH_SPACE, n_iter=40, cv=CV,
                                scoring="average_precision", n_jobs=-1,
                                random_state=M.SEED, refit=True)
    search.fit(X, y)
    return search


def plot_threshold_curve(curve: pd.DataFrame, chosen: float, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for col in ["précision", "rappel", "F1"]:
        ax.plot(curve["seuil"], curve[col], label=col, lw=2)
    ax.axvline(chosen, color="grey", ls="--", lw=1, label=f"seuil retenu = {chosen:.2f}")
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="seuil 0,50")
    ax.set_xlabel("Seuil de probabilité")
    ax.set_ylabel("Score (prédictions hors-pli, apprentissage)")
    ax.set_title("Arbitrage précision / rappel selon le seuil")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cost_curve(curve: pd.DataFrame, ratios, path: Path):
    """Coût total relatif (en unités « coût d'un FP ») selon le seuil, pour plusieurs ratios FN/FP."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in ratios:
        cost = curve["FP"] + r * curve["FN"]
        rel = cost / (r * (curve["VP"] + curve["FN"]))  # 1 = coût si l'on ne fait rien
        ax.plot(curve["seuil"], rel, lw=2, label=f"FN = {r} × FP (min. à {curve['seuil'][cost.idxmin()]:.2f})")
    ax.axhline(1, color="grey", ls=":", lw=1, label="aucune action de rétention")
    ax.set_xlabel("Seuil de probabilité")
    ax.set_ylabel("Coût relatif (1 = ne rien faire)")
    ax.set_title("Coût des erreurs selon le seuil (hors-pli, apprentissage)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(y, proba, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y, proba, ax=axes[0], name="XGBoost réglé")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="hasard")
    axes[0].set_title("Courbe ROC (test 20 %)")
    axes[0].legend(loc="lower right", frameon=False)
    PrecisionRecallDisplay.from_predictions(y, proba, ax=axes[1], name="XGBoost réglé")
    axes[1].axhline(np.mean(y), color="k", ls="--", lw=1, label=f"hasard (taux de churn {np.mean(y):.1%})")
    axes[1].set_title("Courbe précision-rappel (test 20 %)")
    axes[1].legend(loc="lower left", frameon=False)
    axes[0].set_xlabel("Taux de faux positifs")
    axes[0].set_ylabel("Taux de vrais positifs (rappel)")
    axes[1].set_xlabel("Rappel")
    axes[1].set_ylabel("Précision")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y, proba, threshold: float, path: Path):
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, t in zip(axes, [0.5, threshold]):
        ConfusionMatrixDisplay.from_predictions(
            y, (proba >= t).astype(int), display_labels=["Reste", "Part"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"Seuil {t:.2f}".replace(".", ","))
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.grid(False)
    fig.suptitle("Matrices de confusion sur le test (667 clients, 95 départs)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, path: Path):
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["variable"], top["baisse AP moy."], xerr=top["baisse AP é.-t."], color="#4C72B0")
    ax.set_xlabel("Baisse de l'AP quand la variable est permutée (test)")
    ax.set_title("Importance par permutation : association, pas causalité")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test = D.load()
    print(f"Apprentissage : {X_train.shape}, churn = {y_train.mean():.1%} | "
          f"Test : {X_test.shape}, churn = {y_test.mean():.1%}")

    print("\n[1] Protocole initial vs corrigé")
    gap = original_protocol_gap(X_train, y_train)
    print(gap.to_string(index=False))
    gap.to_csv(RES / "01_ecart_protocole.csv", index=False)

    print("\n[2] Comparaison des modèles (CV stratifiée 5 plis, apprentissage seul)")
    comp = compare_models(X_train, y_train)
    comp.to_csv(RES / "02_comparaison_modeles_cv.csv", index=False)

    print("\n[3] Réglage XGBoost (critère : précision moyenne / PR AUC)")
    search = tune_xgb(X_train, y_train)
    best = {k: (type(v).__name__ if not isinstance(v, (int, float, str)) else v)
            for k, v in search.best_params_.items()}
    print("  meilleurs paramètres :", best, f"AP CV = {search.best_score_:.3f}")

    print("\n[4] Seuils choisis sur prédictions hors-pli")
    p_oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=CV,
                              method="predict_proba", n_jobs=-1)[:, 1]
    oof_scores = {"ROC AUC hors-pli": roc_auc_score(y_train, p_oof),
                  "AP hors-pli": average_precision_score(y_train, p_oof)}
    thresholds = E.choose_thresholds(y_train, p_oof)
    curve = E.threshold_curve(y_train, p_oof)
    curve.to_csv(RES / "03_courbe_seuils_hors_pli.csv", index=False)
    chosen = float(thresholds.loc[thresholds["règle"] == "F1 maximal", "seuil"].iloc[0])
    plot_threshold_curve(curve, chosen, FIG / "seuils_hors_pli.png")
    plot_cost_curve(curve, (1, 2, 5, 10), FIG / "cout_selon_seuil.png")

    print("\n[5] Évaluation unique sur le test 20 %")
    final = search.best_estimator_  # déjà réentraîné sur tout l'apprentissage (refit=True)
    p_test = final.predict_proba(X_test)[:, 1]
    ranking = E.ranking_scores(y_test, p_test)
    at_thr = pd.DataFrame([{"règle": r, **E.metrics_at(y_test, p_test, s)}
                           for r, s in thresholds.itertuples(index=False)])
    at_thr.to_csv(RES / "04_test_par_seuil.csv", index=False)
    print(f"  ROC AUC = {ranking['ROC AUC']:.3f} [{ranking['ROC AUC IC95 bas']:.3f}; {ranking['ROC AUC IC95 haut']:.3f}]"
          f"  AP = {ranking['PR AUC (AP)']:.3f} [{ranking['AP IC95 bas']:.3f}; {ranking['AP IC95 haut']:.3f}]")
    print(at_thr[["règle", "seuil", "précision", "rappel", "F1", "VP", "FP", "FN"]].round(3).to_string(index=False))
    plot_curves(y_test, p_test, FIG / "roc_pr_test.png")
    plot_confusion(y_test, p_test, chosen, FIG / "confusion_test.png")

    print("\n[6] Importance par permutation (test)")
    pi = permutation_importance(final, X_test, y_test, scoring="average_precision",
                                n_repeats=20, random_state=M.SEED, n_jobs=-1)
    imp = (pd.DataFrame({"variable": X_test.columns, "baisse AP moy.": pi.importances_mean,
                         "baisse AP é.-t.": pi.importances_std})
           .sort_values("baisse AP moy.", ascending=False))
    imp.to_csv(RES / "05_importance_permutation.csv", index=False)
    plot_importance(imp, FIG / "importance_permutation.png")
    print(imp.head(6).round(3).to_string(index=False))

    summary = {
        "meilleurs_parametres_xgb": best,
        "AP_cv_recherche": search.best_score_,
        **oof_scores,
        "seuil_retenu_F1_hors_pli": chosen,
        "test": ranking,
        "test_au_seuil_retenu": E.metrics_at(y_test, p_test, chosen),
        "test_au_seuil_050": E.metrics_at(y_test, p_test, 0.5),
        "duree_s": round(time.time() - t0, 1),
    }
    (RES / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nTerminé en {summary['duree_s']} s. Résultats dans {RES.relative_to(D.ROOT)}")


if __name__ == "__main__":
    main()
