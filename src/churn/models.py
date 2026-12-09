"""Construction des pipelines.

Point clé : le prétraitement (one-hot, standardisation) et SMOTE sont des étapes
d'un ``imblearn.pipeline.Pipeline``. Ils sont donc réappris dans chaque pli de
validation croisée, uniquement sur la partie apprentissage du pli. SMOTE n'est
appliqué qu'à ``fit`` : les plis de validation et le test restent des données réelles.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import BINARY, CATEGORICAL

SEED = 42


def preprocessor(numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("bin", OneHotEncoder(drop="if_binary", sparse_output=False), BINARY),
            ("num", StandardScaler(), numeric),
        ]
    )


def make_pipeline(estimator, numeric: list[str], smote: bool) -> Pipeline:
    steps = [("prep", preprocessor(numeric))]
    steps.append(("smote", SMOTE(random_state=SEED) if smote else "passthrough"))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def xgb(**kw) -> XGBClassifier:
    params = dict(eval_metric="logloss", random_state=SEED, n_jobs=1, tree_method="hist")
    params.update(kw)
    return XGBClassifier(**params)


def candidates(numeric: list[str]) -> dict[str, Pipeline]:
    """Baselines + modèles du projet initial, avec et sans SMOTE."""
    return {
        "Baseline : classe majoritaire": make_pipeline(
            DummyClassifier(strategy="prior"), numeric, smote=False),
        "Régression logistique (poids de classe)": make_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), numeric, smote=False),
        "Régression logistique + SMOTE": make_pipeline(
            LogisticRegression(max_iter=2000), numeric, smote=True),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), numeric, smote=False),
        "Random Forest (poids de classe)": make_pipeline(
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1),
            numeric, smote=False),
        "Random Forest + SMOTE": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), numeric, smote=True),
        "HistGradientBoosting": make_pipeline(
            HistGradientBoostingClassifier(random_state=SEED), numeric, smote=False),
        "XGBoost": make_pipeline(xgb(), numeric, smote=False),
        "XGBoost + SMOTE": make_pipeline(xgb(), numeric, smote=True),
    }


XGB_SEARCH_SPACE = {
    "smote": ["passthrough", SMOTE(random_state=SEED)],
    "clf__n_estimators": [100, 200, 300, 500],
    "clf__max_depth": [3, 4, 5, 6, 8],
    "clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
    "clf__subsample": [0.7, 0.85, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
}
