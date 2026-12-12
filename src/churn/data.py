"""Chargement et préparation minimale des données.

Les CSV ne sont pas versionnés : voir data/README.md pour les télécharger.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
TRAIN_FILE = "churn-bigml-80.csv"
TEST_FILE = "churn-bigml-20.csv"

TARGET = "Churn"

# Les colonnes "charge" valent exactement minutes x tarif fixe (corrélation > 0,99999) :
# elles n'apportent aucune information et sont retirées.
REDUNDANT = [
    "Total day charge",
    "Total eve charge",
    "Total night charge",
    "Total intl charge",
]

CATEGORICAL = ["State", "Area code"]          # nominales : encodage one-hot
BINARY = ["International plan", "Voice mail plan"]  # Yes / No


def _read(name: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Téléchargez les données (voir data/README.md) "
            f"et placez {TRAIN_FILE} et {TEST_FILE} dans {data_dir}."
        )
    return pd.read_csv(path)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare X / y. Aucune statistique n'est apprise ici : tout est appris dans le pipeline, pli par pli."""
    df = df.drop(columns=REDUNDANT).copy()
    df["Area code"] = df["Area code"].astype(str)
    y = df.pop(TARGET).astype(int)
    return df, y


def load(data_dir: Path = DATA_DIR):
    """Renvoie X_train, y_train, X_test, y_test (fichiers 80 % / 20 % fournis)."""
    X_train, y_train = prepare(_read(TRAIN_FILE, data_dir))
    X_test, y_test = prepare(_read(TEST_FILE, data_dir))
    return X_train, y_train, X_test, y_test


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in CATEGORICAL + BINARY]
