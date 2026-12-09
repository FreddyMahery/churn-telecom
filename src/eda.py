"""Figures d'exploration : python src/eda.py

Toutes les figures sont calculées sur le fichier d'apprentissage (80 %), sauf la première
qui compare les deux fichiers. Sorties : reports/figures/eda_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from churn import data as D  # noqa: E402

FIG = D.ROOT / "reports" / "figures"
STAY, LEAVE = "#4C72B0", "#DD5555"
PALETTE = {"Reste": STAY, "Part": LEAVE}
sns.set_theme(style="whitegrid", font_scale=0.95)


def _label(y: pd.Series) -> pd.Series:
    return y.map({0: "Reste", 1: "Part", False: "Reste", True: "Part"})


def _rate_ci(k, n, z=1.96):
    """Taux et intervalle de Wilson à 95 %."""
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, c - h, c + h


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def fig_target(train, test):
    rows = []
    for name, df in [("Apprentissage (2 666)", train), ("Test (667)", test)]:
        rows.append({"jeu": name, "Part": df[D.TARGET].mean(), "Reste": 1 - df[D.TARGET].mean()})
    d = pd.DataFrame(rows).set_index("jeu")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    d[["Reste", "Part"]].plot.barh(stacked=True, color=[STAY, LEAVE], ax=ax, width=0.6)
    for i, v in enumerate(d["Part"]):
        ax.text(1 - v / 2, i, f"Part\n{v:.1%}", ha="center", va="center", color="white", fontweight="bold")
        ax.text((1 - v) / 2, i, f"Reste {1 - v:.1%}", ha="center", va="center", color="white", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Part des clients")
    ax.set_ylabel("")
    ax.set_title("Environ 1 client sur 7 résilie : classes déséquilibrées")
    ax.get_legend().remove()
    _save(fig, "eda_01_repartition_churn.png")


def fig_service_calls(df):
    g = df.groupby("Customer service calls")[D.TARGET].agg(["sum", "count"])
    g.index = [str(i) if i < 6 else "6+" for i in g.index]
    g = g.groupby(level=0, sort=False).sum()
    rates = [_rate_ci(k, n) for k, n in zip(g["sum"], g["count"])]
    p, lo, hi = map(np.array, zip(*rates))
    colors = [LEAVE if x >= 0.3 else STAY for x in p]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(g.index, p, color=colors, yerr=[p - lo, hi - p], capsize=3, ecolor="#555")
    for i, (r, n) in enumerate(zip(p, g["count"])):
        ax.text(i, hi[i] + 0.02, f"{r:.0%}\nn={n}", ha="center", fontsize=8)
    ax.axhline(df[D.TARGET].mean(), color="grey", ls="--", lw=1, label="taux moyen")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Nombre d'appels au service client")
    ax.set_ylabel("Taux de churn (IC 95 %)")
    ax.set_title("À partir de 4 appels au service client, le taux de churn bondit")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "eda_02_appels_service_client.png")


def fig_plans(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, col, title in zip(axes, D.BINARY, ["Forfait international", "Messagerie vocale"]):
        g = df.groupby(col)[D.TARGET].agg(["sum", "count"]).reindex(["No", "Yes"])
        p, lo, hi = map(np.array, zip(*[_rate_ci(k, n) for k, n in zip(g["sum"], g["count"])]))
        ax.bar(["Non", "Oui"], p, color=[STAY, LEAVE] if p[1] > p[0] else [LEAVE, STAY],
               yerr=[p - lo, hi - p], capsize=4, ecolor="#555", width=0.55)
        for i, (r, n) in enumerate(zip(p, g["count"])):
            ax.text(i, hi[i] + 0.02, f"{r:.0%}  (n={n})", ha="center", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("Taux de churn (IC 95 %)")
    fig.suptitle("Taux de churn selon les forfaits souscrits", y=1.0)
    _save(fig, "eda_03_forfaits.png")


def fig_distributions(df):
    cols = ["Total day minutes", "Total eve minutes", "Total intl minutes",
            "Total intl calls", "Account length", "Number vmail messages"]
    d = df.assign(Statut=_label(df[D.TARGET]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(d, x=col, hue="Statut", stat="density", common_norm=False, kde=True,
                     palette=PALETTE, alpha=0.35, ax=ax, bins=30, legend=(col == cols[0]))
        ax.set_ylabel("")
    fig.suptitle("Distributions selon le statut (densités normalisées par groupe)", y=1.0)
    _save(fig, "eda_04_distributions.png")


def fig_day_minutes_calls(df):
    """Interaction des deux variables les plus importantes pour le modèle."""
    bins = [0, 100, 150, 200, 250, 300, 400]
    labels = ["< 100", "100-150", "150-200", "200-250", "250-300", "> 300"]
    d = df.assign(tranche=pd.cut(df["Total day minutes"], bins=bins, labels=labels, include_lowest=True),
                  groupe=np.where(df["Customer service calls"] >= 4, "4 appels ou plus", "0 à 3 appels"))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for grp, color in [("0 à 3 appels", STAY), ("4 appels ou plus", LEAVE)]:
        g = d[d["groupe"] == grp].groupby("tranche", observed=False)[D.TARGET].agg(["sum", "count"])
        g = g[g["count"] >= 10]
        p, lo, hi = map(np.array, zip(*[_rate_ci(k, n) for k, n in zip(g["sum"], g["count"])]))
        x = [labels.index(t) for t in g.index]
        ax.plot(x, p, marker="o", lw=2, color=color, label=f"{grp} au service client (n={int(g['count'].sum())})")
        ax.fill_between(x, lo, hi, color=color, alpha=0.15)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Minutes d'appel en journée (tranches)")
    ax.set_ylabel("Taux de churn (IC 95 %)")
    ax.set_title("Deux profils de départ : gros consommateurs de journée,\n"
                 "et petits consommateurs qui appellent souvent le service client")
    ax.legend(frameon=False, loc="upper center")
    _save(fig, "eda_05_minutes_x_appels.png")


def fig_correlations(df):
    num = df.drop(columns=D.REDUNDANT).select_dtypes("number").drop(columns=["Area code"])
    num = num.assign(**{c: (df[c] == "Yes").astype(int) for c in D.BINARY})
    num = num.drop(columns=[D.TARGET])
    num["Churn (cible)"] = df[D.TARGET].astype(int)
    corr = num.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 7}, linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Corrélations linéaires (colonnes « charge » retirées)")
    _save(fig, "eda_06_correlations.png")


def fig_states(df):
    g = df.groupby("State")[D.TARGET].agg(["mean", "count"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(g.index, g["mean"], color=STAY)
    ax.axhline(df[D.TARGET].mean(), color=LEAVE, ls="--", lw=1.2, label="taux moyen")
    ax.set_ylabel("Taux de churn")
    ax.set_title("Taux de churn par État : 51 États, environ 50 clients chacun, écarts à lire avec prudence")
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.legend(frameon=False)
    _save(fig, "eda_07_etats.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(D.DATA_DIR / D.TRAIN_FILE)
    test = pd.read_csv(D.DATA_DIR / D.TEST_FILE)
    for d in (train, test):
        d[D.TARGET] = d[D.TARGET].astype(int)
    fig_target(train, test)
    fig_service_calls(train)
    fig_plans(train)
    fig_distributions(train)
    fig_day_minutes_calls(train)
    fig_correlations(train)
    fig_states(train)
    print("Figures écrites dans", FIG.relative_to(D.ROOT))


if __name__ == "__main__":
    main()
