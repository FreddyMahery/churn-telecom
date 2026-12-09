# Prédire le désabonnement des clients d'un opérateur télécom

Projet de cours MISA (2025), repris et corrigé en 2026 pour mon portfolio.

**Question métier :** quels clients risquent de résilier leur abonnement, pour leur proposer une offre de rétention avant qu'ils partent ?

**Résultat :** un pipeline XGBoost évalué sans fuite de données, qui sur le jeu test (667 clients, 95 churners) atteint une **ROC AUC de 0,925** (IC 95 % : 0,876 à 0,963) et une **PR AUC de 0,877** (IC 95 % : 0,811 à 0,928, contre 0,14 pour le hasard). Au seuil retenu, il repère **77 churners sur 95 avec 11 fausses alertes**.

![Courbes ROC et précision-rappel](reports/figures/roc_pr_test.png)

## Ce que la reprise a corrigé

La première version (conservée dans [`notebooks/01_version_cours_originale.ipynb`](notebooks/01_version_cours_originale.ipynb)) annonçait une AUC de validation croisée de **0,985**. Ce chiffre venait d'une fuite : SMOTE et le scaler étaient appliqués à tout l'apprentissage *avant* la validation croisée, si bien que chaque pli de validation contenait des points synthétiques fabriqués à partir des points d'apprentissage.

| Protocole (mêmes hyperparamètres XGBoost) | ROC AUC en CV |
|---|---|
| Initial : SMOTE + scaler avant la CV | 0,985 ± 0,001 |
| Corrigé : SMOTE + scaler dans chaque pli (`imblearn.Pipeline`) | **0,915 ± 0,012** |

Autres corrections :

- **Baselines** ajoutées (classe majoritaire, régression logistique) pour situer les scores.
- `State` encodé en **one-hot** au lieu d'entiers 0 à 50 qui imposaient un ordre artificiel ; `Area code` traité comme catégorie.
- Colonnes *charge* retirées avec une justification mesurée : elles valent exactement minutes × tarif (corrélation > 0,99999).
- **Seuil de décision** choisi sur des prédictions hors-pli de l'apprentissage, et non laissé à 0,5.
- **Jeu test consulté une seule fois**, avec intervalles de confiance bootstrap. (Dans la première version, le XGBoost « réglé » faisait d'ailleurs moins bien sur le test que le XGBoost par défaut : F1 0,76 contre 0,78.)
- Vocabulaire : le χ² et les importances de variables montrent des **associations**, pas des causes.

## Ce que montrent les données

Chiffres calculés sur le fichier d'apprentissage (2 666 clients), avec des intervalles de confiance à 95 %.

![Répartition du churn](reports/figures/eda_01_repartition_churn.png)

Les deux fichiers ont la même proportion de départs, environ 14,5 %. Un modèle qui prédirait « reste » pour tout le monde aurait donc 85 % d'exactitude : c'est pour cela que l'exactitude n'est pas utilisée comme métrique.

![Churn selon les appels au service client](reports/figures/eda_02_appels_service_client.png)

Jusqu'à 3 appels au service client, le taux de churn reste autour de 10 %. À partir de 4 appels, il passe à environ 50 %. Ce saut brusque explique en partie pourquoi les modèles d'arbres battent la régression logistique.

![Churn selon les forfaits](reports/figures/eda_03_forfaits.png)

Les clients qui ont un forfait international partent quatre fois plus souvent (44 % contre 11 %). Ceux qui ont la messagerie vocale partent moins (9 % contre 17 %).

![Interaction minutes de journée et service client](reports/figures/eda_05_minutes_x_appels.png)

Deux profils de départ apparaissent. Les gros consommateurs de journée (plus de 250 minutes) partent beaucoup, peut-être à cause de leur facture. Les petits consommateurs qui appellent souvent le service client partent aussi, peut-être par mécontentement. Ce sont des associations observées : les explications sont des hypothèses à vérifier.

Autres graphiques : [distributions par statut](reports/figures/eda_04_distributions.png), [corrélations](reports/figures/eda_06_correlations.png), [taux de churn par État](reports/figures/eda_07_etats.png).

## Comparaison des modèles

Validation croisée stratifiée à 5 plis, sur l'apprentissage seul (2 666 clients). AP = précision moyenne (PR AUC), plus parlante que l'AUC quand seuls 14,6 % des clients partent.

| Modèle | ROC AUC | AP | F1 (seuil 0,5) |
|---|---|---|---|
| Baseline : classe majoritaire | 0,500 | 0,146 | 0,000 |
| Régression logistique (poids de classe) | 0,805 | 0,452 | 0,469 |
| Régression logistique + SMOTE | 0,800 | 0,448 | 0,467 |
| Random Forest | 0,910 | 0,844 | 0,680 |
| Random Forest (poids de classe) | 0,911 | 0,833 | 0,797 |
| Random Forest + SMOTE | 0,906 | 0,803 | 0,750 |
| HistGradientBoosting (scikit-learn) | 0,910 | 0,867 | 0,838 |
| XGBoost | 0,907 | 0,862 | 0,835 |
| XGBoost + SMOTE | 0,913 | 0,859 | 0,835 |

Les arbres boostés dominent nettement le modèle linéaire, et HistGradientBoosting sans réglage fait jeu égal avec XGBoost. Pour la forêt aléatoire, de simples poids de classe font mieux que SMOTE. Une fois évalué proprement, **SMOTE n'apporte rien de mesurable à XGBoost** : la recherche d'hyperparamètres, qui avait le choix, l'a écarté. Le déséquilibre se gère plus simplement par le seuil.

## Choisir le seuil selon le coût

Rater un futur churner (faux négatif) coûte un client ; alerter à tort (faux positif) coûte une offre de rétention inutile. Sans montants réels, plusieurs règles sont proposées, toutes fixées sur l'apprentissage puis appliquées au test :

| Règle (fixée hors-pli) | Seuil | Précision | Rappel | Churners repérés / 95 | Fausses alertes |
|---|---|---|---|---|---|
| Par défaut | 0,50 | 0,94 | 0,72 | 68 | 4 |
| F1 maximal (retenu) | 0,35 | 0,88 | 0,81 | 77 | 11 |
| Coût min., un FN coûte 5 × un FP | 0,29 | 0,83 | 0,82 | 78 | 16 |
| Coût min., un FN coûte 10 × un FP | 0,17 | 0,71 | 0,86 | 82 | 33 |

Avec le coût réel d'une offre et la valeur d'un client (en ariary par exemple), il suffit de remplacer le ratio dans `choose_thresholds` ([`src/churn/evaluation.py`](src/churn/evaluation.py)).

![Précision, rappel et F1 selon le seuil](reports/figures/seuils_hors_pli.png)

![Coût des erreurs selon le seuil](reports/figures/cout_selon_seuil.png)

![Matrices de confusion](reports/figures/confusion_test.png)

Le graphique de coût suppose qu'une offre envoyée à un vrai churner le retient ; avec un taux de succès réel de l'offre, le seuil optimal se déplace.

## Variables les plus associées au churn

![Importance par permutation](reports/figures/importance_permutation.png)

Les minutes consommées en journée, le nombre d'appels au service client et le forfait international sont les variables dont le modèle dépend le plus. Ce sont des **associations** observées dans ces données : elles orientent des hypothèses (par exemple sur la qualité du service client), à valider par une expérience avant toute décision.

## Limites

- Un seul jeu de données public, ancien et américain (BigML / Orange Telecom), sans dimension temporelle.
- Test de 667 clients dont 95 churners : les intervalles de confiance restent larges.
- Seuils de coût illustratifs, à recalibrer avec des montants réels.

## Reproduire

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# placer churn-bigml-80.csv et churn-bigml-20.csv dans data/raw/ (voir data/README.md)
python src/eda.py              # graphiques d'exploration
python src/train.py            # environ 1 minute ; écrit reports/results/ et reports/figures/
jupyter notebook notebooks/02_pipeline_corrige.ipynb
```

## Organisation

```
data/README.md                 où télécharger les données (non redistribuées)
src/churn/data.py              chargement et préparation
src/churn/models.py            pipelines imblearn (prétraitement + SMOTE optionnel + modèle)
src/churn/evaluation.py        métriques, choix des seuils, bootstrap
src/eda.py                     graphiques d'exploration des données
src/train.py                   expérience complète en ligne de commande
notebooks/01_...originale      version du cours, conservée telle quelle
notebooks/02_pipeline_corrige  analyse commentée de la version corrigée
reports/                       résultats chiffrés (CSV, JSON) et figures
report/                        rapport LaTeX et PDF
```

## Exécution

Résultats obtenus le 9 décembre 2026 (Python 3.11, versions figées dans `requirements.txt`). Le notebook d'origine, relancé tel quel avec ces versions, redonne ses chiffres publiés.

## Références et outils

- Documentation : [scikit-learn](https://scikit-learn.org/stable/), [imbalanced-learn](https://imbalanced-learn.org/stable/) (en particulier l'usage de SMOTE dans un `Pipeline`), [XGBoost](https://xgboost.readthedocs.io/).
- Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling Technique*, Journal of Artificial Intelligence Research 16.

## Données

Jeu *Telecom Churn* (BigML, issu d'Orange Telecom), disponible sur [Kaggle](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets). Les fichiers ne sont pas copiés dans ce dépôt.

## Licence

Code et textes sous licence MIT. Les données restent soumises aux conditions de leur source.
