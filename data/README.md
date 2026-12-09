# Données

Les fichiers CSV **ne sont pas inclus** dans ce dépôt. Il s'agit du jeu public *Telecom Churn* (BigML, données issues d'Orange Telecom), déjà découpé en 80 % / 20 %.

1. Télécharger les deux fichiers depuis Kaggle : <https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets>
2. Les placer ici, sans les renommer :

```
data/raw/churn-bigml-80.csv   # 2 666 clients : apprentissage + validation croisée
data/raw/churn-bigml-20.csv   #   667 clients : test final, utilisé une seule fois
```

Chaque ligne est un client : État, ancienneté, indicatif, forfaits international / messagerie, minutes et appels par période, appels au service client, et la cible `Churn` (True / False). Environ 14,5 % de churn dans chaque fichier.
