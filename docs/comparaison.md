# Comparaison des modèles

Recherche par `GridSearchCV` sur le train seulement, validation croisée stratifiée à 3 plis, score PR AUC (`average_precision`).

## PR AUC (CV)

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | 0.430 | 0.430 | 0.430 |
| rf | 0.417 | 0.417 | 0.417 |
| knn | 0.337 | 0.317 | 0.351 |

## Meilleur réglage de chaque modèle

| Modèle | Normalisation | Paramètres | PR AUC (CV) |
|---|---|---|---|
| hgb | indifférente | `learning_rate=0.05`, `max_depth=None` | 0.430 |
| rf | indifférente | `max_depth=None`, `min_samples_leaf=5` | 0.417 |
| logreg | indifférente au millième | `C=1.0` | 0.390 |
| knn | minmax | `n_neighbors=100` | 0.351 |

Le meilleur modèle en validation croisée est `hgb`.

## Questions

### 1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ?

`hgb` donne les mêmes scores avec les trois normalisations pour chaque réglage. `rf` est lui aussi quasiment inchangé. Ces arbres découpent les données, avec la normalisation qui déplace les valeurs et les seuils mais conserve l'ordre des clients.

`knn` passe de 0.317 (robust) à 0.351 (minmax). Il compare des distances, donc une colonne à grande échelle pèse davantage dans le choix des voisins.

`logreg` apprend des poids avec son meilleur score qui reste à 0.390. De petits écarts apparaissent aux faibles valeurs de `C` (0.368 à 0.373 pour 0.01, 0.386 à 0.388 pour 0.1), car l'échelle agit sur la pénalisation. 

### 2. Pourquoi knn est-il le moins bon avec RobustScaler ?

`RobustScaler` soustrait la médiane et divise par l'écart interquartile. Pour `pdays`, au moins 75 % des valeurs valent -1 donc l'écart interquartile est nul. scikit-learn divise alors par 1, et la colonne n'est donc pas réduite. Ses valeurs qui atteignent plusieurs centaines dominent alors les distances face aux colonnes proches de 0 à 1. 

### 3. En standard, le meilleur k de knn est 100, le bord de la grille. Que faire ?

Le meilleur k est peut-être au-delà. Il faut élargir la grille puis relancer la recherche sur le train. On continue jusqu'à ce que le meilleur k soit à l'intérieur de la grille ou que le gain devienne négligeable.

### 4. Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?

On cherche seulement sur le train car La validation croisée découpe le train pour comparer les réglages. La validation reste disponible pour les choix suivants, et le test pour estimer une seule fois la performance finale sur des données jamais utilisées.


## Choix du meilleur modèle (MLflow)

| Modèle | seuil | cout_val |
|---|---|---|
| hgb | 0.10 | 28 800 € |
| rf | 0.15 | 29 655 € |
| logreg | 0.10 | 32 165 € |
| knn | 0.10 | 32 290 € |

**1. Quel modèle choisissez-vous, et pourquoi ?**
Nous choisissons hgb, car il a le coût métier le plus bas sur la validation (28 800 €), soit 855 € de moins que rf, le deuxième.

**2. Pourquoi choisir sur cout_val et pas sur cout_test ?**
La validation sert à choisir le modèle et le seuil. Le test sert seulement à annoncer la performance finale : si on choisissait dessus, le résultat annoncé serait trop optimiste.

## Le registre de modèles

**1. Pourquoi l'API de la séance 5 chargera-t-elle @champion et non la version 2 ?**

@champion est une étiquette qu'on peut déplacer. On change l'alias avec promote.py quand un meilleur modèle arrive et l'API prend ce nouveau modèle sans modification de code ni redéploiement. 

**2. Pourquoi le challenger doit-il être un autre type de modèle ?**

Le challenger est une solution de secours. Si le champion pose problème (bugs...), un challenger du même type aurait le même défaut alors qu'un modèle d'une autre famille a des faiblesses différentes. 
