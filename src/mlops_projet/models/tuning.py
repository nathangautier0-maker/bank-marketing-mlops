import argparse

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline

# dictionnaire 
GRILLES = {
    "logreg": {"modele__C": [0.01, 0.1, 1.0]},
    "hgb": {"modele__learning_rate": [0.05, 0.1],
            "modele__max_depth": [3, None]},
    "rf": {"modele__max_depth": [10, None],
           "modele__min_samples_leaf": [1, 5]},
    "knn": {"modele__n_neighbors": [25, 50, 100]},
}


def rechercher(model: str, scaler: str, X, y) -> GridSearchCV:
    """Essaie chaque combinaison de la grille et renvoie la recherche entraînée."""
    recherche = GridSearchCV(
        build_pipeline(model, scaler),
        GRILLES[model],
        scoring="average_precision",  # PR AUC
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,  # tous les cœurs
    )
    recherche.fit(X, y)
    return recherche


def main():
    parser = argparse.ArgumentParser(description="Recherche d'hyperparamètres")
    parser.add_argument("--model", choices=MODELES, default="logreg")
    parser.add_argument("--scaler", choices=list(SCALERS), default="standard")
    args = parser.parse_args()

    # validation et test restent de côté
    X_train, _, _, y_train, _, _ = charger_et_decouper()
    recherche = rechercher(args.model, args.scaler, X_train, y_train)

    resultats = recherche.cv_results_
    for params, score in zip(resultats["params"], resultats["mean_test_score"]):
        print(f"{params} : {score:.3f}")
    print(f"Meilleurs paramètres : {recherche.best_params_}")
    print(f"PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()