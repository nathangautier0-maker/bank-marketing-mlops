from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

NUMERIQUES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "deja_contacte",
    "solde_negatif",
    "nb_contacts_total",
]
CATEGORIELLES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
    "tranche_age",
]
TAUX_MOIS = ["month"]  # le mois → son taux de « oui »
MODELES = ["logreg", "hgb", "rf", "knn"]
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def build_preprocessing(scaler: str = "standard") -> ColumnTransformer:
    """Préparation des colonnes : apprise sur le train seulement (au fit)."""
    if scaler not in SCALERS:  # normalisation inconnue → on refuse
        raise ValueError(f"Normalisation inconnue : {scaler}")
    plis = StratifiedKFold(5, shuffle=True, random_state=42)  # mêmes plis à chaque fit
    return ColumnTransformer(
        [
            ("numeriques", SCALERS[scaler](), NUMERIQUES),  # () crée l'objet
            (
                "categorielles",
                OneHotEncoder(
                    handle_unknown="ignore",  # catégorie inconnue OK
                    sparse_output=False,
                ),  # hgb exige du dense
                CATEGORIELLES,
            ),
            ("taux_mois", TargetEncoder(cv=plis), TAUX_MOIS),  # appris sans fuite
        ]
    )


def build_pipeline(
    model: str = "logreg", scaler: str = "standard", **params
) -> Pipeline:  # params = hyperparamètres du modèle
    if model == "logreg":
        classifier = LogisticRegression(max_iter=1000, **params)  # linéaire
    elif model == "hgb":
        classifier = HistGradientBoostingClassifier(random_state=42, **params)
    elif model == "rf":
        classifier = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1, **params
        )
    elif model == "knn":
        classifier = KNeighborsClassifier(n_neighbors=50, **params)
    else:
        raise ValueError(f"Modèle inconnu : {model}")  # autre nom → erreur claire
    return Pipeline(
        [
            ("preparation", build_preprocessing(scaler)),  # 1 : préparer
            ("modele", classifier),
        ]
    )  # 2 : prédire
