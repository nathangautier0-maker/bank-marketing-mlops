import numpy as np
import pytest

from mlops_projet.models.evaluate import cout_metier, meilleur_seuil

# les 4 clients du contrôle de la partie 1
Y = np.array([1, 0, 1, 0])
PROBA = np.array([0.9, 0.4, 0.2, 0.05])


@pytest.mark.parametrize(("seuil", "cout"), [(0.5, 55), (0.3, 60), (0.1, 15), (0.0, 20), (0.4, 60)])
def test_cout_metier(seuil, cout):
    assert cout_metier(Y, PROBA, seuil) == cout


def test_seuil_invalide():
    with pytest.raises(ValueError):
        cout_metier(Y, PROBA, 1.5)


def test_meilleur_seuil():
    assert meilleur_seuil(Y, PROBA, [0.5, 0.3, 0.1]) == (0.1, 15.0)
