"""Tests de la correction des classes dans scripts/preparer_donnees.py."""

import importlib.util
from pathlib import Path

CHEMIN = Path(__file__).resolve().parents[1] / "scripts" / "preparer_donnees.py"
spec = importlib.util.spec_from_file_location("preparer_donnees", CHEMIN)
preparer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparer)


def test_classe_1_ramenee_a_0():
    # Le cas de sputum_train_0853.txt
    texte, n = preparer.classes_ramenees_a_zero("1 0.8460625 0.330375 0.053 0.062")
    assert texte == "0 0.8460625 0.330375 0.053 0.062"
    assert n == 1


def test_etiquette_correcte_inchangee():
    original = "0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"
    texte, n = preparer.classes_ramenees_a_zero(original)
    assert texte == original
    assert n == 0


def test_etiquette_vide():
    assert preparer.classes_ramenees_a_zero("") == ("", 0)
