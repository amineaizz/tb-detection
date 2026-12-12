"""Tests des lames simulées (T17), sur un faux dossier de labels."""

import importlib.util
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lames_simulees", RACINE / "scripts" / "lames_simulees.py")
lames_simulees = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lames_simulees)


def ecrire_labels(dossier, comptes):
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, n in comptes.items():
        lignes = ["0 0.5 0.5 0.05 0.05"] * n
        (dossier / f"{nom}.txt").write_text("\n".join(lignes) + ("\n" if n else ""))


@pytest.fixture
def comptes():
    # 40 images très chargées, 80 moyennes, 10 vides
    c = {f"dense_{i:03d}": 12 + i % 5 for i in range(40)}
    c.update({f"moyen_{i:03d}": 1 + i % 10 for i in range(80)})
    c.update({f"vide_{i:03d}": 0 for i in range(10)})
    return c


def test_compter_baar(tmp_path):
    ecrire_labels(tmp_path, {"a": 0, "b": 3, "c": 15})
    assert lames_simulees.compter_baar(tmp_path) == {"a": 0, "b": 3, "c": 15}


def test_nombre_de_champs_et_pas_de_doublon(comptes):
    lames = lames_simulees.construire_lames(comptes, par_type=5)
    assert len(lames) == 15
    for lame in lames:
        assert len(lame["images"]) == lame["nb_champs"]
        assert len(set(lame["images"])) == lame["nb_champs"]
        assert lame["total_baar"] == sum(comptes[i] for i in lame["images"])


def test_les_lames_ciblees_retrouvent_leur_grade(comptes):
    lames = lames_simulees.construire_lames(comptes, par_type=5)
    for lame in lames:
        if lame["type"] in ("3+", "2+"):
            assert lame["grade_reference"] == lame["type"]
        assert lame["nb_champs"] == {"3+": 20, "2+": 50, "mixte": 100}[lame["type"]]


def test_meme_graine_memes_lames(comptes):
    a = lames_simulees.construire_lames(comptes, par_type=3, graine=7)
    b = lames_simulees.construire_lames(comptes, par_type=3, graine=7)
    c = lames_simulees.construire_lames(comptes, par_type=3, graine=8)
    assert a == b
    assert a != c


def test_pas_assez_d_images(comptes):
    peu = {k: v for k, v in comptes.items() if not k.startswith("dense")}
    with pytest.raises(ValueError, match="3\\+"):
        lames_simulees.construire_lames(peu, par_type=1)
