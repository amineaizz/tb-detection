"""Tests du contrôle qualité (T09).

Les images sont fabriquées ici, pour que les tests tournent aussi en CI, sans
les données du projet.
"""

import json

import cv2
import numpy as np
import pytest

from src.quality.controle import (
    ALERTES_BLOQUANTES,
    NETTETE_MIN,
    controler_image,
)

# Codes prévus dans docs/format_json.md
CODES_AUTORISES = {
    "image_illisible",
    "resolution_insuffisante",
    "image_sombre",
    "image_surexposee",
    "image_floue",
}


def frottis(largeur=1024, hauteur=768, graine=0):
    """Image qui ressemble à un champ du jeu ZN : fond jaunâtre, grain, bacilles violets."""
    rng = np.random.default_rng(graine)
    image = np.full((hauteur, largeur, 3), (120, 185, 200), dtype=np.uint8)
    grain = rng.normal(0, 8, image.shape)
    image = np.clip(image + grain, 0, 255).astype(np.uint8)
    for _ in range(12):
        x, y = int(rng.integers(20, largeur - 60)), int(rng.integers(20, hauteur - 60))
        cv2.line(image, (x, y), (x + 35, y + 15), (170, 60, 120), 3)
    return image


def encoder(image, extension=".jpg"):
    ok, tampon = cv2.imencode(extension, image)
    assert ok
    return tampon.tobytes()


def test_image_normale_acceptee():
    resultat = controler_image(frottis())
    assert resultat["exploitable"] is True
    assert resultat["alerts"] == []


def test_image_noire_rejetee():
    # Le cas de sputum_train_0700.jpg
    noire = np.zeros((960, 1280, 3), dtype=np.uint8)
    resultat = controler_image(noire)
    assert resultat["exploitable"] is False
    assert "image_sombre" in resultat["alerts"]


def test_image_surexposee_rejetee():
    blanche = np.full((960, 1280, 3), 255, dtype=np.uint8)
    resultat = controler_image(blanche)
    assert resultat["exploitable"] is False
    assert "image_surexposee" in resultat["alerts"]


def test_image_trop_petite_rejetee():
    resultat = controler_image(frottis(largeur=600, hauteur=400))
    assert resultat["exploitable"] is False
    assert resultat["alerts"] == ["resolution_insuffisante"]
    

def test_image_640x480_acceptee():
    # Même format que sputum_test_0039, 0058 et 0131, présent aussi dans le train
    resultat = controler_image(frottis(largeur=640, hauteur=480))
    assert resultat["exploitable"] is True
    assert "resolution_insuffisante" not in resultat["alerts"]


def test_image_floue_reste_exploitable():
    floue = cv2.GaussianBlur(frottis(), (0, 0), sigmaX=8)
    resultat = controler_image(floue)
    assert resultat["mesures"]["nettete"] < NETTETE_MIN
    assert resultat["exploitable"] is True
    assert resultat["alerts"] == ["image_floue"]


@pytest.mark.parametrize("source", [b"", b"pas une image", "fichier/qui/n/existe/pas.jpg"])
def test_image_illisible(source):
    resultat = controler_image(source)
    assert resultat == {"exploitable": False, "alerts": ["image_illisible"], "mesures": {}}


def test_lecture_depuis_octets_et_chemin_avec_accents(tmp_path):
    octets = encoder(frottis(), ".png")
    dossier = tmp_path / "données réelles"
    dossier.mkdir()
    chemin = dossier / "champ_é.png"
    chemin.write_bytes(octets)

    depuis_octets = controler_image(octets)
    depuis_chemin = controler_image(chemin)
    assert depuis_octets["exploitable"] is True
    assert depuis_octets == depuis_chemin


def test_resultat_serialisable_et_codes_connus():
    for image in (frottis(), np.zeros((700, 700, 3), dtype=np.uint8), frottis(300, 300)):
        resultat = controler_image(image)
        json.dumps(resultat)  # doit passer sans erreur, pas de types numpy
        assert set(resultat["alerts"]) <= CODES_AUTORISES
        bloquee = any(a in ALERTES_BLOQUANTES for a in resultat["alerts"])
        assert resultat["exploitable"] is not bloquee
