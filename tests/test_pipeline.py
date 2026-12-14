import cv2
import numpy as np

from src.pipeline.pipeline import analyser_image, analyser_lame


def _fichier(tmp_path, nom="a.jpg"):
    chemin = tmp_path / nom
    cv2.imwrite(str(chemin), np.full((800, 1000, 3), 120, dtype=np.uint8))
    return str(chemin)


def _controle_ok(_chemin):
    return {"exploitable": True, "alerts": []}


def _controle_rejete(_chemin):
    return {"exploitable": False, "alerts": ["image_sombre"]}


def _faux_modele(_image):
    return np.array([[100, 100, 140, 120, 0.90],     # gardee
                     [300, 300, 340, 320, 0.50],     # gardee
                     [500, 500, 540, 520, 0.20]])    # sous le seuil 0,35


def test_image_exploitable(tmp_path):
    r = analyser_image(_fichier(tmp_path), _faux_modele, controle_fn=_controle_ok)
    assert r["image"] == "a.jpg" and r["exploitable"] is True
    assert r["count"] == 2 == len(r["boxes"])
    assert r["alerts"] == []
    assert r["boxes"][0] == {"bbox": [120.0, 110.0, 40.0, 20.0], "confidence": 0.9}


def test_image_rejetee_pas_de_detection(tmp_path):
    def jamais(_image):
        raise AssertionError("le modele ne doit pas tourner sur une image rejetee")
    r = analyser_image(_fichier(tmp_path), jamais, controle_fn=_controle_rejete)
    assert r == {"image": "a.jpg", "exploitable": False, "boxes": [],
                 "count": None, "alerts": ["image_sombre"]}


def test_alertes_du_controle_conservees(tmp_path):
    r = analyser_image(_fichier(tmp_path), _faux_modele,
                       controle_fn=lambda c: {"exploitable": True, "alerts": ["image_floue"]})
    assert r["exploitable"] is True and r["alerts"] == ["image_floue"]


def test_controle_sous_forme_d_objet(tmp_path):
    class Resultat:
        exploitable = True
        alerts = []
    r = analyser_image(_fichier(tmp_path), _faux_modele, controle_fn=lambda c: Resultat())
    assert r["count"] == 2


def test_lame_ignore_les_images_rejetees(tmp_path):
    chemins = [_fichier(tmp_path, f"c{i}.jpg") for i in range(4)]
    controles = {chemins[0]: _controle_rejete}

    def controle(chemin):
        return controles.get(chemin, _controle_ok)(chemin)

    lame, images = analyser_lame("lame01", chemins, _faux_modele, controle_fn=controle)
    assert len(images) == 4
    assert lame["fields"] == 3                 # l'image rejetee ne compte pas
    assert lame["total_baar"] == 6             # 3 champs x 2 bacilles
    assert lame["alerts"] == ["champs_insuffisants"]   # 3 champs < 20
