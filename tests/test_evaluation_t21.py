"""Tests de l'évaluation T21, sans modèle ni données : tout est fabriqué ici."""

import importlib.util
from pathlib import Path

import numpy as np

CHEMIN = Path(__file__).resolve().parents[1] / "scripts" / "evaluer_t21.py"
spec = importlib.util.spec_from_file_location("evaluer_t21", CHEMIN)
t21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t21)

BOITE = [100.0, 100.0, 140.0, 120.0]


def image(fond, camera, n_trouves, n_rates, exploitable=True):
    """Image avec n_trouves bacilles détectés et n_rates bacilles manqués."""
    gts, dets = [], []
    for i in range(n_trouves + n_rates):
        x1, y1, x2, y2 = BOITE
        decalage = 60.0 * i
        gts.append([x1 + decalage, y1, x2 + decalage, y2])
        if i < n_trouves:
            dets.append([x1 + decalage, y1, x2 + decalage, y2, 0.9])
    return {
        "fond": fond,
        "camera": camera,
        "exploitable": exploitable,
        "dets": np.array(dets, dtype=float).reshape(-1, 5),
        "gts": np.array(gts, dtype=float).reshape(-1, 4),
    }


def ligne(groupes, critere, valeur):
    return next(g for g in groupes if g["critere"] == critere and g["valeur"] == valeur)


def test_metriques_separees_par_fond_et_camera():
    images = [
        image("Yellowish", "Hayear", n_trouves=2, n_rates=0),
        image("Bluish", "Optilab", n_trouves=0, n_rates=2, exploitable=False),
    ]
    groupes = t21.metriques_par_groupe(images, seuil=0.35)

    assert ligne(groupes, "fond", "Yellowish")["rappel"] == 1.0
    assert ligne(groupes, "fond", "Bluish")["rappel"] == 0.0
    assert ligne(groupes, "camera", "Optilab")["rejetees_qc"] == 1
    tous = ligne(groupes, "tous", "tous")
    assert tous["images"] == 2
    assert tous["bacilles"] == 4
    assert tous["rappel"] == 0.5
    assert groupes[0]["critere"] == "tous"


def test_detection_sous_le_seuil_ignoree():
    img = image("Yellowish", "Hayear", n_trouves=1, n_rates=0)
    img["dets"][:, 4] = 0.2
    tous = ligne(t21.metriques_par_groupe([img], seuil=0.35), "tous", "tous")
    assert tous["rappel"] == 0.0
    assert tous["biais_comptage"] == -1.0


def test_rapports_images_suit_le_pipeline():
    cache = {
        "ok": {"exploitable": True, "alerts": [],
               "dets": [BOITE + [0.9], BOITE + [0.1]]},
        "rejetee": {"exploitable": False, "alerts": ["image_sombre"], "dets": [BOITE + [0.9]]},
    }
    rapports = t21.rapports_images(cache, seuil=0.35)
    assert rapports["ok"]["count"] == 1  # la boîte à 0,1 est sous le seuil
    assert rapports["rejetee"]["count"] is None
    assert rapports["rejetee"]["alerts"] == ["image_sombre"]


def test_accord_de_grade():
    # 20 champs à 11 BAAR : moyenne > 10, donc 3+
    rapports = {f"c{i}": {"image": f"c{i}", "exploitable": True, "boxes": [],
                          "count": 11, "alerts": []} for i in range(20)}
    champs = [f"c{i}" for i in range(20)]
    lames = [
        {"lame": "3plus_01", "type": "3+", "nb_champs": 20, "images": champs,
         "total_baar": 220, "grade_reference": "3+"},
        {"lame": "mixte_01", "type": "mixte", "nb_champs": 20, "images": champs,
         "total_baar": 100, "grade_reference": "2+"},
    ]
    resultat = t21.accord_grades(lames, rapports)

    assert resultat["accord"] == 1
    assert resultat["par_type"]["3+"] == {"lames": 1, "accord": 1, "ecart_baar_relatif": 0.0}
    assert resultat["par_type"]["mixte"]["ecart_baar_relatif"] == 1.2
    assert {"reference": "2+", "predit": "3+", "lames": 1} in resultat["confusion"]
    assert resultat["details"][0]["champs_exploitables"] == 20
