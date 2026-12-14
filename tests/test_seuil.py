import numpy as np

from src.detection.seuil import (choisir_seuil, courbe, lire_verite_terrain,
                                 metriques_au_seuil)

GT = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=float)


def _paires():
    dets = np.array([[10, 10, 50, 50, 0.9],          # vrai positif sur
                     [100, 100, 140, 140, 0.4],      # vrai positif peu sur
                     [300, 300, 340, 340, 0.2]])     # faux positif
    return [(dets, GT)]


def test_seuil_haut_perd_du_rappel():
    r = metriques_au_seuil(_paires(), 0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 1)
    assert r["rappel"] == 0.5 and r["precision"] == 1.0


def test_seuil_bas_ajoute_un_faux_positif():
    r = metriques_au_seuil(_paires(), 0.1)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 0)
    assert r["biais_moyen"] == 1 and r["erreur_moyenne_comptage"] == 1


def test_seuil_intermediaire_compte_juste():
    r = metriques_au_seuil(_paires(), 0.3)
    assert r["erreur_moyenne_comptage"] == 0
    assert r["biais_total_relatif"] == 0


def test_choisir_seuil_prefere_le_bon_comptage():
    res = courbe(_paires(), [0.1, 0.3, 0.5])
    assert choisir_seuil(res)["comptage"]["seuil"] == 0.3


def test_image_sans_bacille_ni_detection():
    r = metriques_au_seuil([(np.zeros((0, 5)), np.zeros((0, 4)))], 0.5)
    assert r["erreur_moyenne_comptage"] == 0 and r["tp"] == 0


def test_lire_verite_terrain(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.1 0.2\n")
    out = lire_verite_terrain(str(f), 640, 480)
    assert np.allclose(out, [[288, 192, 352, 288]])


def test_lire_verite_terrain_fichier_absent(tmp_path):
    assert lire_verite_terrain(str(tmp_path / "x.txt"), 640, 480).shape == (0, 4)