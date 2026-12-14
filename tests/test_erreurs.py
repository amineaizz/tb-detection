import numpy as np

from src.detection.erreurs import (appariement_detaille, classer_erreurs,
                                   dessiner_erreurs, pires_images)

GTS = np.array([[10, 10, 50, 50], [100, 100, 140, 140], [200, 200, 240, 240]], float)


def test_appariement_detaille():
    preds = [[10, 10, 50, 50, 0.9], [300, 300, 340, 340, 0.8]]
    paires, fp, fn = appariement_detaille(preds, GTS)
    assert paires == [(0, 0)] and fp == [1] and fn == [1, 2]


def test_causes_des_faux_positifs():
    preds_bas = np.array([[10, 10, 50, 50, 0.9],        # vrai positif
                          [12, 12, 52, 52, 0.7],        # doublon du premier
                          [120, 120, 160, 160, 0.6],    # mal place (IoU ~ 0,14)
                          [400, 400, 440, 440, 0.5]])   # fond
    d = classer_erreurs(preds_bas, GTS, seuil=0.35)
    assert {e["cause"] for e in d["fp"]} == {"doublon", "localisation", "fond"}
    assert len(d["paires"]) == 1


def test_causes_des_faux_negatifs():
    preds_bas = np.array([[10, 10, 50, 50, 0.9],        # gt 0 trouve
                          [100, 100, 140, 140, 0.2],    # gt 1 vu sous le seuil
                          [210, 210, 250, 250, 0.8]])   # gt 2 : IoU 0,39 -> localisation
    d = classer_erreurs(preds_bas, GTS, seuil=0.35)
    causes = {tuple(np.round(e["box"])): e["cause"] for e in d["fn"]}
    assert causes[(100, 100, 140, 140)] == "sous_seuil"
    assert causes[(200, 200, 240, 240)] == "localisation"


def test_bacille_non_detecte_et_image_sans_prediction():
    d = classer_erreurs(np.zeros((0, 5)), GTS, seuil=0.35)
    assert [e["cause"] for e in d["fn"]] == ["non_detecte"] * 3 and d["fp"] == []


def test_voisin_une_detection_pour_deux_bacilles():
    gts = np.array([[10, 10, 50, 50], [14, 12, 54, 52]], float)   # bacilles colles
    preds_bas = np.array([[11, 10, 51, 50, 0.9]])
    d = classer_erreurs(preds_bas, gts, seuil=0.35)
    assert len(d["paires"]) == 1 and [e["cause"] for e in d["fn"]] == ["voisin"]


def test_dessin_et_tri():
    img = np.full((600, 800, 3), 200, np.uint8)
    d = classer_erreurs(np.array([[10, 10, 50, 50, 0.9], [400, 400, 440, 440, 0.5]]), GTS, 0.35)
    assert dessiner_erreurs(img, d, GTS).shape == img.shape
    stats = [{"image": "a", "fp": 1, "fn": 0, "erreur_signee": 1},
             {"image": "b", "fp": 3, "fn": 2, "erreur_signee": 1},
             {"image": "c", "fp": 0, "fn": 5, "erreur_signee": -5}]
    assert [s["image"] for s in pires_images(stats, 2)] == ["c", "b"]   # egalite (5 erreurs) : la plus grosse erreur de comptage d'abord
