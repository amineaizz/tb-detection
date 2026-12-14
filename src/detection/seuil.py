"""T15 - Metriques en fonction du seuil de confiance.

Entree : une liste de paires (dets, gts) par image
    dets : (n, 5) x1, y1, x2, y2, conf   (detections obtenues avec un seuil tres bas)
    gts  : (m, 4) x1, y1, x2, y2         (verite terrain)
Pour chaque seuil, on garde les detections dont conf >= seuil, puis on mesure
precision, rappel et surtout l'erreur de COMPTAGE : le grade OMS depend du
nombre de bacilles, pas des boites.
"""
import os

import numpy as np

from src.detection.tiling import apparier


def lire_verite_terrain(chemin_label, largeur, hauteur):
    """Etiquettes YOLO normalisees (cls xc yc w h) -> (m, 4) x1,y1,x2,y2 en pixels."""
    if not os.path.exists(chemin_label):
        return np.zeros((0, 4))
    boites = []
    for ligne in open(chemin_label).read().strip().splitlines():
        _, xc, yc, w, h = map(float, ligne.split()[:5])
        boites.append([(xc - w / 2) * largeur, (yc - h / 2) * hauteur,
                       (xc + w / 2) * largeur, (yc + h / 2) * hauteur])
    return np.array(boites).reshape(-1, 4)


def metriques_au_seuil(paires, seuil, iou_seuil=0.5):
    tp = fp = fn = 0
    erreurs, ecarts = [], []
    total_pred = total_gt = 0
    for dets, gts in paires:
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        gardees = dets[dets[:, 4] >= seuil]
        a, b, c = apparier(gardees, gts, iou_seuil)
        tp, fp, fn = tp + a, fp + b, fn + c
        n_gt = len(np.asarray(gts).reshape(-1, 4))
        erreurs.append(abs(len(gardees) - n_gt))
        ecarts.append(len(gardees) - n_gt)
        total_pred += len(gardees)
        total_gt += n_gt
    precision = tp / max(tp + fp, 1)
    rappel = tp / max(tp + fn, 1)
    return {
        "seuil": float(seuil),
        "precision": precision,
        "rappel": rappel,
        "f1": 2 * precision * rappel / max(precision + rappel, 1e-9),
        "erreur_moyenne_comptage": float(np.mean(erreurs)),
        "biais_moyen": float(np.mean(ecarts)),            # > 0 : on sur-compte
        "biais_total_relatif": (total_pred - total_gt) / max(total_gt, 1),
        "tp": tp, "fp": fp, "fn": fn,
    }


def courbe(paires, seuils, iou_seuil=0.5):
    return [metriques_au_seuil(paires, s, iou_seuil) for s in seuils]


def choisir_seuil(resultats):
    """Deux candidats : meilleure erreur de comptage (a privilegier) et meilleur F1."""
    par_comptage = min(resultats, key=lambda r: (r["erreur_moyenne_comptage"], -r["f1"]))
    par_f1 = max(resultats, key=lambda r: r["f1"])
    return {"comptage": par_comptage, "f1": par_f1}