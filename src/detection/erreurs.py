"""T22 - Analyse d'erreurs : quelles detections sont fausses, et pourquoi ?

Pour une image, on compare les detections (seuil de confiance retenu en T15) a la
verite terrain et on classe chaque erreur par cause probable :

  Faux positifs (detection sans bacille correspondant)
    fond          : ne recouvre aucun bacille (IoU < 0,1) -> debris, fond colore
    localisation  : recouvre un peu un bacille (0,1 <= IoU < 0,5) -> boite mal placee
    doublon       : recouvre un bacille deja detecte (IoU >= 0,5) -> detection en double

  Faux negatifs (bacille annote non retrouve)
    sous_seuil    : le modele l'a vu avec une confiance < seuil
    voisin        : sa detection a ete attribuee a un bacille voisin (bacilles colles)
    localisation  : une detection le recouvre un peu (0,1 <= IoU < 0,5)
    non_detecte   : aucune detection ne le recouvre
"""
import cv2
import numpy as np

from src.detection.tiling import iou

CAUSES_FP = ("fond", "localisation", "doublon")
CAUSES_FN = ("sous_seuil", "voisin", "localisation", "non_detecte")


def appariement_detaille(preds, gts, iou_seuil=0.5):
    """Meme appariement glouton que `apparier`, mais avec les indices.

    Retourne (paires [(i_pred, j_gt)], faux_positifs [i_pred], faux_negatifs [j_gt]).
    """
    preds = np.asarray(preds, dtype=float).reshape(-1, 5)
    gts = np.asarray(gts, dtype=float).reshape(-1, 4)
    pris = np.zeros(len(gts), dtype=bool)
    paires, faux_pos = [], []
    for i in np.argsort(-preds[:, 4]):
        if len(gts) == 0:
            faux_pos.append(int(i))
            continue
        scores = iou(preds[i, :4], gts)
        scores[pris] = -1
        j = int(np.argmax(scores))
        if scores[j] >= iou_seuil:
            pris[j] = True
            paires.append((int(i), j))
        else:
            faux_pos.append(int(i))
    faux_neg = [int(j) for j in np.flatnonzero(~pris)]
    return paires, faux_pos, faux_neg


def classer_erreurs(preds_bas, gts, seuil, iou_seuil=0.5):
    """Classe les erreurs d'une image.

    preds_bas : detections obtenues avec un seuil tres bas (0,001), (n, 5)
    Retourne un dict : paires, fp, fn (listes de dicts avec la cause), gardees.
    """
    preds_bas = np.asarray(preds_bas, dtype=float).reshape(-1, 5)
    gts = np.asarray(gts, dtype=float).reshape(-1, 4)
    gardees = preds_bas[preds_bas[:, 4] >= seuil]
    paires, faux_pos, faux_neg = appariement_detaille(gardees, gts, iou_seuil)

    fp = []
    for i in faux_pos:
        m = float(iou(gardees[i, :4], gts).max()) if len(gts) else 0.0
        cause = "doublon" if m >= iou_seuil else "localisation" if m >= 0.1 else "fond"
        fp.append({"box": gardees[i, :4].tolist(), "conf": float(gardees[i, 4]),
                   "cause": cause, "iou_max": m})

    fn = []
    for j in faux_neg:
        if len(preds_bas):
            ious = iou(gts[j], preds_bas[:, :4])
            k = int(np.argmax(ious))
            m, conf_k = float(ious[k]), float(preds_bas[k, 4])
        else:
            m, conf_k = 0.0, 0.0
        if m >= iou_seuil:
            cause = "voisin" if conf_k >= seuil else "sous_seuil"
        elif m >= 0.1:
            cause = "localisation"
        else:
            cause = "non_detecte"
        fn.append({"box": gts[j].tolist(), "cause": cause, "conf_meilleure": conf_k})

    return {"paires": paires, "fp": fp, "fn": fn, "gardees": gardees}


def dessiner_erreurs(image, details, gts, largeur_sortie=1000):
    """Image annotee : vert = bien detecte, rouge = faux positif, orange = bacille manque."""
    img = image.copy()
    ep = max(1, round(img.shape[1] / 600))
    for i, j in details["paires"]:
        x1, y1, x2, y2 = details["gardees"][i, :4].astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), ep)
    for e in details["fp"]:
        x1, y1, x2, y2 = map(int, e["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), ep + 1)
        cv2.putText(img, f'{e["conf"]:.2f}', (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, ep * 0.4, (0, 0, 255), ep)
    for e in details["fn"]:
        x1, y1, x2, y2 = map(int, e["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), ep + 1)
    if img.shape[1] > largeur_sortie:
        h = round(img.shape[0] * largeur_sortie / img.shape[1])
        img = cv2.resize(img, (largeur_sortie, h), interpolation=cv2.INTER_AREA)
    return img


def pires_images(stats, n=20):
    """Les n images avec le plus d'erreurs (fp + fn), puis la plus grosse erreur de comptage."""
    return sorted(stats, key=lambda s: (-(s["fp"] + s["fn"]), -abs(s["erreur_signee"])))[:n]
