"""T10 - Inference par tuiles de 640 px + NMS globale.

Principe : on decoupe l'image en tuiles qui se chevauchent, on lance le modele
sur chaque tuile, on remet les boites dans le repere de l'image entiere, puis
une NMS supprime les doublons dans les zones de chevauchement.

Convention : une detection = (x1, y1, x2, y2, conf), en pixels.
Le module n'a besoin que de numpy ; le modele est passe sous forme d'une
fonction `predict_fn(tuile) -> array (n, 5)` (voir predict_yolo).
"""
import numpy as np

VIDE = np.zeros((0, 5), dtype=float)


# --------------------------------------------------------------------------
# Decoupage
# --------------------------------------------------------------------------
def _positions(longueur, taille, pas):
    """Positions de depart des tuiles sur un axe ; la derniere touche le bord."""
    if longueur <= taille:
        return [0]
    positions = list(range(0, longueur - taille + 1, pas))
    if positions[-1] + taille < longueur:
        positions.append(longueur - taille)
    return positions


def tuiles(hauteur, largeur, taille=640, chevauchement=0.2):
    """Liste des tuiles (x0, y0, x1, y1) qui couvrent toute l'image."""
    if not 0 <= chevauchement < 1:
        raise ValueError("chevauchement doit etre dans [0, 1[")
    pas = max(1, int(taille * (1 - chevauchement)))
    return [(x, y, min(x + taille, largeur), min(y + taille, hauteur))
            for y in _positions(hauteur, taille, pas)
            for x in _positions(largeur, taille, pas)]


# --------------------------------------------------------------------------
# IoU, NMS, appariement
# --------------------------------------------------------------------------
def iou(a, b):
    """IoU entre une boite a (4,) et un tableau de boites b (n, 4)."""
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aire_a = (a[2] - a[0]) * (a[3] - a[1])
    aire_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aire_a + aire_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms(dets, iou_seuil=0.5):
    """NMS : garde la meilleure boite parmi celles qui se recouvrent."""
    dets = np.asarray(dets, dtype=float).reshape(-1, 5)
    if len(dets) == 0:
        return VIDE.copy()
    ordre = np.argsort(-dets[:, 4])
    gardees = []
    while len(ordre) > 0:
        i = ordre[0]
        gardees.append(i)
        if len(ordre) == 1:
            break
        reste = ordre[1:]
        ordre = reste[iou(dets[i, :4], dets[reste, :4]) <= iou_seuil]
    return dets[gardees]


def apparier(preds, gts, iou_seuil=0.5):
    """Appariement glouton par confiance decroissante.

    preds : (n, 5) x1,y1,x2,y2,conf   |   gts : (m, 4) x1,y1,x2,y2
    Retourne (vrais positifs, faux positifs, faux negatifs).
    """
    preds = np.asarray(preds, dtype=float).reshape(-1, 5)
    gts = np.asarray(gts, dtype=float).reshape(-1, 4)
    pris = np.zeros(len(gts), dtype=bool)
    tp = 0
    for p in preds[np.argsort(-preds[:, 4])]:
        if len(gts) == 0:
            break
        scores = iou(p[:4], gts)
        scores[pris] = -1
        j = int(np.argmax(scores))
        if scores[j] >= iou_seuil:
            pris[j] = True
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


# --------------------------------------------------------------------------
# Inference par tuiles
# --------------------------------------------------------------------------
def detecter_par_tuiles(image, predict_fn, taille=640, chevauchement=0.2,
                        iou_nms=0.5):
    """Detections (n, 5) dans le repere de l'image entiere.

    image      : tableau numpy (hauteur, largeur, ...)
    predict_fn : fonction tuile -> (n, 5) dans le repere de la tuile
    """
    hauteur, largeur = image.shape[:2]
    toutes = []
    for x0, y0, x1, y1 in tuiles(hauteur, largeur, taille, chevauchement):
        d = np.asarray(predict_fn(image[y0:y1, x0:x1]), dtype=float).reshape(-1, 5)
        if len(d):
            d = d.copy()
            d[:, [0, 2]] += x0
            d[:, [1, 3]] += y0
            toutes.append(d)
    if not toutes:
        return VIDE.copy()
    return nms(np.vstack(toutes), iou_nms)


def predict_yolo(model, conf=0.25, imgsz=640):
    """Adapte un modele Ultralytics en predict_fn."""
    def predict(tuile):
        boites = model.predict(tuile, imgsz=imgsz, conf=conf, verbose=False)[0].boxes
        if len(boites) == 0:
            return VIDE.copy()
        return np.hstack([boites.xyxy.cpu().numpy(),
                          boites.conf.cpu().numpy()[:, None]])
    return predict


def vers_boxes_json(dets):
    """(n, 5) -> format T06 : [{"bbox": [x_c, y_c, w, h], "confidence": c}]."""
    return [{"bbox": [float((x1 + x2) / 2), float((y1 + y2) / 2),
                      float(x2 - x1), float(y2 - y1)],
             "confidence": float(c)} for x1, y1, x2, y2, c in dets]
