"""T08 - Baseline classique : seuillage HSV pour detecter les BAAR.

Principe : masque des pixels de la couleur des bacilles (violet sur ces images),
nettoyage morphologique, composantes connectees, filtre sur la taille.

Sortie : tableau (n, 5) x1, y1, x2, y2, score en pixels de l'image d'origine,
meme format que src/detection/tiling.py (donc compatible avec `apparier`).
Le score est le taux de remplissage de la boite (0 a 1), il sert seulement a
ordonner les detections.

Les valeurs par defaut de BAS / HAUT sont des points de depart : calibre-les
avec scripts/calibrer_hsv.py. Echelle OpenCV : H dans [0, 179], S et V dans [0, 255].
"""
import cv2
import numpy as np

BAS_DEFAUT = (120, 40, 20)
HAUT_DEFAUT = (165, 255, 200)


def detecter_hsv(image_bgr, bas=BAS_DEFAUT, haut=HAUT_DEFAUT,
                 aire_min=30, aire_max=2000, noyau=3, largeur_ref=640):
    """Detecte les bacilles par seuillage HSV.

    L'image est ramenee a `largeur_ref` pixels de large (comme pour YOLO a
    640 px) : aire_min et aire_max sont donc exprimees a cette echelle.
    """
    h0, w0 = image_bgr.shape[:2]
    echelle = w0 / largeur_ref
    img = image_bgr
    if w0 != largeur_ref:
        img = cv2.resize(image_bgr, (largeur_ref, max(1, round(h0 / echelle))))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masque = cv2.inRange(hsv, np.array(bas, dtype=np.uint8),
                         np.array(haut, dtype=np.uint8))
    if noyau > 1:
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN,
                                  np.ones((noyau, noyau), np.uint8))

    n, _, stats, _ = cv2.connectedComponentsWithStats(masque, connectivity=8)
    dets = []
    for i in range(1, n):                       # 0 = fond
        x, y, w, h, aire = stats[i]
        if aire_min <= aire <= aire_max:
            dets.append([x, y, x + w, y + h, aire / (w * h)])

    dets = np.array(dets, dtype=float).reshape(-1, 5)
    dets[:, :4] *= echelle                      # retour a l'image d'origine
    return dets
