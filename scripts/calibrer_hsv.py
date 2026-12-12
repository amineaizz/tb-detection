"""T08 - Mesure la couleur HSV des bacilles (et du fond) sur le split train.

Usage :
    python -m scripts.calibrer_hsv --data "C:/chemin/zn_v8_processed"

Affiche les percentiles de H, S, V dans les boites etiquetees (centre de la
boite) et sur le fond, puis propose des valeurs pour --bas et --haut.
"""
import argparse
import glob
import os

import cv2
import numpy as np


def lire_verite_terrain(chemin_label, largeur, hauteur):
    """Etiquettes YOLO normalisees (cls xc yc w h) -> (m, 4) x1,y1,x2,y2 pixels."""
    if not os.path.exists(chemin_label):
        return np.zeros((0, 4))
    boites = []
    for ligne in open(chemin_label).read().strip().splitlines():
        _, xc, yc, w, h = map(float, ligne.split()[:5])
        boites.append([(xc - w / 2) * largeur, (yc - h / 2) * hauteur,
                       (xc + w / 2) * largeur, (yc + h / 2) * hauteur])
    return np.array(boites).reshape(-1, 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--max-images", type=int, default=300)
    args = p.parse_args()

    rng = np.random.default_rng(42)
    bacilles, fond = [], []
    images = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    for chemin in images[:args.max_images]:
        img = cv2.imread(chemin)
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        label = os.path.join(args.data, "labels", args.split,
                             os.path.splitext(os.path.basename(chemin))[0] + ".txt")
        gts = lire_verite_terrain(label, w, h)

        masque_bacille = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2 in gts:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            lw, lh = (x2 - x1) * 0.3, (y2 - y1) * 0.3      # centre : 60 % de la boite
            a, b = int(max(cy - lh, 0)), int(min(cy + lh + 1, h))
            c, d = int(max(cx - lw, 0)), int(min(cx + lw + 1, w))
            if b > a and d > c:
                bacilles.append(hsv[a:b, c:d].reshape(-1, 3))
            masque_bacille[int(max(y1, 0)):int(min(y2, h)),
                           int(max(x1, 0)):int(min(x2, w))] = True

        pixels_fond = hsv[~masque_bacille]
        if len(pixels_fond):
            fond.append(pixels_fond[rng.choice(len(pixels_fond),
                                               min(2000, len(pixels_fond)), replace=False)])

    if not bacilles:
        raise SystemExit("Aucun bacille trouve : verifie --data et --split")
    bacilles, fond = np.vstack(bacilles), np.vstack(fond)

    for nom, px in (("BACILLES", bacilles), ("FOND", fond)):
        print(f"\n{nom} ({len(px)} pixels)")
        for i, canal in enumerate("HSV"):
            q = np.percentile(px[:, i], [5, 25, 50, 75, 95])
            print(f"  {canal} : p5={q[0]:.0f}  p25={q[1]:.0f}  mediane={q[2]:.0f}  "
                  f"p75={q[3]:.0f}  p95={q[4]:.0f}")

    bas = np.percentile(bacilles, 5, axis=0).astype(int)
    haut = np.percentile(bacilles, 95, axis=0).astype(int)
    print("\nPoint de depart propose :")
    print(f'  --bas "{bas[0]},{bas[1]},{bas[2]}" --haut "{haut[0]},{haut[1]},{haut[2]}"')
    print("Compare avec le FOND : si les plages se recouvrent beaucoup, "
          "le seuillage HSV aura beaucoup de faux positifs (c'est attendu).")


if __name__ == "__main__":
    main()
