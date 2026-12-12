"""T08 - Cherche de bons parametres HSV par une petite recherche en grille, sur VAL.

Usage :
    python -m scripts.chercher_hsv --data "C:/chemin/zn_v8_processed"

Teste quelques plages de couleur et affiche les meilleures (score F1 a IoU 0.3).
Ne regle que sur `val` : ne jamais utiliser `test` pour choisir les parametres.
"""
import argparse
import glob
import itertools
import os

import cv2
import numpy as np

from scripts.calibrer_hsv import lire_verite_terrain
from src.detection.baseline_hsv import detecter_hsv
from src.detection.tiling import apparier

LARGEUR = 640


def charger(data, split):
    """Images ramenees a 640 px de large + verite terrain dans le meme repere."""
    paires = []
    for chemin in sorted(glob.glob(os.path.join(data, "images", split, "*"))):
        img = cv2.imread(chemin)
        if img is None:
            continue
        h, w = img.shape[:2]
        label = os.path.join(data, "labels", split,
                             os.path.splitext(os.path.basename(chemin))[0] + ".txt")
        gts = lire_verite_terrain(label, w, h)
        echelle = LARGEUR / w
        petite = cv2.resize(img, (LARGEUR, max(1, round(h * echelle))))
        paires.append((petite, gts * echelle))
    return paires


def evaluer(paires, bas, haut, aire_min, aire_max, noyau):
    cumul = {0.5: np.zeros(3), 0.3: np.zeros(3)}
    for img, gts in paires:
        dets = detecter_hsv(img, bas, haut, aire_min, aire_max, noyau,
                            largeur_ref=LARGEUR)
        for iou_seuil in cumul:
            cumul[iou_seuil] += apparier(dets, gts, iou_seuil)
    sortie = {}
    for iou_seuil, (tp, fp, fn) in cumul.items():
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        sortie[iou_seuil] = {"precision": p, "rappel": r,
                             "f1": 2 * p * r / max(p + r, 1e-9)}
    return sortie


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--split", default="val")
    a.add_argument("--h-bas", type=int, nargs="+", default=[100, 110, 120, 130])
    a.add_argument("--h-haut", type=int, nargs="+", default=[150, 160, 170])
    a.add_argument("--s-bas", type=int, nargs="+", default=[30, 50, 70, 90])
    a.add_argument("--v-haut", type=int, nargs="+", default=[200, 230, 255])
    a.add_argument("--aire-min", type=int, default=30)
    a.add_argument("--aire-max", type=int, default=2000)
    a.add_argument("--noyau", type=int, default=3)
    args = a.parse_args()

    paires = charger(args.data, args.split)
    if not paires:
        raise SystemExit(f"Aucune image dans {args.data}/images/{args.split}")
    print(len(paires), "images chargees")

    resultats = []
    combos = list(itertools.product(args.h_bas, args.h_haut, args.s_bas, args.v_haut))
    for i, (hb, hh, sb, vh) in enumerate(combos, 1):
        if hb >= hh:
            continue
        bas, haut = (hb, sb, 20), (hh, 255, vh)
        r = evaluer(paires, bas, haut, args.aire_min, args.aire_max, args.noyau)
        resultats.append((r[0.3]["f1"], bas, haut, r))
        if i % 20 == 0:
            print(f"  {i}/{len(combos)} combinaisons testees")

    resultats.sort(key=lambda t: -t[0])
    print("\nMeilleures combinaisons (tri par F1 a IoU 0.3) :")
    for f1, bas, haut, r in resultats[:5]:
        print(f'  bas={bas} haut={haut} | IoU0.3 : P={r[0.3]["precision"]:.2f} '
              f'R={r[0.3]["rappel"]:.2f} F1={f1:.2f} | IoU0.5 : '
              f'P={r[0.5]["precision"]:.2f} R={r[0.5]["rappel"]:.2f}')
    _, bas, haut, _ = resultats[0]
    print("\nCommande pour la mesure finale (a lancer UNE fois sur test) :")
    print(f'python -m scripts.evaluer_hsv --data "{args.data}" --split test '
          f'--bas "{bas[0]},{bas[1]},{bas[2]}" --haut "{haut[0]},{haut[1]},{haut[2]}" '
          f'--aire-min {args.aire_min} --aire-max {args.aire_max} --noyau {args.noyau} '
          f'--sortie reports/T08_hsv.json')


if __name__ == "__main__":
    main()
