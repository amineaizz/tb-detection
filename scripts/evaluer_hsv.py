"""T08 - Evalue la baseline HSV sur un split (precision, rappel, comptage).

Usage :
    python -m scripts.evaluer_hsv --data "C:/chemin/zn_v8_processed" --split val ^
        --bas "120,40,20" --haut "165,255,200"
Regle les parametres sur `val`, puis lance UNE fois sur `test`.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from scripts.calibrer_hsv import lire_verite_terrain
from src.detection.baseline_hsv import BAS_DEFAUT, HAUT_DEFAUT, detecter_hsv
from src.detection.tiling import apparier


def triplet(texte):
    return tuple(int(v) for v in texte.split(","))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--bas", type=triplet, default=BAS_DEFAUT)
    p.add_argument("--haut", type=triplet, default=HAUT_DEFAUT)
    p.add_argument("--aire-min", type=int, default=30)
    p.add_argument("--aire-max", type=int, default=2000)
    p.add_argument("--noyau", type=int, default=3)
    p.add_argument("--sortie", default=None)
    args = p.parse_args()

    images = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    if not images:
        raise SystemExit(f"Aucune image dans {args.data}/images/{args.split}")

    totaux = {0.5: [0, 0, 0], 0.3: [0, 0, 0]}
    erreurs = []
    for chemin in images:
        img = cv2.imread(chemin)
        if img is None:
            continue
        h, w = img.shape[:2]
        label = os.path.join(args.data, "labels", args.split,
                             os.path.splitext(os.path.basename(chemin))[0] + ".txt")
        gts = lire_verite_terrain(label, w, h)
        dets = detecter_hsv(img, args.bas, args.haut, args.aire_min,
                            args.aire_max, args.noyau)
        for seuil_iou, cumul in totaux.items():
            for i, v in enumerate(apparier(dets, gts, seuil_iou)):
                cumul[i] += v
        erreurs.append(abs(len(dets) - len(gts)))

    resultats = {}
    for seuil_iou, (tp, fp, fn) in totaux.items():
        resultats[f"iou_{seuil_iou}"] = {
            "precision": tp / max(tp + fp, 1), "rappel": tp / max(tp + fn, 1),
            "tp": tp, "fp": fp, "fn": fn}
        print(f"IoU >= {seuil_iou} :", {k: round(v, 3) if isinstance(v, float) else v
                                        for k, v in resultats[f"iou_{seuil_iou}"].items()})
    print("Erreur moyenne de comptage :", round(float(np.mean(erreurs)), 2))
    print("Pour comparer avec YOLO (T10), regarde la ligne IoU >= 0.5.")

    if args.sortie:
        os.makedirs(os.path.dirname(args.sortie) or ".", exist_ok=True)
        json.dump({"split": args.split, "bas": args.bas, "haut": args.haut,
                   "aire_min": args.aire_min, "aire_max": args.aire_max,
                   "noyau": args.noyau, "resultats": resultats,
                   "erreur_moyenne_comptage": float(np.mean(erreurs))},
                  open(args.sortie, "w"), indent=2)
        print("Ecrit :", args.sortie)


if __name__ == "__main__":
    main()
