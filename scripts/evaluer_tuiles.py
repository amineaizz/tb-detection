"""T10 - Compare l'inference directe et l'inference par tuiles sur un split.

Usage (depuis la racine du depot) :
    python -m scripts.evaluer_tuiles --weights models/yolov8n_augment.pt ^
        --data C:/chemin/zn_v8_processed --split test
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

from src.detection.tiling import apparier, detecter_par_tuiles, predict_yolo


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
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, help="dossier avec images/ et labels/")
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--sortie", default="reports/T10_comparaison.json")
    args = p.parse_args()

    model = YOLO(args.weights)
    predict = predict_yolo(model, conf=args.conf)
    images = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    print(len(images), "images")

    totaux = {"direct": [0, 0, 0], "tuiles": [0, 0, 0]}
    erreurs_comptage = {"direct": [], "tuiles": []}
    tailles = []
    for chemin in images:
        img = cv2.imread(chemin)
        if img is None:
            continue
        h, w = img.shape[:2]
        tailles.append((w, h))
        label = os.path.join(args.data, "labels", args.split,
                             os.path.splitext(os.path.basename(chemin))[0] + ".txt")
        gts = lire_verite_terrain(label, w, h)

        # Inference directe : Ultralytics redimensionne l'image entiere a 640
        preds = {"direct": predict(img),
                 "tuiles": detecter_par_tuiles(img, predict, 640, args.overlap)}
        for nom, d in preds.items():
            tp, fp, fn = apparier(d, gts)
            for i, v in enumerate((tp, fp, fn)):
                totaux[nom][i] += v
            erreurs_comptage[nom].append(abs(len(d) - len(gts)))

    tailles = np.array(tailles)
    print("Taille des images (largeur x hauteur) : min", tailles.min(axis=0),
          "max", tailles.max(axis=0))

    resultats = {}
    for nom, (tp, fp, fn) in totaux.items():
        resultats[nom] = {
            "precision": tp / max(tp + fp, 1),
            "rappel": tp / max(tp + fn, 1),
            "erreur_moyenne_comptage": float(np.mean(erreurs_comptage[nom])),
            "tp": tp, "fp": fp, "fn": fn,
        }
        print(nom, {k: round(v, 3) if isinstance(v, float) else v
                    for k, v in resultats[nom].items()})

    os.makedirs(os.path.dirname(args.sortie), exist_ok=True)
    json.dump({"conf": args.conf, "overlap": args.overlap, "split": args.split,
               "resultats": resultats}, open(args.sortie, "w"), indent=2)
    print("Ecrit :", args.sortie)


if __name__ == "__main__":
    main()
