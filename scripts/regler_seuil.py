"""T15 - Regle le seuil de confiance du modele retenu (yolov8s).

1) Balayage sur VAL (on choisit le seuil ici) :
    python -m scripts.regler_seuil --weights models/yolov8s_retenu.pt ^
        --data "C:/chemin/zn_v8_processed" --split val ^
        --sortie reports/T15_seuil_val.json
2) Mesure finale sur TEST, UNE seule fois, avec le seuil choisi :
    python -m scripts.regler_seuil --weights models/yolov8s_retenu.pt ^
        --data "C:/chemin/zn_v8_processed" --split test --seuil 0.30 ^
        --sortie reports/T15_seuil_test.json
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

from src.detection.seuil import (choisir_seuil, courbe, lire_verite_terrain,
                                 metriques_au_seuil)
from src.detection.tiling import predict_yolo


def charger_predictions(model, data, split):
    """Predictions avec un seuil tres bas (une seule fois) + verite terrain."""
    predict = predict_yolo(model, conf=0.001)
    paires = []
    for chemin in sorted(glob.glob(os.path.join(data, "images", split, "*"))):
        img = cv2.imread(chemin)
        if img is None:
            continue
        h, w = img.shape[:2]
        label = os.path.join(data, "labels", split,
                             os.path.splitext(os.path.basename(chemin))[0] + ".txt")
        paires.append((predict(img), lire_verite_terrain(label, w, h)))
    return paires


def tracer(resultats, chemin):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib absent : courbe non tracee")
        return
    s = [r["seuil"] for r in resultats]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(s, [r["precision"] for r in resultats], label="precision")
    ax[0].plot(s, [r["rappel"] for r in resultats], label="rappel")
    ax[0].plot(s, [r["f1"] for r in resultats], label="F1")
    ax[0].set_xlabel("seuil de confiance"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(s, [r["erreur_moyenne_comptage"] for r in resultats], color="tab:red")
    ax[1].set_xlabel("seuil de confiance")
    ax[1].set_ylabel("erreur moyenne de comptage (par image)"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    fig.savefig(chemin, dpi=120)
    print("Courbe :", chemin)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--seuil", type=float, default=None,
                   help="si donne : mesure ce seul seuil (a utiliser sur test)")
    p.add_argument("--sortie", default=None)
    p.add_argument("--courbe", default=None, help="chemin du PNG (optionnel)")
    args = p.parse_args()

    paires = charger_predictions(YOLO(args.weights), args.data, args.split)
    if not paires:
        raise SystemExit(f"Aucune image dans {args.data}/images/{args.split}")
    print(len(paires), "images,", sum(len(g) for _, g in paires), "bacilles annotes")

    if args.seuil is not None:
        r = metriques_au_seuil(paires, args.seuil)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
        sortie = {"split": args.split, "resultat": r}
    else:
        seuils = np.round(np.arange(0.05, 0.951, 0.05), 2)
        resultats = courbe(paires, seuils)
        print(f"{'seuil':>6} {'prec':>6} {'rappel':>7} {'F1':>6} {'err.compt':>10} {'biais':>7}")
        for r in resultats:
            print(f"{r['seuil']:6.2f} {r['precision']:6.3f} {r['rappel']:7.3f} "
                  f"{r['f1']:6.3f} {r['erreur_moyenne_comptage']:10.2f} {r['biais_moyen']:7.2f}")
        choix = choisir_seuil(resultats)
        print("\nMeilleur seuil pour le COMPTAGE :", choix["comptage"]["seuil"],
              "| meilleur seuil pour le F1 :", choix["f1"]["seuil"])
        sortie = {"split": args.split, "courbe": resultats, "choix": choix}
        if args.courbe:
            tracer(resultats, args.courbe)

    if args.sortie:
        os.makedirs(os.path.dirname(args.sortie) or ".", exist_ok=True)
        json.dump(sortie, open(args.sortie, "w"), indent=2)
        print("Ecrit :", args.sortie)


if __name__ == "__main__":
    main()