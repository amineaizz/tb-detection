"""T22 - Analyse d'erreurs du pipeline sur un split : causes, pires images, figures.

Usage (depuis la racine du depot) :
    python -m scripts.analyse_erreurs --weights models/yolov8s_retenu.pt ^
        --data "C:/chemin/zn_v8_processed" --split test
Ecrit : reports/T22_resume.json, reports/T22_erreurs.csv (20 pires images, colonne
"commentaire" a remplir a la main) et reports/figures/erreurs/*.jpg.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

from src.detection.erreurs import (CAUSES_FN, CAUSES_FP, classer_erreurs,
                                   dessiner_erreurs, pires_images)
from src.detection.seuil import lire_verite_terrain
from src.detection.tiling import predict_yolo

SEUIL = 0.35      # T15


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--seuil", type=float, default=SEUIL)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--rapports", default="reports")
    args = p.parse_args()

    predict = predict_yolo(YOLO(args.weights), conf=0.001)
    chemins = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    if not chemins:
        raise SystemExit(f"Aucune image dans {args.data}/images/{args.split}")

    stats, details_par_image = [], {}
    cause_fp, cause_fn = Counter(), Counter()
    conf_tp, conf_fp, aire_tp, aire_fn = [], [], [], []
    for chemin in chemins:
        img = cv2.imread(chemin)
        if img is None:
            continue
        h, w = img.shape[:2]
        nom = os.path.basename(chemin)
        label = os.path.join(args.data, "labels", args.split,
                             os.path.splitext(nom)[0] + ".txt")
        gts = lire_verite_terrain(label, w, h)
        d = classer_erreurs(predict(img), gts, args.seuil)

        for e in d["fp"]:
            cause_fp[e["cause"]] += 1
            conf_fp.append(e["conf"])
        for e in d["fn"]:
            cause_fn[e["cause"]] += 1
            aire_fn.append((e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1]))
        for i, j in d["paires"]:
            conf_tp.append(float(d["gardees"][i, 4]))
            aire_tp.append((gts[j][2] - gts[j][0]) * (gts[j][3] - gts[j][1]))

        s = {"image": nom, "taille": f"{w}x{h}", "n_gt": len(gts),
             "n_pred": len(d["gardees"]), "tp": len(d["paires"]),
             "fp": len(d["fp"]), "fn": len(d["fn"]),
             "erreur_signee": len(d["gardees"]) - len(gts)}
        for c in CAUSES_FP:
            s[f"fp_{c}"] = sum(e["cause"] == c for e in d["fp"])
        for c in CAUSES_FN:
            s[f"fn_{c}"] = sum(e["cause"] == c for e in d["fn"])
        stats.append(s)
        details_par_image[nom] = (img, d, gts)

    # --- resume global -----------------------------------------------------
    n_fp, n_fn = sum(cause_fp.values()), sum(cause_fn.values())
    print(f"{len(stats)} images | {sum(s['tp'] for s in stats)} tp, {n_fp} fp, {n_fn} fn")
    print("\nFaux positifs par cause :")
    for c in CAUSES_FP:
        print(f"  {c:13s} {cause_fp[c]:5d}  ({100 * cause_fp[c] / max(n_fp, 1):.0f} %)")
    print("Faux negatifs par cause :")
    for c in CAUSES_FN:
        print(f"  {c:13s} {cause_fn[c]:5d}  ({100 * cause_fn[c] / max(n_fn, 1):.0f} %)")
    print(f"\nConfiance mediane : vrais positifs {np.median(conf_tp):.2f}, "
          f"faux positifs {np.median(conf_fp):.2f}; "
          f"faux positifs a confiance >= 0,6 : {sum(c >= 0.6 for c in conf_fp)}")
    print(f"Aire mediane des boites (px) : bacilles trouves {np.median(aire_tp):.0f}, "
          f"bacilles manques {np.median(aire_fn):.0f}")
    par_taille = {}
    for s in stats:
        par_taille.setdefault(s["taille"], []).append(s["fp"] + s["fn"])
    print("\nErreurs moyennes par image selon la taille :")
    for t, v in sorted(par_taille.items(), key=lambda kv: -len(kv[1]))[:4]:
        print(f"  {t:10s} {len(v):4d} images  {np.mean(v):.1f} erreurs/image")

    # --- pires images : CSV + figures ------------------------------------------
    pires = pires_images(stats, args.n)
    dossier_fig = os.path.join(args.rapports, "figures", "erreurs")
    os.makedirs(dossier_fig, exist_ok=True)
    for s in pires:
        img, d, gts = details_par_image[s["image"]]
        cv2.imwrite(os.path.join(dossier_fig, s["image"].rsplit(".", 1)[0] + "_erreurs.jpg"),
                    dessiner_erreurs(img, d, gts), [cv2.IMWRITE_JPEG_QUALITY, 85])

    colonnes = list(pires[0].keys()) + ["cause_principale", "commentaire"]
    with open(os.path.join(args.rapports, "T22_erreurs.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=colonnes)
        w.writeheader()
        for s in pires:
            causes = {k: v for k, v in s.items()
                      if (k.startswith("fp_") or k.startswith("fn_")) and v}
            s = dict(s, cause_principale=max(causes, key=causes.get) if causes else "",
                     commentaire="")
            w.writerow(s)

    json.dump({"split": args.split, "seuil": args.seuil, "images": len(stats),
               "faux_positifs": dict(cause_fp), "faux_negatifs": dict(cause_fn),
               "confiance_mediane_tp": float(np.median(conf_tp)),
               "confiance_mediane_fp": float(np.median(conf_fp))},
              open(os.path.join(args.rapports, "T22_resume.json"), "w"), indent=2)
    print(f"\nFigures : {dossier_fig} ({len(pires)} images)")
    print(f"CSV : {args.rapports}/T22_erreurs.csv  (remplis la colonne 'commentaire')")


if __name__ == "__main__":
    main()
