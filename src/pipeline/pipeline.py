"""T20 - Pipeline complet : controle qualite -> detection -> comptage -> grade OMS.

Assemble les briques des autres taches :
  - T09 : src/quality/controle.py        controler_image()
  - T10 : src/detection/tiling.py        predict_yolo(), vers_boxes_json()
  - T15 : seuil de confiance 0,35, modele yolov8s_retenu.pt, inference directe a 640 px
  - T16 : src/comptage_grade.py          rapport_image(), rapport_lame()
Les rapports suivent docs/format_json.md (T06).

Usage en ligne de commande (depuis la racine du depot) :
    python -m src.pipeline.pipeline --weights models/yolov8s_retenu.pt --image img.jpg
    python -m src.pipeline.pipeline --weights models/yolov8s_retenu.pt ^
        --dossier chemin/vers/images_de_la_lame --lame lame01 --sortie reports/lame01.json
"""
import argparse
import glob
import json
import os

import cv2

from src.comptage_grade import rapport_image, rapport_lame
from src.detection.tiling import predict_yolo, vers_boxes_json
from src.quality.controle import controler_image

SEUIL_CONFIANCE = 0.35        # T15 : choisi sur val, mesure sur test
EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def _lire(resultat, cle, defaut=None):
    """Lit un champ d'un dict ou d'un objet (selon ce que renvoie controler_image)."""
    if isinstance(resultat, dict):
        return resultat.get(cle, defaut)
    return getattr(resultat, cle, defaut)


def analyser_image(chemin, predict_fn, seuil=SEUIL_CONFIANCE, controle_fn=controler_image):
    """Rapport JSON d'une image (format T06).

    predict_fn : image BGR -> (n, 5) x1, y1, x2, y2, conf (voir predict_yolo)
    """
    nom = os.path.basename(chemin)
    controle = controle_fn(chemin)
    alertes = list(_lire(controle, "alerts", []) or [])

    if not _lire(controle, "exploitable", False):
        return rapport_image(nom, [], exploitable=False, alerts=alertes)

    image = cv2.imread(chemin)
    if image is None:                         # securite : le controle a laisse passer
        return rapport_image(nom, [], exploitable=False,
                             alerts=alertes + ["image_illisible"])

    boites = vers_boxes_json(predict_fn(image))
    return rapport_image(nom, boites, exploitable=True, alerts=alertes, seuil=seuil)


def lister_images(dossier):
    return sorted(p for p in glob.glob(os.path.join(dossier, "*"))
                  if p.lower().endswith(EXTENSIONS))


def analyser_lame(nom_lame, chemins, predict_fn, seuil=SEUIL_CONFIANCE,
                  controle_fn=controler_image):
    """Retourne (rapport de la lame, rapports par image)."""
    images = [analyser_image(c, predict_fn, seuil, controle_fn) for c in chemins]
    return rapport_lame(nom_lame, images), images


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", help="une seule image")
    p.add_argument("--dossier", help="dossier d'images = une lame")
    p.add_argument("--lame", default="lame")
    p.add_argument("--seuil", type=float, default=SEUIL_CONFIANCE)
    p.add_argument("--sortie", default=None)
    args = p.parse_args()
    if not args.image and not args.dossier:
        raise SystemExit("Donne --image ou --dossier")

    from ultralytics import YOLO              # import tardif : tests sans ultralytics
    # conf=0.001 puis filtre a `seuil` dans rapport_image : memes conditions que T15
    predict = predict_yolo(YOLO(args.weights), conf=0.001)

    if args.image:
        sortie = analyser_image(args.image, predict, args.seuil)
    else:
        chemins = lister_images(args.dossier)
        if not chemins:
            raise SystemExit(f"Aucune image dans {args.dossier}")
        lame, images = analyser_lame(args.lame, chemins, predict, args.seuil)
        sortie = {"lame": lame, "images": images}

    texte = json.dumps(sortie, indent=2, ensure_ascii=False)
    if args.sortie:
        os.makedirs(os.path.dirname(args.sortie) or ".", exist_ok=True)
        open(args.sortie, "w", encoding="utf-8").write(texte)
        print("Ecrit :", args.sortie)
    else:
        print(texte)


if __name__ == "__main__":
    main()
