"""T21 - Évaluation par fond et par caméra, et accord de grade sur les lames simulées.

Deux questions :
1. Le détecteur marche-t-il aussi bien sur tous les fonds et les deux caméras ?
   On calcule précision, rappel, F1 et erreur de comptage (IoU 0,5, seuil 0,35
   comme T15) pour chaque couleur de fond et chaque caméra du split test.
2. Le pipeline complet retrouve-t-il le bon grade ? On rejoue les 60 lames
   simulées de T17 (data/lames_simulees/lames_test.json) avec le contrôle
   qualité, la détection et rapport_lame(), puis on compare au grade de référence.

Le modèle ne tourne qu'une fois : ses détections (seuil très bas, comme T15) et
le résultat du contrôle qualité sont gardés dans un fichier cache. Les calculs
suivants repartent de ce cache, sans le modèle.

Utilisation, depuis la racine du dépôt :
    python -m scripts.evaluer_t21
    python -m scripts.evaluer_t21 --recalculer      (relance le modèle)
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.comptage_grade import rapport_image, rapport_lame  # noqa: E402
from src.detection.seuil import lire_verite_terrain, metriques_au_seuil  # noqa: E402
from src.detection.tiling import predict_yolo, vers_boxes_json  # noqa: E402
from src.pipeline.pipeline import SEUIL_CONFIANCE  # noqa: E402
from src.quality.controle import controler_image, lire_image  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def predire(poids, dossier_images):
    """Passe le modèle et le contrôle qualité sur toutes les images du dossier."""
    from ultralytics import YOLO  # import ici : le reste du script s'en passe

    predict = predict_yolo(YOLO(str(poids)), conf=0.001)
    resultats = {}
    chemins = sorted(p for p in Path(dossier_images).iterdir() if p.suffix.lower() in EXTENSIONS)
    for i, chemin in enumerate(chemins, 1):
        image = lire_image(chemin)
        controle = controler_image(chemin)
        hauteur, largeur = image.shape[:2]
        dets = np.asarray(predict(image), dtype=float).reshape(-1, 5)
        resultats[chemin.stem] = {
            "fichier": chemin.name,
            "largeur": largeur,
            "hauteur": hauteur,
            "exploitable": controle["exploitable"],
            "alerts": controle["alerts"],
            "dets": [[round(v, 3) for v in d] for d in dets.tolist()],
        }
        if i % 25 == 0:
            print(f"  {i}/{len(chemins)} images")
    return resultats


def lire_metadata(chemin):
    """Couleur de fond et caméra de chaque image, indexées par nom sans extension."""
    infos = {}
    with open(chemin, encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            infos[Path(ligne["Image_ID"]).stem] = {
                "fond": ligne["Background_Color"],
                "camera": ligne["Camera_System"],
            }
    return infos


def metriques_par_groupe(images, seuil=SEUIL_CONFIANCE):
    """Métriques de détection pour chaque fond, chaque caméra et pour l'ensemble.

    images : liste de dicts avec fond, camera, exploitable, dets (n, 5), gts (m, 4).
    On évalue le détecteur sur toutes les images, même celles que le contrôle
    qualité rejette : on compte ces rejets à part.
    """
    groupes = defaultdict(list)
    for img in images:
        groupes[("tous", "tous")].append(img)
        groupes[("fond", img["fond"])].append(img)
        groupes[("camera", img["camera"])].append(img)

    lignes = []
    for (critere, valeur), membres in groupes.items():
        paires = [(m["dets"], m["gts"]) for m in membres]
        r = metriques_au_seuil(paires, seuil)
        lignes.append({
            "critere": critere,
            "valeur": valeur,
            "images": len(membres),
            "rejetees_qc": sum(not m["exploitable"] for m in membres),
            "bacilles": sum(len(m["gts"]) for m in membres),
            "precision": round(r["precision"], 3),
            "rappel": round(r["rappel"], 3),
            "f1": round(r["f1"], 3),
            "erreur_comptage": round(r["erreur_moyenne_comptage"], 2),
            "biais_comptage": round(r["biais_moyen"], 2),
        })
    ordre = {"tous": 0, "fond": 1, "camera": 2}
    return sorted(lignes, key=lambda l: (ordre[l["critere"]], -l["images"]))


def rapports_images(cache, seuil=SEUIL_CONFIANCE):
    """Rapport T06 de chaque image, comme le produirait le pipeline (T20)."""
    rapports = {}
    for stem, r in cache.items():
        if not r["exploitable"]:
            rapports[stem] = rapport_image(stem, [], exploitable=False, alerts=r["alerts"])
        else:
            boites = vers_boxes_json(np.asarray(r["dets"], dtype=float).reshape(-1, 5))
            rapports[stem] = rapport_image(stem, boites, exploitable=True,
                                           alerts=r["alerts"], seuil=seuil)
    return rapports


def accord_grades(lames, rapports):
    """Compare le grade du pipeline au grade de référence, lame par lame."""
    details = []
    for lame in lames:
        predit = rapport_lame(lame["lame"], [rapports[i] for i in lame["images"]])
        details.append({
            "lame": lame["lame"],
            "type": lame["type"],
            "champs": lame["nb_champs"],
            "champs_exploitables": predit["fields"],
            "baar_reference": lame["total_baar"],
            "baar_predits": predit["total_baar"],
            "grade_reference": lame["grade_reference"],
            "grade_predit": predit["grade"],
            "accord": predit["grade"] == lame["grade_reference"],
            "alerts": predit["alerts"],
        })

    par_type = {}
    for nom_type in sorted({d["type"] for d in details}):
        lot = [d for d in details if d["type"] == nom_type]
        par_type[nom_type] = {
            "lames": len(lot),
            "accord": sum(d["accord"] for d in lot),
            "ecart_baar_relatif": round(float(np.mean(
                [(d["baar_predits"] - d["baar_reference"]) / max(d["baar_reference"], 1)
                 for d in lot])), 3),
        }
    confusion = Counter((d["grade_reference"], d["grade_predit"]) for d in details)
    return {
        "lames": len(details),
        "accord": sum(d["accord"] for d in details),
        "par_type": par_type,
        "confusion": [{"reference": ref, "predit": pred, "lames": n}
                      for (ref, pred), n in sorted(confusion.items(), key=str)],
        "details": details,
    }


def afficher(groupes, grades):
    print(f"\nDétection par fond et par caméra (IoU 0,5, seuil {SEUIL_CONFIANCE})")
    print(f"{'critère':8} {'valeur':12} {'img':>4} {'rej.':>4} {'bac.':>5} "
          f"{'préc.':>6} {'rappel':>6} {'F1':>6} {'err.':>5} {'biais':>6}")
    for g in groupes:
        print(f"{g['critere']:8} {g['valeur']:12} {g['images']:4d} {g['rejetees_qc']:4d} "
              f"{g['bacilles']:5d} {g['precision']:6.3f} {g['rappel']:6.3f} {g['f1']:6.3f} "
              f"{g['erreur_comptage']:5.2f} {g['biais_comptage']:6.2f}")

    print(f"\nAccord de grade : {grades['accord']}/{grades['lames']} lames")
    for nom_type, r in grades["par_type"].items():
        print(f"  {nom_type:6} {r['accord']}/{r['lames']}  "
              f"(écart moyen sur le total de BAAR : {r['ecart_baar_relatif']:+.1%})")
    print("Référence -> prédit :")
    for c in grades["confusion"]:
        print(f"  {c['reference']:>7} -> {str(c['predit']):7} {c['lames']} lames")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=Path("models/yolov8s_retenu.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--lames", type=Path, default=Path("data/lames_simulees/lames_test.json"))
    parser.add_argument("--cache", type=Path, default=Path("reports/T21_predictions_test.json"))
    parser.add_argument("--sortie", type=Path, default=Path("reports/T21_evaluation.json"))
    parser.add_argument("--recalculer", action="store_true", help="relance le modèle même si le cache existe")
    args = parser.parse_args()

    if args.recalculer or not args.cache.exists():
        if not args.weights.exists():
            sys.exit(f"Poids introuvables : {args.weights} (dvc pull {args.weights}.dvc)")
        print("Détection sur le split", args.split, "...")
        cache = predire(args.weights, args.data / "images" / args.split)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(cache), encoding="utf-8")
        print("Cache :", args.cache)
    else:
        cache = json.loads(args.cache.read_text(encoding="utf-8"))
        print("Cache relu :", args.cache, f"({len(cache)} images)")

    metadata = lire_metadata(args.data / "metadata.csv")
    images = []
    for stem, r in cache.items():
        label = args.data / "labels" / args.split / f"{stem}.txt"
        images.append({
            **metadata[stem],
            "exploitable": r["exploitable"],
            "dets": np.asarray(r["dets"], dtype=float).reshape(-1, 5),
            "gts": lire_verite_terrain(str(label), r["largeur"], r["hauteur"]),
        })
    groupes = metriques_par_groupe(images)

    lames = json.loads(args.lames.read_text(encoding="utf-8"))["lames"]
    grades = accord_grades(lames, rapports_images(cache))

    afficher(groupes, grades)

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    resultat = {"split": args.split, "seuil": SEUIL_CONFIANCE, "iou": 0.5,
                "par_fond_camera": groupes, "grades": grades}
    args.sortie.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.sortie.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(groupes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(groupes)
    print("\nRésultats :", args.sortie, "et", args.sortie.with_suffix(".csv"))


if __name__ == "__main__":
    main()
