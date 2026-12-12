"""Construit des lames simulées à partir des champs annotés (T17).

Une lame réelle se lit sur 20, 50 ou 100 champs selon le grade. Le jeu ZN ne
donne que des champs isolés, sans identifiant de lame : on regroupe donc des
images d'un même split pour former des lames, et on calcule leur grade de
référence à partir des annotations, avec grade_oms() de T16.

Trois types de lames :
- 3+    : 20 champs pris parmi les images de plus de 10 BAAR ;
- 2+    : 50 champs pris parmi les images de 1 à 10 BAAR ;
- mixte : 100 champs tirés au hasard, comme une lecture complète.

Limite : les grades négatif, rares et 1+ demandent une centaine de champs
presque vides. Le jeu n'a que 2,9 % d'images sans BAAR, on ne les simule pas.

Une image n'apparaît qu'une fois dans une lame, mais peut servir dans
plusieurs lames : le split test est trop petit pour faire des lames disjointes.

Utilisation, depuis la racine du projet :
    python scripts/lames_simulees.py
    python scripts/lames_simulees.py --split val --par-type 10 --graine 1
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

# Le script se lance depuis la racine, comme python scripts/... : on ajoute
# la racine au chemin pour retrouver src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.comptage_grade import grade_oms  # noqa: E402

TYPES = {
    # type de lame : (nombre de champs, condition sur le nombre de BAAR du champ)
    "3+": (20, lambda n: n > 10),
    "2+": (50, lambda n: 1 <= n <= 10),
    "mixte": (100, lambda n: True),
}


def compter_baar(dossier_labels):
    """Nombre de BAAR annotés par image, d'après les fichiers YOLO du dossier."""
    comptes = {}
    for label in sorted(Path(dossier_labels).glob("*.txt")):
        lignes = [l for l in label.read_text().splitlines() if l.strip()]
        comptes[label.stem] = len(lignes)
    return comptes


def construire_lames(comptes, par_type=20, graine=0, types=TYPES):
    """Renvoie la liste des lames simulées, chacune avec son grade de référence."""
    rng = random.Random(graine)
    lames = []
    for nom_type, (nb_champs, garder) in types.items():
        candidates = sorted(img for img, n in comptes.items() if garder(n))
        if len(candidates) < nb_champs:
            raise ValueError(
                f"Lames {nom_type} : {len(candidates)} images disponibles, "
                f"il en faut au moins {nb_champs}"
            )
        for i in range(1, par_type + 1):
            champs = sorted(rng.sample(candidates, nb_champs))
            total = sum(comptes[c] for c in champs)
            lames.append({
                "lame": f"{nom_type.replace('+', 'plus')}_{i:02d}",
                "type": nom_type,
                "nb_champs": nb_champs,
                "images": champs,
                "total_baar": total,
                "grade_reference": grade_oms(total, nb_champs),
            })
    return lames


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--donnees", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--par-type", type=int, default=20, help="nombre de lames par type")
    parser.add_argument("--graine", type=int, default=0)
    parser.add_argument("--sortie", type=Path, default=Path("data/lames_simulees"))
    args = parser.parse_args()

    dossier = args.donnees / "labels" / args.split
    if not dossier.exists():
        sys.exit(f"Dossier introuvable : {dossier} (lancer d'abord scripts/preparer_donnees.py)")

    comptes = compter_baar(dossier)
    try:
        lames = construire_lames(comptes, args.par_type, args.graine)
    except ValueError as erreur:
        sys.exit(str(erreur))

    # Les lames 3+ et 2+ doivent retrouver leur grade : sinon la sélection est fausse
    for lame in lames:
        if lame["type"] != "mixte" and lame["grade_reference"] != lame["type"]:
            sys.exit(f"{lame['lame']} : grade {lame['grade_reference']} au lieu de {lame['type']}")

    args.sortie.mkdir(parents=True, exist_ok=True)
    fichier = args.sortie / f"lames_{args.split}.json"
    contenu = {"split": args.split, "graine": args.graine, "lames": lames}
    fichier.write_text(json.dumps(contenu, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Images du split {args.split} : {len(comptes)}")
    print(f"Lames créées : {len(lames)}")
    for nom_type in TYPES:
        grades = Counter(l["grade_reference"] for l in lames if l["type"] == nom_type)
        print(f"  {nom_type} : {dict(grades)}")
    print(f"Fichier : {fichier}")


if __name__ == "__main__":
    main()
