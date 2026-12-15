"""Construit la version propre du jeu ZN à partir de l'archive d'origine (data/raw/).

On ne garde que les images listées dans metadata.csv : l'archive Mendeley (v8)
contient 212 fichiers en plus, qui sont des copies d'autres images sous un autre
nom (voir notebooks/01_eda.ipynb). On retire aussi les images jugées
inexploitables pendant l'EDA, et on ramène à 0 les classes autres que 0 (le jeu
n'a qu'une classe, BAAR). Les fichiers de data/raw/ ne sont jamais modifiés.

Le résultat va dans data/raw/zn_v8_processed/, le dossier versionné avec DVC et
lu par l'étape prepare du pipeline (dvc.yaml).

Utilisation, depuis la racine du projet :
    python scripts/preparer_donnees.py
    python scripts/preparer_donnees.py --ecraser   # pour refaire le dossier de sortie
"""

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

# Images écartées après l'EDA, avec la raison
EXCLUSIONS = {
    "sputum_train_0700.jpg": "image entièrement noire, aucune annotation",
}

# metadata.csv écrit Train / Val / Test, les dossiers sont en minuscules
SPLITS = {"train": "train", "val": "val", "validation": "val", "test": "test"}


def empreinte(chemin):
    return hashlib.md5(chemin.read_bytes()).hexdigest()


def classes_ramenees_a_zero(texte):
    """Remplace la classe de chaque boîte par 0 et compte les lignes modifiées.

    Une seule étiquette du jeu est concernée (sputum_train_0853.txt, classe 1) :
    sa boîte a la taille d'un bacille, c'est une erreur de saisie.
    """
    lignes, corrigees = [], 0
    for ligne in texte.splitlines():
        morceaux = ligne.split()
        if morceaux and morceaux[0] != "0":
            morceaux[0] = "0"
            ligne = " ".join(morceaux)
            corrigees += 1
        lignes.append(ligne)
    return "\n".join(lignes) + ("\n" if texte.endswith("\n") else ""), corrigees


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--sortie", type=Path, default=Path("data/raw/zn_v8_processed"))
    parser.add_argument("--ecraser", action="store_true", help="supprime data/processed/ avant de le refaire")
    args = parser.parse_args()

    metadata = args.raw / "metadata.csv"
    if not metadata.exists():
        sys.exit(f"metadata.csv introuvable dans {args.raw}")

    if args.sortie.exists() and any(args.sortie.iterdir()):
        if not args.ecraser:
            sys.exit(f"{args.sortie} existe déjà. Relancer avec --ecraser pour le refaire.")
        shutil.rmtree(args.sortie)

    with metadata.open(newline="", encoding="utf-8-sig") as f:
        lignes = list(csv.DictReader(f))

    gardees, ecartees, problemes = [], [], []
    for ligne in lignes:
        nom = ligne["Image_ID"].strip()
        split = SPLITS.get(ligne["Data_Split"].strip().lower())
        if split is None:
            problemes.append(f"{nom} : split inconnu « {ligne['Data_Split']} »")
            continue
        if nom in EXCLUSIONS:
            ecartees.append({"Image_ID": nom, "Data_Split": split, "raison": EXCLUSIONS[nom]})
            continue

        image = args.raw / "images" / split / nom
        label = args.raw / "labels" / split / f"{Path(nom).stem}.txt"
        if not image.exists():
            problemes.append(f"{nom} : image absente de {image.parent}")
            continue
        if not label.exists():
            problemes.append(f"{nom} : fichier d'annotations absent")
            continue
        gardees.append((ligne, split, image, label))

    if problemes:
        print("Problèmes rencontrés, rien n'a été copié :")
        print("\n".join(f"  - {p}" for p in problemes))
        sys.exit(1)

    # Dernier contrôle avant de copier : plus aucune image en double
    empreintes = Counter(empreinte(image) for _, _, image, _ in gardees)
    doublons = sum(n - 1 for n in empreintes.values() if n > 1)
    if doublons:
        sys.exit(f"{doublons} images en double parmi celles à garder, à vérifier avant de continuer.")

    corrections = []
    for _, split, image, label in gardees:
        dossier_images = args.sortie / "images" / split
        dossier_labels = args.sortie / "labels" / split
        dossier_images.mkdir(parents=True, exist_ok=True)
        dossier_labels.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, dossier_images / image.name)

        texte = label.read_text(encoding="utf-8")
        texte_corrige, n = classes_ramenees_a_zero(texte)
        if n:
            (dossier_labels / label.name).write_text(texte_corrige, encoding="ascii", newline="\n")
            corrections.append((label.name, n))
        else:
            shutil.copy2(label, dossier_labels / label.name)

    # metadata.csv filtré, avec les splits écrits comme les dossiers
    champs = list(lignes[0].keys())
    with (args.sortie / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=champs)
        ecrivain.writeheader()
        for ligne, split, _, _ in gardees:
            ecrivain.writerow({**ligne, "Data_Split": split})

    with (args.sortie / "exclusions.csv").open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=["Image_ID", "Data_Split", "raison"])
        ecrivain.writeheader()
        ecrivain.writerows(ecartees)

    # Fichier de configuration pour Ultralytics : sans clé « path », les chemins
    # sont lus par rapport au dossier du fichier
    (args.sortie / "dataset.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: BAAR\n",
        encoding="utf-8",
    )

    copies_en_trop = sum(1 for _ in (args.raw / "images").rglob("*") if _.is_file()) - len(lignes)
    par_split = Counter(split for _, split, _, _ in gardees)
    boites = sum(1 for _, _, _, label in gardees for l in label.read_text().splitlines() if l.strip())

    print(f"Lignes dans metadata.csv : {len(lignes)}")
    print(f"Fichiers de data/raw non listés (ignorés) : {copies_en_trop}")
    print(f"Images écartées : {len(ecartees)}")
    for nom, n in corrections:
        print(f"Classe ramenée à 0 : {nom} ({n} boîte{'s' if n > 1 else ''})")
    print(f"Images gardées : {len(gardees)}  (train {par_split['train']}, val {par_split['val']}, test {par_split['test']})")
    print(f"Boîtes : {boites}")
    print(f"Sortie : {args.sortie.resolve()}")


if __name__ == "__main__":
    main()
