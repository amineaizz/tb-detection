"""T18 - Etape prepare : copie le jeu de donnees brut vers data/prepared.

Usage (depuis la racine du depot) :
    python -m scripts.prepare
"""
import shutil
from pathlib import Path

import yaml

SORTIE = Path("data/prepared")


def main():
    params = yaml.safe_load(open("params.yaml"))["prepare"]
    source = Path(params["source"])
    if not (source / "dataset.yaml").exists():
        raise SystemExit(f"dataset.yaml introuvable dans {source}")

    if SORTIE.exists():
        shutil.rmtree(SORTIE)
    shutil.copytree(source, SORTIE)

    for split in ("train", "val", "test"):
        n_img = len(list((SORTIE / "images" / split).glob("*")))
        n_lbl = len(list((SORTIE / "labels" / split).glob("*.txt")))
        print(f"{split} -> images: {n_img} | labels: {n_lbl}")


if __name__ == "__main__":
    main()
