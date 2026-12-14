"""T18 - Etape train : entraine YOLOv8n et copie best.pt vers models/.

Usage (depuis la racine du depot) :
    python -m scripts.train
"""
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

DATA = Path("data/prepared/dataset.yaml").resolve()
SORTIE = Path("models/yolov8n_pipeline.pt")


def main():
    p = yaml.safe_load(open("params.yaml"))["train"]
    model = YOLO(p["model"])
    model.train(data=str(DATA), imgsz=p["imgsz"], epochs=p["epochs"],
                batch=p["batch"], seed=p["seed"], patience=p["patience"],
                device=p["device"], project="runs", name="pipeline",
                exist_ok=True)
    best = Path(model.trainer.best)
    SORTIE.parent.mkdir(exist_ok=True)
    shutil.copy(best, SORTIE)
    print("poids copies vers", SORTIE)


if __name__ == "__main__":
    main()
