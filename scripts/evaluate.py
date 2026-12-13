"""T18 - Etape evaluate : metriques val/test dans reports/pipeline_metriques.json.

Usage (depuis la racine du depot) :
    python -m scripts.evaluate
"""
import json
from pathlib import Path

import yaml
from ultralytics import YOLO

DATA = Path("data/prepared/dataset.yaml").resolve()
POIDS = "models/yolov8n_pipeline.pt"
SORTIE = Path("reports/pipeline_metriques.json")


def main():
    p = yaml.safe_load(open("params.yaml"))["train"]
    model = YOLO(POIDS)
    resultats = {}
    for split in ("val", "test"):
        m = model.val(data=str(DATA), split=split, imgsz=p["imgsz"],
                      device=p["device"])
        resultats[split] = {"precision": float(m.box.mp),
                            "rappel": float(m.box.mr),
                            "mAP50": float(m.box.map50),
                            "mAP50-95": float(m.box.map)}
    SORTIE.parent.mkdir(exist_ok=True)
    json.dump(resultats, open(SORTIE, "w"), indent=2)
    print(json.dumps(resultats, indent=2))


if __name__ == "__main__":
    main()
