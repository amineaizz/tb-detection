"""API FastAPI (T23).

Renvoie des rapports JSON au format T06 (docs/format_json.md).
Pour l'instant les rapports viennent des exemples de docs/ (mock) ;
la tache T24 / T20 branchera le vrai pipeline.
"""
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

DOCS = Path(__file__).resolve().parent.parent / "docs"
TYPES_IMAGE = {"image/jpeg", "image/png"}

app = FastAPI(title="API detection des bacilles (ZN)", version="0.1.0")


def charger_json(nom: str) -> dict:
    """Lit un exemple de rapport dans docs/."""
    with open(DOCS / nom, encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health() -> dict:
    """Verifie que l'API tourne."""
    return {"status": "ok"}


@app.post("/analyser-image")
async def analyser_image(fichier: UploadFile = File(...)) -> dict:
    """MOCK : renvoie un rapport d'image (format T06) pour l'image envoyee."""
    if fichier.content_type not in TYPES_IMAGE:
        raise HTTPException(status_code=415, detail="Format non supporte : jpg ou png attendu.")
    rapport = charger_json("exemple.json")
    rapport["image"] = fichier.filename
    return rapport


@app.post("/analyser-lame")
def analyser_lame() -> dict:
    """MOCK : renvoie un rapport de lame (format T06)."""
    return charger_json("exemple_lame.json")
