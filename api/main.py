"""API FastAPI (T23).

Renvoie des rapports JSON au format T06 (docs/format_json.md).

- /analyser-image : le controle qualite de T09 (controler_image) est reel ;
  la detection (boites, comptage) est encore un mock tire de docs/exemple.json,
  jusqu'a ce que le pipeline de T20 soit branche (T24).
- /analyser-lame : recoit le nom de la lame et la liste de ses images ;
  le grade est un mock en attendant T20/T24.
"""
import json
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.quality.controle import controler_image

DOCS = Path(__file__).resolve().parent.parent / "docs"
TYPES_IMAGE = {"image/jpeg", "image/png"}

# Nombre de champs minimum selon le grade (barème OMS, voir T16)
CHAMPS_MIN = {"negatif": 100, "rares": 100, "1+": 100, "2+": 50, "3+": 20}

app = FastAPI(title="API detection des bacilles (ZN)", version="0.2.0")


def charger_json(nom: str) -> dict:
    """Lit un exemple de rapport dans docs/."""
    with open(DOCS / nom, encoding="utf-8") as f:
        return json.load(f)


async def rapport_image(fichier: UploadFile) -> dict:
    """Rapport par image (format T06) : controle qualite reel + detection mock."""
    if fichier.content_type not in TYPES_IMAGE:
        raise HTTPException(status_code=415, detail="Format non supporte : jpg ou png attendu.")
    controle = controler_image(await fichier.read())
    rapport = {
        "image": fichier.filename,
        "exploitable": controle["exploitable"],
        "boxes": [],
        "count": None,
        "alerts": controle["alerts"],
    }
    if controle["exploitable"]:
        mock = charger_json("exemple.json")  # MOCK : remplace par la detection (T20)
        rapport["boxes"] = mock["boxes"]
        rapport["count"] = mock["count"]
    return rapport


@app.get("/health")
def health() -> dict:
    """Verifie que l'API tourne."""
    return {"status": "ok"}


@app.post("/analyser-image")
async def analyser_image(fichier: UploadFile = File(...)) -> dict:
    """Rapport d'une image au format T06."""
    return await rapport_image(fichier)


@app.post("/analyser-lame")
async def analyser_lame(
    lame: str = Form(...),
    fichiers: List[UploadFile] = File(...),
) -> dict:
    """Rapport d'une lame au format T06.

    Entree : formulaire multipart avec `lame` (nom de la lame) et `fichiers`
    (liste des images jpg/png de la lame).
    """
    rapports = [await rapport_image(f) for f in fichiers]
    exploitables = [r for r in rapports if r["exploitable"]]
    grade = charger_json("exemple_lame.json")["grade"]  # MOCK : remplace par T16 (T24)
    champs = len(exploitables)
    alertes = []
    if champs < CHAMPS_MIN[grade]:
        alertes.append("champs_insuffisants")
    return {
        "lame": lame,
        "fields": champs,
        "total_baar": sum(r["count"] for r in exploitables),
        "grade": grade,
        "alerts": alertes,
    }
