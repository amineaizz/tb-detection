import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from src.quality.controle import controler_image

client = TestClient(app)


def image_jpeg() -> bytes:
    """Petite image JPEG valide, creee pour le test."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    ok, tampon = cv2.imencode(".jpg", pixels)
    assert ok
    return tampon.tobytes()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_analyser_image_illisible():
    r = client.post("/analyser-image", files={"fichier": ("x.jpg", b"pas une image", "image/jpeg")})
    assert r.status_code == 200
    rapport = r.json()
    assert rapport["exploitable"] is False
    assert rapport["count"] is None
    assert rapport["boxes"] == []
    assert "image_illisible" in rapport["alerts"]


def test_analyser_image_suit_le_controle_qualite():
    contenu = image_jpeg()
    attendu = controler_image(contenu)
    r = client.post("/analyser-image", files={"fichier": ("champ.jpg", contenu, "image/jpeg")})
    rapport = r.json()
    assert set(rapport) == {"image", "exploitable", "boxes", "count", "alerts"}
    assert rapport["image"] == "champ.jpg"
    assert rapport["exploitable"] == attendu["exploitable"]
    assert rapport["alerts"] == attendu["alerts"]
    if rapport["exploitable"]:
        assert rapport["count"] == len(rapport["boxes"])


def test_analyser_image_refuse_autre_format():
    r = client.post("/analyser-image", files={"fichier": ("notes.txt", b"abc", "text/plain")})
    assert r.status_code == 415


def test_analyser_lame_contrat():
    contenu = image_jpeg()
    fichiers = [("fichiers", (f"c{i}.jpg", contenu, "image/jpeg")) for i in range(3)]
    r = client.post("/analyser-lame", data={"lame": "lame01"}, files=fichiers)
    assert r.status_code == 200
    rapport = r.json()
    assert set(rapport) == {"lame", "fields", "total_baar", "grade", "alerts"}
    assert rapport["lame"] == "lame01"
    assert rapport["fields"] <= 3
    assert "champs_insuffisants" in rapport["alerts"]


def test_analyser_lame_sans_nom():
    r = client.post("/analyser-lame", files=[("fichiers", ("c.jpg", image_jpeg(), "image/jpeg"))])
    assert r.status_code == 422
