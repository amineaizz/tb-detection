from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_analyser_image_format_t06():
    r = client.post("/analyser-image", files={"fichier": ("champ.jpg", b"octets", "image/jpeg")})
    assert r.status_code == 200
    rapport = r.json()
    assert set(rapport) == {"image", "exploitable", "boxes", "count", "alerts"}
    assert rapport["image"] == "champ.jpg"
    assert rapport["count"] == len(rapport["boxes"])


def test_analyser_image_refuse_autre_format():
    r = client.post("/analyser-image", files={"fichier": ("notes.txt", b"abc", "text/plain")})
    assert r.status_code == 415


def test_analyser_lame_format_t06():
    r = client.post("/analyser-lame")
    assert r.status_code == 200
    assert set(r.json()) == {"lame", "fields", "total_baar", "grade", "alerts"}
