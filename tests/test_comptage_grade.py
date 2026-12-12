import pytest

from src.comptage_grade import (filtrer_boxes, grade_oms, rapport_image,
                            rapport_lame)


def box(conf):
    return {"bbox": [100, 100, 35, 20], "confidence": conf}


def img(nom, n):
    return rapport_image(nom, [box(0.9)] * n)


def rejetee(nom):
    return rapport_image(nom, [], exploitable=False, alerts=["image_floue"])


# --- exemples du dossier docs (T06) ----------------------------------------
def test_exemple_image():
    r = rapport_image("lame01_champ003.jpg",
                      [{"bbox": [412, 300, 38, 22], "confidence": 0.91},
                       {"bbox": [820, 610, 35, 20], "confidence": 0.67}])
    assert r == {"image": "lame01_champ003.jpg", "exploitable": True,
                 "boxes": [{"bbox": [412, 300, 38, 22], "confidence": 0.91},
                           {"bbox": [820, 610, 35, 20], "confidence": 0.67}],
                 "count": 2, "alerts": []}


def test_exemple_rejetee():
    r = rejetee("lame01_champ007.jpg")
    assert r == {"image": "lame01_champ007.jpg", "exploitable": False,
                 "boxes": [], "count": None, "alerts": ["image_floue"]}


def test_exemple_lame():
    # 100 champs, 37 bacilles -> 1+
    champs = [img(f"c{i}", 1) for i in range(37)] + \
             [img(f"c{i}", 0) for i in range(37, 100)]
    assert rapport_lame("lame01", champs) == {
        "lame": "lame01", "fields": 100, "total_baar": 37,
        "grade": "1+", "alerts": []}


# --- rapport par image -----------------------------------------------------
def test_count_egal_len_boxes():
    r = rapport_image("a.jpg", [box(0.9), box(0.5), box(0.1)], seuil=0.25)
    assert r["count"] == len(r["boxes"]) == 2


def test_seuil_inclus():
    assert len(filtrer_boxes([box(0.25)], seuil=0.25)) == 1


def test_image_sans_bacille_count_zero():
    r = rapport_image("a.jpg", [])
    assert r["exploitable"] is True
    assert r["count"] == 0


def test_image_rejetee_count_null_pas_zero():
    r = rejetee("a.jpg")
    assert r["count"] is None


# --- grade OMS ---------------------------------------------------------------
def test_negatif():
    assert grade_oms(0, 100) == "negatif"


@pytest.mark.parametrize("total", [1, 9])
def test_rares(total):
    assert grade_oms(total, 100) == "rares"


@pytest.mark.parametrize("total", [10, 99])
def test_un_plus(total):
    assert grade_oms(total, 100) == "1+"


def test_deux_plus():
    assert grade_oms(50, 50) == "2+"
    assert grade_oms(500, 50) == "2+"


def test_trois_plus():
    assert grade_oms(201, 20) == "3+"


def test_grade_invalide():
    with pytest.raises(ValueError):
        grade_oms(5, 0)
    with pytest.raises(ValueError):
        grade_oms(-1, 100)


# --- rapport par lame ----------------------------------------------------------
def test_lame_ignore_images_rejetees():
    champs = [img(f"c{i}", 1) for i in range(50)] + \
             [rejetee("r1.jpg"), rejetee("r2.jpg")]
    r = rapport_lame("lame02", champs)
    assert r["fields"] == 50      # les 2 rejetees ne comptent pas
    assert r["total_baar"] == 50
    assert r["grade"] == "2+"


def test_lame_negatif_30_champs_alerte():
    # 30 champs sans BAAR : "negatif" exige 100 champs -> alerte
    r = rapport_lame("lame03", [img(f"c{i}", 0) for i in range(30)])
    assert r["grade"] == "negatif"
    assert r["alerts"] == ["champs_insuffisants"]


def test_lame_negatif_100_champs_sans_alerte():
    r = rapport_lame("lame03b", [img(f"c{i}", 0) for i in range(100)])
    assert r["alerts"] == []


def test_lame_2plus_exige_50_champs():
    assert rapport_lame("a", [img(f"c{i}", 2) for i in range(30)])["alerts"] == ["champs_insuffisants"]
    assert rapport_lame("b", [img(f"c{i}", 2) for i in range(50)])["alerts"] == []


def test_lame_3plus_exige_20_champs():
    assert rapport_lame("a", [img(f"c{i}", 11) for i in range(10)])["alerts"] == ["champs_insuffisants"]
    assert rapport_lame("b", [img(f"c{i}", 11) for i in range(20)])["alerts"] == []


def test_lame_sans_champ_exploitable():
    r = rapport_lame("lame04", [rejetee("r.jpg")])
    assert r["fields"] == 0
    assert r["grade"] is None
    assert r["alerts"] == ["champs_insuffisants"]