"""T16 - Comptage des BAAR et grade OMS (frottis Ziehl-Neelsen, 1000x).

Respecte le format JSON fixe en T06 (docs/format_json.md) :
  - rapport par image : image, exploitable, boxes, count, alerts
  - rapport par lame  : lame, fields, total_baar, grade, alerts

ATTENTION : verifie le bareme de grade_oms() avec la reference de ton cours.
"""

SEUIL_CONFIANCE_DEFAUT = 0.25  # sera regle en T15

# Nombre de champs exploitables requis pour conclure, selon le grade (grille OMS)
CHAMPS_REQUIS = {"negatif": 100, "rares": 100, "1+": 100, "2+": 50, "3+": 20}


def filtrer_boxes(boxes, seuil=SEUIL_CONFIANCE_DEFAUT):
    """Garde les boites dont confidence >= seuil.

    boxes : [{"bbox": [x_c, y_c, w, h], "confidence": 0.91}, ...]
    """
    return [b for b in boxes if b["confidence"] >= seuil]


def rapport_image(image, boxes, exploitable=True, alerts=None,
                  seuil=SEUIL_CONFIANCE_DEFAUT):
    """Rapport JSON d'une image (un champ).

    Image non exploitable : boxes = [] et count = None (jamais 0,
    sinon elle serait comptee comme un champ negatif).
    """
    alerts = list(alerts) if alerts else []
    if not exploitable:
        return {"image": image, "exploitable": False,
                "boxes": [], "count": None, "alerts": alerts}
    gardees = filtrer_boxes(boxes, seuil)
    return {"image": image, "exploitable": True,
            "boxes": gardees, "count": len(gardees), "alerts": alerts}


def grade_oms(total, nb_champs):
    """Grade OMS / UICTMR a partir du total de BAAR sur nb_champs champs.

    - moyenne > 10 par champ   -> "3+"
    - moyenne >= 1 par champ   -> "2+"
    - sinon, ramene a 100 champs :
        0        -> "negatif"
        1 a 9    -> "rares"
        10 a 99  -> "1+"
    """
    if nb_champs <= 0:
        raise ValueError("nb_champs doit etre > 0")
    if total < 0:
        raise ValueError("total doit etre >= 0")

    moyenne = total / nb_champs
    if moyenne > 10:
        return "3+"
    if moyenne >= 1:
        return "2+"

    pour_100_champs = total * 100 / nb_champs
    if pour_100_champs == 0:
        return "negatif"
    if pour_100_champs < 10:
        return "rares"
    return "1+"


def rapport_lame(lame, rapports_images):
    """Rapport JSON d'une lame a partir des rapports par image.

    Seules les images exploitables comptent (count non null).
    """
    utiles = [r for r in rapports_images
              if r["exploitable"] and r["count"] is not None]
    fields = len(utiles)
    total = sum(r["count"] for r in utiles)

    # Hypothese : sans aucun champ exploitable, pas de grade calculable.
    grade = grade_oms(total, fields) if fields > 0 else None

    # Alerte si le nombre de champs est inferieur a celui exige pour ce grade
    alerts = []
    if grade is None or fields < CHAMPS_REQUIS[grade]:
        alerts.append("champs_insuffisants")
    return {"lame": lame, "fields": fields, "total_baar": total,
            "grade": grade, "alerts": alerts}