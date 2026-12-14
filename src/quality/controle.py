"""Contrôle qualité d'une image de frottis avant la détection (T09).

On rejette seulement les images vraiment inutilisables (illisibles, trop
petites, noires, brûlées). Le flou donne un simple avertissement : sur le jeu
ZN, la netteté varie peu d'une image à l'autre et aucune image n'est étiquetée
« floue », on ne peut donc pas justifier un rejet sur ce critère.

Les seuils viennent de l'EDA (notebooks/01_eda.ipynb) :
- luminosité : jamais sous 125 hors image noire, seuil à 60 ;
- pixels saturés : au plus 12,5 % au 99e percentile, seuil à 30 % ;
- netteté : 1er percentile à 2,05, seuil d'avertissement à 2,0.
Sur les 1 438 images du jeu, une seule est rejetée (sputum_train_0700.jpg,
entièrement noire) et 11 reçoivent l'avertissement de flou.

Les codes d'alerte sont ceux de docs/format_json.md.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

RESOLUTION_MIN = 640        # plus grand côté, en pixels (le jeu contient des 640 x 480)
LUMINOSITE_MIN = 60         # moyenne du canal V (0 à 255)
PART_SOMBRE_MAX = 0.5
PART_SUREXPOSEE_MAX = 0.3
NETTETE_MIN = 2.0           # variance du laplacien

# Un pixel est « sombre » ou « saturé » selon son canal V
V_SOMBRE = 40
V_SATURE = 245

# Ces alertes rendent l'image non exploitable ; les autres sont des avertissements
ALERTES_BLOQUANTES = (
    "image_illisible",
    "resolution_insuffisante",
    "image_sombre",
    "image_surexposee",
)


def lire_image(source):
    """Renvoie l'image en BGR, ou None si elle ne peut pas être lue.

    source peut être un chemin, des octets (fichier envoyé à l'API) ou une
    image déjà chargée.
    """
    if isinstance(source, np.ndarray):
        return source if source.ndim == 3 and source.size else None
    try:
        if isinstance(source, (bytes, bytearray)):
            tampon = np.frombuffer(source, dtype=np.uint8)
        else:
            # cv2.imread échoue sur les chemins avec accents sous Windows
            tampon = np.fromfile(str(source), dtype=np.uint8)
    except OSError:
        return None
    if tampon.size == 0:
        return None
    return cv2.imdecode(tampon, cv2.IMREAD_COLOR)


def mesurer(image):
    """Indicateurs de qualité d'une image BGR, en types Python simples."""
    hauteur, largeur = image.shape[:2]
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    valeur = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    return {
        "largeur": int(largeur),
        "hauteur": int(hauteur),
        "nettete": round(float(cv2.Laplacian(gris, cv2.CV_64F).var()), 3),
        "luminosite": round(float(valeur.mean()), 2),
        "part_sombre": round(float((valeur < V_SOMBRE).mean()), 4),
        "part_surexposee": round(float((valeur > V_SATURE).mean()), 4),
    }


def controler_image(source):
    """Contrôle une image et renvoie exploitable, alerts et mesures.

    exploitable et alerts suivent le rapport par image de docs/format_json.md.
    """
    image = lire_image(source)
    if image is None:
        return {"exploitable": False, "alerts": ["image_illisible"], "mesures": {}}

    mesures = mesurer(image)
    alertes = []
    if max(mesures["largeur"], mesures["hauteur"]) < RESOLUTION_MIN:
        alertes.append("resolution_insuffisante")
    if mesures["luminosite"] < LUMINOSITE_MIN or mesures["part_sombre"] > PART_SOMBRE_MAX:
        alertes.append("image_sombre")
    if mesures["part_surexposee"] > PART_SUREXPOSEE_MAX:
        alertes.append("image_surexposee")
    if mesures["nettete"] < NETTETE_MIN:
        alertes.append("image_floue")

    exploitable = not any(a in ALERTES_BLOQUANTES for a in alertes)
    return {"exploitable": exploitable, "alerts": alertes, "mesures": mesures}


if __name__ == "__main__":
    # python -m src.quality.controle chemin/vers/image.jpg [autres images...]
    if len(sys.argv) < 2:
        sys.exit("Utilisation : python -m src.quality.controle image.jpg [...]")
    for chemin in sys.argv[1:]:
        resultat = controler_image(chemin)
        print(json.dumps({"image": Path(chemin).name, **resultat}, ensure_ascii=False))
