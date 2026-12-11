"""Squelette Streamlit (T13).

Affiche un rapport JSON par image (format T06) : boites, comptage, alertes,
et un rapport de lame avec le grade OMS.
Pour l'instant les rapports viennent des exemples de docs/ (mock) ;
la tache T24 branchera le vrai pipeline.
"""
import json
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

DOCS = Path(__file__).resolve().parent.parent / "docs"


def charger_json(nom: str) -> dict:
    """Lit un exemple de rapport dans docs/."""
    with open(DOCS / nom, encoding="utf-8") as f:
        return json.load(f)


def analyser_image(image: Image.Image, nom: str) -> dict:
    """MOCK : renvoie un rapport d'exemple. A remplacer par le pipeline (T24)."""
    rapport = charger_json("exemple.json")
    rapport["image"] = nom
    return rapport


def analyser_lame() -> dict:
    """MOCK : renvoie un rapport de lame d'exemple. A remplacer par le pipeline (T24)."""
    return charger_json("exemple_lame.json")


def dessiner_boites(image: Image.Image, boites: list) -> Image.Image:
    """Dessine les boites [x_centre, y_centre, largeur, hauteur] (pixels)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for b in boites:
        xc, yc, w, h = b["bbox"]
        draw.rectangle([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], outline="red", width=3)
    return img


st.set_page_config(page_title="Detection des bacilles de la tuberculose", layout="wide")
st.title("Detection des bacilles de la tuberculose (Ziehl-Neelsen)")
st.caption("Squelette T13 : les resultats affiches viennent d'exemples (mock).")

fichier = st.file_uploader("Image de frottis", type=["jpg", "jpeg", "png"])

if fichier is None:
    st.info("Charge une image pour afficher son rapport.")
    st.stop()

image = Image.open(fichier)
rapport = analyser_image(image, fichier.name)

col_img, col_rapport = st.columns(2)

with col_img:
    st.subheader("Image")
st.image(dessiner_boites(image, rapport["boxes"]), width="stretch")
with col_rapport:
    st.subheader("Rapport de l'image")
    if rapport["exploitable"]:
        st.metric("BAAR detectes", rapport["count"])
        if rapport["boxes"]:
            st.table(
                [
                    {"x_centre": b["bbox"][0], "y_centre": b["bbox"][1],
                     "largeur": b["bbox"][2], "hauteur": b["bbox"][3],
                     "confiance": b["confidence"]}
                    for b in rapport["boxes"]
                ]
            )
    else:
        st.error("Image non exploitable : elle ne compte pas dans le grade.")
    if rapport["alerts"]:
        for alerte in rapport["alerts"]:
            st.warning(alerte)
    else:
        st.success("Aucune alerte.")

st.divider()
st.subheader("Rapport de la lame")
lame = analyser_lame()
c1, c2, c3 = st.columns(3)
c1.metric("Champs", lame["fields"])
c2.metric("Total BAAR", lame["total_baar"])
c3.metric("Grade OMS", lame["grade"])
for alerte in lame["alerts"]:
    st.warning(alerte)

with st.expander("JSON brut"):
    st.json({"image": rapport, "lame": lame})
