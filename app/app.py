"""Interface Streamlit (T13, branchée sur le pipeline réel par T24).

Deux modes :
  - Image : rapport d'une image (boîtes, comptage, alertes) ;
  - Lame  : rapport d'une lame (champs, total BAAR, grade OMS).
Les rapports viennent de src/pipeline/pipeline.py (T20) et suivent docs/format_json.md.

Lancement (depuis la racine du dépôt) :
    streamlit run app/app.py
Les poids du modèle se récupèrent avec : dvc pull models/yolov8s_retenu.pt.dvc
"""
import shutil
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.detection.tiling import predict_yolo  # noqa: E402
from src.pipeline.pipeline import analyser_image, analyser_lame  # noqa: E402

POIDS = RACINE / "models" / "yolov8s_retenu.pt"


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_predict():
    """Charge le modèle une seule fois (mêmes conditions que T15 : conf 0,001 puis seuil 0,35)."""
    from ultralytics import YOLO

    return predict_yolo(YOLO(str(POIDS)), conf=0.001)


def dessiner_boites(image: Image.Image, boites: list) -> Image.Image:
    """Dessine les boîtes [x_centre, y_centre, largeur, hauteur] (pixels)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for b in boites:
        xc, yc, w, h = b["bbox"]
        draw.rectangle([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], outline="red", width=3)
    return img


def afficher_alertes(alertes: list) -> None:
    if alertes:
        for alerte in alertes:
            st.warning(alerte)
    else:
        st.success("Aucune alerte.")


def sauver_fichiers(fichiers, dossier: Path) -> list:
    """Écrit les fichiers téléversés sur disque (le pipeline lit des chemins)."""
    chemins = []
    for f in fichiers:
        chemin = dossier / Path(f.name).name
        chemin.write_bytes(f.getvalue())
        chemins.append(str(chemin))
    return chemins


def page_image(predict) -> None:
    fichier = st.file_uploader("Image de frottis", type=["jpg", "jpeg", "png"], key="image")
    if fichier is None:
        st.info("Charge une image pour afficher son rapport.")
        return

    dossier = Path(tempfile.mkdtemp())
    try:
        chemin = sauver_fichiers([fichier], dossier)[0]
        rapport = analyser_image(chemin, predict)
        rapport["image"] = fichier.name
        image = Image.open(chemin)
        image.load()
    finally:
        shutil.rmtree(dossier, ignore_errors=True)

    col_img, col_rapport = st.columns(2)
    with col_img:
        st.subheader("Image")
        st.image(dessiner_boites(image, rapport["boxes"]), width="stretch")
    with col_rapport:
        st.subheader("Rapport de l'image")
        if rapport["exploitable"]:
            st.metric("BAAR détectés", rapport["count"])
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
        afficher_alertes(rapport["alerts"])

    with st.expander("JSON brut"):
        st.json(rapport)


def page_lame(predict) -> None:
    nom = st.text_input("Nom de la lame", value="lame")
    fichiers = st.file_uploader(
        "Images de la lame (un champ par image)",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="lame",
    )
    if not fichiers:
        st.info("Charge les images d'une lame (20, 50 ou 100 champs).")
        return
    if not st.button("Analyser la lame"):
        return

    dossier = Path(tempfile.mkdtemp())
    try:
        chemins = sauver_fichiers(fichiers, dossier)
        with st.spinner(f"Analyse de {len(chemins)} images…"):
            lame, images = analyser_lame(nom, chemins, predict)
    finally:
        shutil.rmtree(dossier, ignore_errors=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Champs exploitables", lame["fields"])
    c2.metric("Total BAAR", lame["total_baar"])
    c3.metric("Grade OMS", lame["grade"])
    afficher_alertes(lame["alerts"])

    st.subheader("Détail par image")
    st.table(
        [{"image": r["image"], "exploitable": r["exploitable"], "BAAR": r["count"],
          "alertes": ", ".join(r["alerts"])} for r in images]
    )
    with st.expander("JSON brut"):
        st.json({"lame": lame, "images": images})


st.set_page_config(page_title="Détection des bacilles de la tuberculose", layout="wide")
st.title("Détection des bacilles de la tuberculose (Ziehl-Neelsen)")
st.caption("Contrôle qualité, détection YOLOv8, comptage des BAAR et grade OMS.")

if not POIDS.exists():
    st.error(
        "Poids du modèle introuvables : models/yolov8s_retenu.pt. "
        "Lance `dvc pull models/yolov8s_retenu.pt.dvc` depuis la racine du dépôt."
    )
    st.stop()

predict = charger_predict()
onglet_image, onglet_lame = st.tabs(["Image", "Lame"])
with onglet_image:
    page_image(predict)
with onglet_lame:
    page_lame(predict)
