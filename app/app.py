"""Interface Streamlit (T13, branchée sur le pipeline réel par T24).

Deux modes :
  - Image : rapport d'une image (boîtes, comptage, alertes) ;
  - Lame  : rapport d'une lame (champs, total BAAR, grade OMS).
Les rapports viennent de src/pipeline/pipeline.py (T20) et suivent docs/format_json.md.

Lancement (depuis la racine du dépôt) :
    streamlit run app/app.py
Les poids du modèle se récupèrent avec : dvc pull models/yolov8s_retenu.pt.dvc
"""
import hmac
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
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

COULEUR = "#0F766E"
COULEURS_GRADE = {"negatif": "#64748B", "rares": "#0EA5E9", "1+": "#F59E0B",
                  "2+": "#F97316", "3+": "#DC2626"}
# Champs requis par grade (échelle OMS / UICTMR) : mêmes valeurs que src/comptage_grade.py
CHAMPS_REQUIS = {"negatif": 100, "rares": 100, "1+": 100, "2+": 50, "3+": 20}

CSS = f"""
<style>
.bandeau {{background: linear-gradient(135deg, {COULEUR} 0%, #134E4A 100%);
  color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.4rem;
  box-shadow: 0 6px 18px rgba(15,118,110,.25);}}
.bandeau h1 {{color: white; font-size: 2rem; margin: 0; padding: 0;}}
.bandeau p {{color: #CCFBF1; margin: .4rem 0 0 0; font-size: 1.02rem;}}
div[data-testid="stMetric"] {{background: #F0FDFA; border: 1px solid #99F6E4;
  border-left: 6px solid {COULEUR}; border-radius: 12px; padding: .9rem 1.1rem;
  box-shadow: 0 2px 8px rgba(0,0,0,.05);}}
div[data-testid="stMetricValue"] {{color: {COULEUR}; font-weight: 800;}}
.grade {{display: inline-block; color: white; font-size: 2.4rem; font-weight: 800;
  padding: .3rem 1.6rem; border-radius: 14px; margin: .2rem 0 .6rem 0;
  box-shadow: 0 4px 12px rgba(0,0,0,.18);}}
.etiquette {{font-size: .85rem; color: #475569; font-weight: 600; letter-spacing: .04em;
  text-transform: uppercase;}}
.carte {{border: 1px solid #E2E8F0; border-radius: 12px; padding: .6rem .8rem;
  background: white; margin-bottom: .6rem;}}
.stTabs [data-baseweb="tab"] {{font-size: 1.08rem; font-weight: 700;}}
.stButton > button, .stDownloadButton > button {{background: {COULEUR}; color: white;
  border: 0; border-radius: 10px; font-weight: 700; padding: .5rem 1.2rem;}}
.stButton > button:hover, .stDownloadButton > button:hover {{background: #134E4A; color: white;}}
</style>
"""


def afficher_entete() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="bandeau"><h1>🔬 Détection des bacilles de la tuberculose</h1>'
        "<p>Frottis Ziehl-Neelsen · détection YOLOv8 · comptage des BAAR · grade OMS</p></div>",
        unsafe_allow_html=True,
    )


# --- Connexion -------------------------------------------------------------
# Comptes lus dans la variable d'environnement APP_USERS (voir comptes()),
# compte de démonstration demo / demo si elle n'est pas définie.
# Ne jamais écrire un vrai mot de passe dans le code ni dans Git.
CSS_LOGIN = """
<style>
.carte-login {background: white; border: 1px solid #E2E8F0; border-radius: 16px;
  padding: 1.6rem 1.8rem 1rem 1.8rem; box-shadow: 0 8px 24px rgba(0,0,0,.08);}
.carte-login h3 {margin: 0 0 .2rem 0; color: #0F766E;}
.carte-login p {color: #64748B; margin: 0 0 .8rem 0;}
</style>
"""


def comptes() -> dict:
    """Comptes autorisés : APP_USERS="amine:mdp1;ayman:mdp2;armel:mdp3".

    Sans APP_USERS : APP_USER / APP_PASSWORD, puis le compte de démonstration demo / demo.
    """
    brut = os.environ.get("APP_USERS", "")
    resultat = {}
    for element in brut.split(";"):
        if ":" in element:
            nom, mdp = element.split(":", 1)
            if nom.strip():
                resultat[nom.strip()] = mdp
    if not resultat:
        resultat[os.environ.get("APP_USER", "demo")] = os.environ.get("APP_PASSWORD", "demo")
    return resultat


def identifiants_valides(utilisateur: str, mot_de_passe: str) -> bool:
    attendu = comptes().get(utilisateur.strip())
    # on compare toujours deux valeurs pour ne pas révéler si le compte existe
    attendu = attendu if attendu is not None else "\x00"
    ok_mdp = hmac.compare_digest(mot_de_passe.encode(), attendu.encode())
    return ok_mdp and utilisateur.strip() in comptes()


def page_connexion() -> None:
    """Affiche le formulaire de connexion ; renvoie sans rien d'autre tant qu'on n'est pas connecté."""
    st.markdown(CSS_LOGIN, unsafe_allow_html=True)
    _, centre, _ = st.columns([1, 1.2, 1])
    with centre:
        st.markdown(
            '<div class="carte-login"><h3>🔐 Connexion</h3>'
            "<p>Accès réservé à l'équipe du projet.</p></div>",
            unsafe_allow_html=True,
        )
        with st.form("connexion"):
            utilisateur = st.text_input("Nom d'utilisateur")
            mot_de_passe = st.text_input("Mot de passe", type="password")
            envoye = st.form_submit_button("Se connecter", width="stretch")
        if envoye:
            if identifiants_valides(utilisateur, mot_de_passe):
                st.session_state["connecte"] = True
                st.session_state["utilisateur"] = utilisateur
                st.rerun()
            else:
                st.error("Nom d'utilisateur ou mot de passe incorrect.")


MLFLOW_URL = os.environ.get("MLFLOW_URL", "https://dbc-ccb1d1cb-68d3.cloud.databricks.com")


def niveau_fiabilite(confiances: list) -> tuple:
    """Traduit la confiance moyenne du modèle en un niveau lisible : (texte, couleur, phrase)."""
    if not confiances:
        return "Aucune détection", "#64748B", "Le modèle n'a repéré aucun bacille sur cette image."
    moyenne = sum(confiances) / len(confiances)
    if moyenne >= 0.7:
        return "Élevée", "#16A34A", "Le modèle est très sûr de ses détections."
    if moyenne >= 0.5:
        return "Moyenne", "#F59E0B", "Détections plausibles : une vérification visuelle est conseillée."
    return "Faible", "#DC2626", "Le modèle hésite : à faire confirmer par un biologiste."


def afficher_barre_laterale() -> None:
    with st.sidebar:
        st.write(f"👤 Connecté : **{st.session_state.get('utilisateur', '')}**")
        if st.button("Se déconnecter", key="deconnexion"):
            st.session_state.clear()
            st.rerun()
        st.divider()
        st.header("À propos")
        st.write("Modèle : **YOLOv8s** (modèle retenu)")
        st.write("Seuil de confiance : **0,35**")
        st.link_button("📊 Suivi des expériences (MLflow)", MLFLOW_URL, width="stretch")
        st.divider()
        st.subheader("Échelle OMS (UICTMR)")
        st.markdown(
            "| Grade | BAAR | Champs |\n|---|---|---|\n"
            "| Négatif | 0 | 100 |\n"
            "| Rares | 1–9 / 100 champs | 100 |\n"
            "| 1+ | 10–99 / 100 champs | 100 |\n"
            "| 2+ | 1–10 / champ | 50 |\n"
            "| 3+ | > 10 / champ | 20 |"
        )
        st.divider()
        st.caption("Outil d'aide : il ne remplace pas la lecture par un biologiste.")


def afficher_grade(grade) -> None:
    """Badge coloré du grade OMS."""
    couleur = COULEURS_GRADE.get(str(grade), "#64748B")
    st.markdown('<div class="etiquette">Grade OMS</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="grade" style="background:{couleur}">{grade}</span>',
                unsafe_allow_html=True)


def telecharger_json(rapport, nom_fichier: str, cle: str) -> None:
    st.download_button(
        "⬇️ Télécharger le rapport JSON",
        data=json.dumps(rapport, ensure_ascii=False, indent=2),
        file_name=nom_fichier, mime="application/json", key=cle,
    )


def dessiner_boites(image: Image.Image, boites: list) -> Image.Image:
    """Dessine les boîtes [x_centre, y_centre, largeur, hauteur] (pixels)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for i, b in enumerate(boites, start=1):
        xc, yc, w, h = b["bbox"]
        x0, y0 = xc - w / 2, yc - h / 2
        draw.rectangle([x0, y0, xc + w / 2, yc + h / 2], outline="#00E5FF", width=3)
        draw.text((x0 + 2, max(y0 - 12, 0)), str(i), fill="#00E5FF")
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

    cle = f"{fichier.name}_{fichier.size}"
    image = Image.open(io.BytesIO(fichier.getvalue()))
    image.load()
    if st.session_state.get("image_analysee") != cle:
        col_apercu, _ = st.columns([2, 3])
        with col_apercu:
            st.image(image, caption="Aperçu de l'image chargée", width="stretch")
        if not st.button("🔍 Analyser l'image", key="analyser_image"):
            return
        with st.spinner("Analyse en cours : détection des bacilles…"):
            dossier = Path(tempfile.mkdtemp())
            try:
                chemin = sauver_fichiers([fichier], dossier)[0]
                rapport = analyser_image(chemin, predict)
                rapport["image"] = fichier.name
            finally:
                shutil.rmtree(dossier, ignore_errors=True)
        st.session_state["image_analysee"] = cle
        st.session_state["image_rapport"] = rapport
        st.rerun()
    rapport = st.session_state["image_rapport"]

    annotee = dessiner_boites(image, rapport["boxes"])
    col_img, col_rapport = st.columns([3, 2], gap="large")
    with col_img:
        onglet_a, onglet_o = st.tabs(["Image annotée", "Image originale"])
        with onglet_a:
            st.image(annotee, width="stretch")
        with onglet_o:
            st.image(image, width="stretch")
    with col_rapport:
        st.subheader("Rapport de l'image")
        if rapport["exploitable"]:
            st.metric("BAAR détectés", rapport["count"])
            texte, couleur, phrase = niveau_fiabilite([b["confidence"] for b in rapport["boxes"]])
            st.markdown('<div class="etiquette">Fiabilité de la détection</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="grade" style="background:{couleur};font-size:1.5rem">{texte}</span>',
                        unsafe_allow_html=True)
            st.caption(phrase)
        else:
            st.error("Image non exploitable : elle ne compte pas dans le grade.")
        afficher_alertes(rapport["alerts"])
        telecharger_json(rapport, f"rapport_{Path(fichier.name).stem}.json", "dl_image")

    if rapport["exploitable"] and rapport["boxes"]:
        with st.expander("Détail des détections"):
            st.dataframe(
                pd.DataFrame(
                    [{"n°": i, "x_centre": b["bbox"][0], "y_centre": b["bbox"][1],
                      "largeur": b["bbox"][2], "hauteur": b["bbox"][3],
                      "fiabilité (%)": round(b["confidence"] * 100)}
                     for i, b in enumerate(rapport["boxes"], start=1)]
                ),
                hide_index=True, width="stretch",
            )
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
    with c3:
        afficher_grade(lame["grade"])

    requis = CHAMPS_REQUIS.get(str(lame["grade"]))
    if requis:
        st.progress(min(lame["fields"] / requis, 1.0),
                    text=f"Champs analysés : {lame['fields']} / {requis} requis pour le grade {lame['grade']}")
    afficher_alertes(lame["alerts"])
    telecharger_json({"lame": lame, "images": images}, f"rapport_{nom}.json", "dl_lame")

    st.subheader("BAAR par image")
    st.bar_chart(
        pd.DataFrame({"BAAR": [r["count"] or 0 for r in images]},
                     index=[r["image"] for r in images]),
        color=COULEUR,
    )

    st.subheader("Détail par image")
    st.dataframe(
        pd.DataFrame(
            [{"image": r["image"], "exploitable": r["exploitable"], "BAAR": r["count"],
              "alertes": ", ".join(r["alerts"])} for r in images]
        ),
        hide_index=True, width="stretch",
    )

    with st.expander("Galerie des images annotées"):
        octets = {Path(f.name).name: f.getvalue() for f in fichiers}
        colonnes = st.columns(4)
        for i, r in enumerate(images):
            brut = octets.get(Path(r["image"]).name)
            if brut is None:
                continue
            img = Image.open(io.BytesIO(brut))
            with colonnes[i % 4]:
                st.image(dessiner_boites(img, r.get("boxes", [])), caption=f"{r['image']} · {r['count']} BAAR",
                         width="stretch")
    with st.expander("JSON brut"):
        st.json({"lame": lame, "images": images})


st.set_page_config(page_title="Détection des bacilles de la tuberculose", page_icon="🔬", layout="wide")
afficher_entete()
if not st.session_state.get("connecte"):
    page_connexion()
    st.stop()
afficher_barre_laterale()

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
