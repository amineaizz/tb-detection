# Partie MLOps et application

Ce document decrit comment le projet est organise cote MLOps : depot, environnement, suivi des experiences, tests automatiques, API et conteneurs. Les parties marquees **a completer** dependent de taches pas encore terminees.

## 1. Depot et organisation du travail

- Depot GitHub prive `tb-detection`.
- Une branche par tache, nommee d'apres la tache (ex. `T19-ci`, `T23-api`).
- Aucun push direct sur `main` : chaque tache passe par une pull request relue par un autre membre, qui l'approuve avant la fusion.
- Une tache est `Termine(e)` dans Jira seulement quand son critere est rempli et que le relecteur a valide.
- Structure : `src/` (controle qualite, comptage et grade), `app/` (interface Streamlit), `api/` (API FastAPI), `tests/`, `docs/`, `notebooks/`, `reports/`.

## 2. Environnement d'entrainement

- Entrainement sur Kaggle, avec deux GPU Tesla T4 (notebook de test `T03_test_gpu.ipynb`).
- Reglages du notebook : Accelerator sur GPU, Internet sur On.
- Les secrets (token MLflow) sont stockes dans les Secrets Kaggle, jamais dans le depot.

## 3. Suivi des experiences avec MLflow

- Serveur MLflow heberge sur Databricks Free Edition (DagsHub n'accepte plus de nouveaux comptes).
- Experience partagee : `/Shared/tb-detection`.
- Chaque entrainement est trace avec un `run_name` clair, par exemple `T07-yolov8n-baseline`.

```python
import os, mlflow
from kaggle_secrets import UserSecretsClient

os.environ["DATABRICKS_HOST"] = "https://dbc-ccb1d1cb-68d3.cloud.databricks.com"
os.environ["DATABRICKS_TOKEN"] = UserSecretsClient().get_secret("DATABRICKS_TOKEN")
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Shared/tb-detection")

with mlflow.start_run(run_name="nom-du-run"):
    mlflow.log_param("modele", "yolov8n")
    mlflow.log_metric("mAP50", 0.0)
```

## 4. Format des rapports

Les rapports JSON par image et par lame sont decrits dans `docs/format_json.md`, avec des exemples dans `docs/`. Les alertes de qualite et le grade suivent ce format.

## 5. Tests et integration continue

- Tests lances avec `python -m pytest -q` depuis la racine (`pytest.ini` fixe `pythonpath = . src`).
- GitHub Actions (`.github/workflows/ci.yml`) lance pytest a chaque pull request et a chaque push vers `main`, en Python 3.12, avec les dependances de `requirements-ci.txt`.
- **A completer (T26)** : job de build Docker dans la CI.

## 6. API

L'API FastAPI (`api/main.py`) expose :

- `GET /health`
- `POST /analyser-image` : envoie une image jpg ou png ; le controle qualite (`exploitable`, `alerts`) est reel, les boites et le comptage sont encore un mock jusqu'au branchement du pipeline complet (T20, T24).
- `POST /analyser-lame` : formulaire avec `lame` (nom) et `fichiers` (images de la lame) ; le grade est encore un mock.

Lancement local : `uvicorn api.main:app --reload`, documentation sur `http://127.0.0.1:8000/docs`.

## 7. Interface

L'interface Streamlit (`app/app.py`) affiche les boites, le comptage, les alertes et le grade de la lame. Elle utilise pour l'instant des rapports d'exemple ; elle sera branchee sur le pipeline dans T24.

Lancement local : `streamlit run app/app.py`.

## 8. Conteneurs (Docker)

- `docker compose up --build` demarre l'API (port 8000) et l'interface (port 8501). Docker Desktop doit etre lance.
- Fichiers : `Dockerfile.api`, `Dockerfile.app`, `docker-compose.yml`, `requirements-api.txt`, `requirements-app.txt`, `.dockerignore`.

## 9. Donnees et pipeline DVC

**A completer (T04, T07, T18)** : versionnement des donnees avec DVC, pipeline `prepare`, `train`, `evaluate`, choix du remote DVC.

## 10. Limites connues

- Le jeu ZN n'a pas d'identifiant de lame : on garde le decoupage fourni et on cite cette limite.
- Le token MLflow appartient au compte du Membre C ; prevoir un remplacement si le compte change.
