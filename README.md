# Detection des bacilles de la tuberculose (frottis Ziehl-Neelsen)

Pipeline : controle qualite -> detection YOLOv8 -> comptage -> grade OMS -> demo.

## Structure
- `src/quality/`   controle qualite OpenCV (Membre A)
- `src/detection/` modeles YOLOv8, tuiles, NMS (Membre B)
- `src/grading/`   comptage + grade OMS (Membre B)
- `src/pipeline/`  assemblage du pipeline complet
- `app/`           interface Streamlit
- `api/`           API FastAPI
- `tests/`         tests pytest
- `docs/`          documentation (format JSON, rapport)

## Installation
```bash
git clone <URL_DU_REPO>
cd tb-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow Git
- Une branche par tache : `T10-tuiles`, `T07-baseline`...
- Pull request relue par un autre membre, jamais de push sur `main`.
- Donnees et modeles via DVC, entrainements traces dans MLflow.

## MLOps – Gestion du pipeline

### 1. Data Versioning avec DVC
DVC est utilisé pour assurer le suivi des données et la gestion de leurs versions.

Commandes principales :
```bash
dvc status
dvc repro
dvc push
```

### 2. Pipeline DVC
Le pipeline contient deux étapes principales :

- **Prepare :** préparation et prétraitement des données.
- **Train :** entraînement du modèle YOLOv8.

Exécution du pipeline :
```bash
dvc repro
```

### 3. Modèle entraîné
Le modèle YOLOv8 entraîné est sauvegardé dans :

`models/yolov8n_pipeline.pt`

### 4. Résultats de l'entraînement

| Métrique | Résultat |
|---|---:|
| Images | 142 |
| Instances | 1118 |
| Precision | 0.293 |
| Recall | 0.584 |
| mAP50 | 0.324 |
| mAP50-95 | 0.111 |

### 5. Stockage distant
Les fichiers suivis par DVC sont envoyés vers le stockage distant avec :

```bash
dvc push
```

Résultat : 2840 fichiers envoyés avec succès.

### 6. Reproductibilité
DVC permet de reproduire le pipeline et de suivre les modifications grâce aux fichiers `dvc.yaml` et `dvc.lock`.