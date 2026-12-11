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
