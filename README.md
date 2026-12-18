## MLOps – Gestion du pipeline

### 1. Data Versioning avec DVC
DVC est utilisé pour assurer le suivi des données et des résultats du projet.

Commandes principales :

```bash
dvc init
dvc add data/raw
dvc add data/prepared
dvc status
dvc push
```

### 2. Pipeline DVC

Le pipeline est organisé en deux étapes principales :

- **Prepare :** préparation et prétraitement des données.
- **Train :** entraînement du modèle YOLOv8 à partir des données préparées.

Exécution du pipeline :

```bash
dvc repro
```

Vérification :

```bash
dvc status
```

### 3. Entraînement du modèle

Le modèle YOLOv8 est entraîné sur le dataset préparé.

Modèle généré :

`models/yolov8n_pipeline.pt`

### 4. Stockage distant

Les données et les artefacts suivis par DVC sont synchronisés avec le stockage distant.

```bash
dvc push
```

Résultat obtenu : 2840 fichiers envoyés avec succès.

### 5. Évaluation du modèle

| Métrique | Résultat |
|---|---:|
| Images | 142 |
| Instances | 1118 |
| Precision | 0.293 |
| Recall | 0.584 |
| mAP50 | 0.324 |
| mAP50-95 | 0.111 |

### 6. Traçabilité avec MLflow

MLflow est utilisé pour suivre les expériences d'entraînement, les paramètres et les métriques des modèles.

### 7. Reproductibilité

L'utilisation de DVC et de son fichier `dvc.lock` permet de conserver une trace des dépendances et des résultats du pipeline.