# T32 : Scénario de démo (détection de la tuberculose)

## Organisation
- Durée prévue : environ 8 minutes (à chronométrer pendant la répétition).
- Machine : PC d'Amine, application lancée avec Docker (`docker compose up`).
- Plan B : captures d'écran ou vidéo de l'image, de la lame et de l'API (à préparer).

| Étape | Qui (proposition) | Durée |
|---|---|---|
| 1. Introduction | Armel | 1 min |
| 2 et 3. Image, rejet et lame | Amine | 3 min |
| 4. Résultats | Aymane | 1 min |
| 5. MLOps | Amine | 2 min |
| 6. Conclusion | Armel | 1 min |

## Préparer les images
La lame simulée `2plus_01` contient 50 images du jeu de test. Depuis la racine du projet (CMD), après `dvc pull` :

```bat
python -c "import json,shutil,os; d=json.load(open('data/lames_simulees/lames_test.json')); os.makedirs('demo_lame',exist_ok=True); [shutil.copy('data/raw/zn_v8_processed/images/test/'+n+'.jpg','demo_lame') for n in next(l for l in d['lames'] if l['lame']=='2plus_01')['images']]"
```

L'image noire `sputum_train_0700.jpg` est écartée du jeu préparé : la copier à part depuis le jeu brut.

## 1. Introduction
Bonjour. Notre projet détecte les bacilles de la tuberculose sur des frottis colorés au Ziehl-Neelsen. Avec YOLOv8, nous détectons les bacilles, nous les comptons et nous donnons le grade OMS.

## 2. Image
Action : login, onglet Image, `sputum_test_0134.jpg`, « Analyser l'image ».

Le système contrôle la qualité de l'image, puis détecte les bacilles. Lire à l'écran : le nombre de BAAR et le niveau de fiabilité.

Action : analyser `sputum_train_0700.jpg` (image noire).

Cette image est inutilisable : elle est rejetée et ne compte pas comme un champ négatif.

## 3. Lame
Action : onglet Lame, charger les 50 images du dossier `demo_lame`, « Analyser la lame ».

Le grade OMS se calcule sur plusieurs champs. Lire à l'écran : le total de BAAR et le grade.

## 4. Résultats
Sur le jeu de test, la précision est de 0,745 et le rappel de 0,710. Le grade est correct sur les 60 lames simulées (2+, 3+ et mixtes).

## 5. MLOps
Action : montrer GitHub, puis l'API sur http://localhost:8000/docs.

Le code est géré sur GitHub avec des pull requests et des tests automatiques. DVC gère les données et les modèles. L'application et l'API tournent avec Docker. MLflow, hébergé sur Databricks, est configuré pour le suivi des expériences ; nos entraînements n'y sont pas encore enregistrés.

## 6. Conclusion
Deux limites. Le jeu n'identifie pas les lames : nos lames sont des groupes d'images. Il contient très peu d'images sans bacille : les grades négatif, rares et 1+ n'ont pas été évalués. Merci.

## Questions possibles
- **Pourquoi 50 champs ?** Pour le grade 2+, le barème OMS demande 50 champs.
- **Et si l'image est floue ?** Le flou donne seulement un avertissement. Les images sombres, surexposées ou illisibles sont rejetées et ne comptent pas comme champs négatifs.
- **Pourquoi le seuil 0,35 ?** Sur le jeu de validation, il donne la plus petite erreur de comptage et le meilleur F1.
- **Pourquoi pas les tuiles ?** Dans notre comparaison sur le test (seuil 0,25), le rappel tombait de 0,77 à 0,44.
- **Quelle précision ?** 0,745 de précision et 0,710 de rappel sur le test.
- **Est-ce un diagnostic ?** Non, c'est une aide à la lecture ; la décision reste au professionnel de santé.
