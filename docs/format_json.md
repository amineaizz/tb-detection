# Format du rapport JSON par image (T06)

Une image analysee produit un objet JSON avec les quatre elements du plan : boites, comptage, grade OMS, alertes. Voir `exemple.json`.

| Champ | Type | Produit par | Description |
|---|---|---|---|
| `image` | string | pipeline | Nom du fichier image |
| `boxes` | liste | detection (B) | Une entree par bacille : `bbox` = [x, y, largeur, hauteur] en pixels, `confidence` entre 0 et 1 |
| `count` | int | comptage (B) | Nombre de bacilles, toujours egal a `len(boxes)` |
| `grade` | string | grade OMS (B) | Grade OMS (ex. `negatif`, `1+`, `2+`, `3+`) |
| `alerts` | liste de string | controle qualite (A) et pipeline | Alertes (ex. `image_floue`, `image_sombre`) ; liste vide si aucune |

## Regles
- Les cinq cles sont toujours presentes ; une liste vide `[]` si rien a signaler.
- Encodage UTF-8, cles sans accents.
- Toute modification du format passe par une pull request relue par un autre membre.
