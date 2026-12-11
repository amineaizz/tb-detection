# Format des rapports JSON (T06)

Deux niveaux : un rapport **par image** (un champ) et un rapport **par lame** (grade OMS).
Elements couverts : boites, comptage, grade, alertes.

## 1. Rapport par image (`exemple.json`, `exemple_rejetee.json`)

| Champ | Type | Produit par | Description |
|---|---|---|---|
| `image` | string | pipeline | Nom du fichier image |
| `exploitable` | bool | controle qualite (A) | `false` si l'image est rejetee par le controle qualite |
| `boxes` | liste | detection (B) | Une entree par bacille : `bbox` et `confidence` (0 a 1). Liste vide si image rejetee |
| `count` | int ou null | comptage (B) | Nombre de BAAR dans l'image, egal a `len(boxes)`. `null` si l'image n'est pas exploitable (jamais 0 : un 0 serait compte comme un champ negatif) |
| `alerts` | liste de string | controle qualite (A) | Codes d'alerte ci-dessous ; liste vide si aucune |

### Format de `bbox`
`[x_centre, y_centre, largeur, hauteur]` en pixels de l'image d'origine (meme convention que YOLO).

### Codes d'alerte image
`image_illisible`, `resolution_insuffisante`, `image_sombre`, `image_surexposee`, `image_floue`

## 2. Rapport par lame (`exemple_lame.json`)

Le grade OMS se calcule par lame (20, 50 ou 100 champs), pas par image.

| Champ | Type | Produit par | Description |
|---|---|---|---|
| `lame` | string | pipeline | Identifiant de la lame |
| `fields` | int | comptage (B) | Nombre de champs exploitables pris en compte |
| `total_baar` | int | comptage (B) | Somme des `count` des images exploitables |
| `grade` | string | grade OMS (B) | `negatif`, `rares`, `1+`, `2+`, `3+` |
| `alerts` | liste de string | pipeline | Ex : `champs_insuffisants` |

## Regles
- Toutes les cles sont toujours presentes ; liste vide `[]` si rien a signaler.
- Encodage UTF-8, cles sans accents.
- Toute modification du format passe par une pull request relue par un autre membre.
