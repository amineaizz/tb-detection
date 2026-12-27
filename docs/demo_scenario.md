# T32 : Scénario de démo (détection de la tuberculose)

## 1. Introduction
Bonjour. Notre projet détecte les bacilles de la tuberculose sur des frottis colorés au Ziehl-Neelsen. Avec YOLOv8, nous détectons les bacilles, nous les comptons et nous donnons le grade OMS.

## 2. Image
Action : login, onglet Image, `sputum_test_0134.jpg`, bouton « Analyser l'image ».

Le système contrôle d'abord la qualité de l'image, puis détecte les bacilles. Ici, il en trouve 13, avec un niveau de fiabilité pour aider à la lecture.

## 3. Lame
Action : onglet Lame, charger les 50 images.

Le grade OMS se calcule sur plusieurs champs. Sur 50 images, nous obtenons 383 BAAR, soit le grade 2+.

## 4. MLOps
Action : montrer GitHub.

Le code est géré sur GitHub avec des pull requests. Des tests automatiques tournent à chaque modification, DVC gère les données et les modèles, et l'application utilise Docker.

## 5. Conclusion
Une limite : le jeu de données n'identifie pas les lames. La lame présentée est donc un groupe d'images, pas un patient réel. Merci.

## Questions possibles
- **Pourquoi 50 champs ?** Pour le grade 2+, le barème OMS demande 50 champs.
- **Et si l'image est floue ?** Le contrôle qualité la signale, et une image rejetée n'est pas comptée comme négative.
- **Est-ce un diagnostic ?** Non, c'est une aide à la lecture ; la décision reste au professionnel de santé.

## État de T32 (27 décembre 2026)
- [x] Scénario préparé
- [x] Image et lame testées
- [ ] Répétition avec toute l'équipe
- [ ] Validation d'Armel
