# Détection et tri de déchets par vision par ordinateur

Projet OpenCV et MobileNetV2 : classification d'images de déchets en 6 catégories (carton, verre, métal, papier, plastique, déchet divers).

## Contenu
- `projet de détection et tri de déchets avec OpenCV.ipynb` : code complet (préparation des données, entraînement, évaluation, démo webcam)
- `models/` : modèles entraînés (`trash_model.keras`, `trash_model_ft.keras`)
- `results/` : courbes d'entraînement, matrices de confusion, exemples d'erreurs
- `PROTOTYPE OPENCV/` : interface web (`index.html`) et serveur (`server.py`)
- Rapport (PDF) et présentation

## Dataset
TrashNet (version dataset-resized), 2527 images, 6 classes. Après suppression de 3 doublons : 1764 images d'entraînement, 378 de validation, 382 de test.

## Résultats
- Base gelée : 84,0 % de précision sur le test
- Après affinage : 85,9 % de précision sur le test
- Classe la plus difficile : trash (F1 = 0,69)

## Lancer la démo en direct
1. Copier le dossier `models/` à côté de `server.py`.
2. Dans Anaconda Prompt, aller dans ce dossier puis lancer : `python server.py`
3. Ouvrir http://localhost:5000 et démarrer la caméra.

Ce lien ne fonctionne que sur l'ordinateur où le serveur est lancé.

## Limites
Le modèle a appris sur des photos à fond clair avec un seul objet, et s'appuie en partie sur les couleurs.
