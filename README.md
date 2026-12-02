# Classification automatique de véhicules (Go + YOLO)

> Projet réalisé durant mon stage de développeur (intégration applicative et traitement de données) chez **Scheidt & Bachmann France**, de juillet à août 2026, dans le cadre de ma deuxième année de BUT en Informatique (IUT de Villetaneuse).

À l'entrée d'un parking, une caméra photographie chaque véhicule. Les photos sont enregistrées dans une base **Oracle** (colonne binaire `LONG RAW`), mais la base ne dit pas **de quel type de véhicule** il s'agit. Ce programme lit chaque image, la fait analyser par un modèle de vision **YOLO**, puis enregistre sa catégorie : **auto**, **moto** ou **camionnette**. Une image sans véhicule est marquée **camera error**.

![Schéma de fonctionnement](docs/schema-fonctionnement.png)

## Fonctionnement

1. **Go** se connecte à la base Oracle (pilote [`go-ora`](https://github.com/sijms/go-ora)) et lit les images au format `LONG RAW`.
2. Chaque image est enregistrée en `.jpg` dans un dossier de travail.
3. Le traitement est réparti sur plusieurs cœurs avec des **goroutines**. Chaque goroutine lance le script **Python** sur sa part des images.
4. **Python + Ultralytics YOLO** analyse chaque image et garde la catégorie de véhicule la plus sûre.
5. Les résultats sont écrits dans `categories_vehicles.csv`. Ce fichier prépare la mise à jour de la base.

| Élément | Choix technique | Pourquoi |
|---|---|---|
| Programme principal | **Go** | Langage compilé, donc un exécutable autonome dont le code n'est pas lisible. Il gère aussi le parallélisme nativement. Il a remplacé le C++ prévu au départ. |
| Base de données | **Oracle** (`LONG RAW`) | C'est le stockage existant des images. |
| Détection | **YOLOv26** (Ultralytics) | Il donne nettement moins de détections inconnues que YOLOv8 et YOLOv11 (voir les mesures ci-dessous). |
| Export | **ONNX** | Il permet d'exécuter le modèle hors ligne, sans dépendre de Python. |

## Résultats et mesures

Comparaison sur un même échantillon de 100 images de test. Une « détection inconnue » est une image où le modèle ne trouve aucune des catégories attendues.

| Version | Détections inconnues |
|---|---|
| YOLOv8 | 24 % |
| YOLOv11 | 23 % |
| **YOLOv26** | **13 %** |

| Gabarit YOLOv26 | Détections inconnues | Temps pour 100 images |
|---|---|---|
| yolo26n | 13 % | ~4 min |
| yolo26s | 11 % | ~7 min |
| yolo26m | 7 % | ~15 min |
| yolo26l | 5 % | ~19 min |
| yolo26x | 4 % | ~34 min |

- Le taux de réussite était d'environ **79 %** sur le jeu de test. Il passait à **~86 %** une fois écartées les images d'erreur de caméra, qui ne contiennent aucun véhicule.
- Le cahier des charges demandait 30 s de traitement **par image**. Ce délai est largement respecté, même avec le plus gros modèle (~1 s par image).
- **Limites identifiées** : jeu de données très déséquilibré (5 motos, une vingtaine de camions, aucun bus), images parfois floues, et ~45 min par entraînement sur une machine de 3 cœurs. Pour aller plus loin, il faudrait plus de données sur les catégories rares et plus de temps de calcul.

## Structure

```
go-backend/        Programme Go : lecture Oracle, export des images, goroutines
  main.go
  go.mod / go.sum
yolo-api/          Script Python : entraînement et analyse YOLO
  main.py
  data.yaml        Configuration du jeu d'entraînement personnalisé (3 classes)
  requirements.txt
docs/              Schéma de fonctionnement
```

## Lancer le projet

**Prérequis** : Go 1.22 ou plus, Python 3.10 ou plus, et l'accès à une base Oracle contenant une table d'images.

```bash
# 1. Dépendances Python
cd yolo-api
pip install -r requirements.txt

# 2. Configuration (voir .env.example)
export ORACLE_USER=...  ORACLE_PASSWORD=...  ORACLE_HOST=localhost  ORACLE_PORT=1521  ORACLE_SERVICE=ORCL
export IMAGE_TABLE=VEHICLE_IMAGES  IMAGE_COLUMN=IMAGE  DATE_COLUMN=ENTRY_DATETIME

# 3. Lancement
cd ../go-backend
go mod tidy
go run main.go            # YOLO_TRAIN=1 pour réentraîner le modèle avant l'analyse
```

Sans modèle entraîné (`runs/detect/train/weights/best.pt`), le script utilise le modèle pré-entraîné `yolo26n.pt`. Ultralytics le télécharge automatiquement.

## 🔒 Confidentialité

Ce dépôt ne contient **aucune donnée de l'entreprise ni de ses clients**. Les photos de véhicules (avec des plaques d'immatriculation lisibles), la base de données, les identifiants et les adresses des serveurs ont été retirés **pour protéger la vie privée des usagers**. Les noms de la table et des colonnes sont aussi paramétrables, pour ne pas exposer le schéma interne.

Pour tester le projet, utilisez votre propre base Oracle et vos propres images : une table avec une colonne d'images binaires et une colonne de date suffit. Vous pouvez aussi déposer directement des `.jpg` dans `images/` et appeler `python -c "import main; main.yolo(0, N)"` depuis `yolo-api/`.

## Ce que j'en retiens

- **Schématiser avant de coder** : le schéma ci-dessus m'a servi de feuille de route. Il m'a aussi permis de lister ce que je ne savais pas encore faire.
- **Vérifier ses données avant d'accuser son modèle** : une centaine d'images de test ne contenaient aucun véhicule.
- **Demander l'unité d'une exigence chiffrée** : les 30 secondes s'appliquaient à une image, pas à tout le lot.

---
*Auteur : Kadir Cassel - BUT Informatique, IUT de Villetaneuse*
