import os
import cv2
from ultralytics import YOLO

# Modèle entraîné s'il existe, sinon modèle pré-entraîné COCO (téléchargé automatiquement par Ultralytics)
MODELE_ENTRAINE = "../yolo-api/runs/detect/train/weights/best.pt"
MODELE_PAR_DEFAUT = os.environ.get("YOLO_MODEL", "yolo26n.pt")


def train() :
    # Charger le modèle pré-entrainé de YOLO (recommandé pour l'entraînement)
    model = YOLO("yolo26n.yaml").load("yolo26n.pt")

    # Entrainer le modèle sur le jeu de données COCO8
    model.train(data="coco8.yaml",
                epochs=100,
                patience=15,            # Si ne s'améliore pas pendant 15 epochs, s'arrête tout seul
                imgsz=640,              # Taille de l'image
                project="",             # Dossier de sortie
                name="train",           # Nom de l'entrainement
                exist_ok=True           # Écraser si déjà existant
                )

    # Exporter le modele au format ONNX (pour une exécution hors ligne / dans un autre langage)
    model.export(format="onnx", simplify=False)


def yolo(debut, fin) :
    chemin_modele = MODELE_ENTRAINE if os.path.exists(MODELE_ENTRAINE) else MODELE_PAR_DEFAUT
    model = YOLO(chemin_modele)

    # Classes COCO retenues : 2 = voiture, 3 = moto, 7 = camion/camionnette
    # (le bus n'était quasiment jamais présent dans les données de test)
    categories = {2: "auto", 3: "moto", 7: "camionnette"}

    # Fichier CSV qui stocke la catégorie détectée pour chaque image
    with open("../categories_vehicles.csv", "a") as f:
        for i in range(debut, fin) :
            # On garde les boîtes détectées pour retenir la catégorie la plus sûre de l'image
            box_list = list()

            img = cv2.imread(f"../images/image{i}.jpg")
            results = model.predict(source=img, conf=0.1, verbose=True)

            for result in results:
                for box in result.boxes:
                    if box.cls[0] not in box_list :
                        box_list.append(box)

                # On vérifie si la classe détectée est dans notre dictionnaire de catégories.
                # Si aucun véhicule n'est trouvé, l'image est marquée "camera error"
                # (ce sont souvent des images d'erreur de connexion de la caméra).
                class_conf = 0
                class_name = "camera error"
                for box in box_list :
                    box_id = int(box.cls[0])
                    if box_id in categories :
                        if float(box.conf[0]) > class_conf :
                            class_conf = float(box.conf[0])
                            class_name = categories[box_id]

                f.write(f"{i} : {class_name}\n")
