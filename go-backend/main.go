package main

import (
	"database/sql"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"

	_ "github.com/sijms/go-ora/v2"
)

// Dossier où sont déposées les images extraites de la BD (partagé avec le script Python)
var dossierImages = filepath.Join("..", "images")

func main() {
	reset_pictures()

	nb_lignes := claim_img()

	os.WriteFile(filepath.Join("..", "categories_vehicles.csv"), []byte{}, 0644)

	// Entraînement optionnel (long : ~45 min par entraînement sur une machine 3 cœurs)
	if os.Getenv("YOLO_TRAIN") == "1" {
		training()
	}

	// Nombre de cœurs utilisés pour répartir l'analyse (la machine de test en avait 3,
	// on en garde 1 de libre pour qu'elle puisse faire tourner d'autres programmes en fond)
	coeur := 2
	if v, err := strconv.Atoi(os.Getenv("NB_COEURS")); err == nil && v > 0 {
		coeur = v
	}
	working(coeur, nb_lignes)
}

func reset_pictures() {
	os.RemoveAll(dossierImages)
	os.Mkdir(dossierImages, 0755)
}

func claim_img() int {
	var nb_lignes int
	var numero_ligne int = 0

	table := env("IMAGE_TABLE", "VEHICLE_IMAGES")
	colonneImage := env("IMAGE_COLUMN", "IMAGE")
	colonneDate := env("DATE_COLUMN", "ENTRY_DATETIME")

	// Connexion à la BD Oracle
	conn := connect()
	defer conn.Close() // Déconnexion de la BD Oracle

	data_images, err := conn.Query(fmt.Sprintf("SELECT %s FROM %s ORDER BY %s DESC", colonneImage, table, colonneDate))
	if err != nil {
		fmt.Println("erreur lors de la lecture des images :", err)
		return 0
	}
	defer data_images.Close()

	// Récupérer le nbr de lignes de la table
	conn.QueryRow(fmt.Sprintf("SELECT COUNT(*) FROM %s", table)).Scan(&nb_lignes)

	// Créer les fichiers image.jpg qui correspondent aux données stockées en LONG RAW (colonne IMAGE)
	for data_images.Next() {
		// Réponse de la requête : l'image en binaire
		var image_LongRaw []byte
		data_images.Scan(&image_LongRaw)

		// On crée des fichiers qui contiennent les images en binaire pour que Python puisse les envoyer à YOLO
		os.WriteFile(filepath.Join(dossierImages, fmt.Sprintf("image%d.jpg", numero_ligne)), image_LongRaw, 0644)

		numero_ligne++
	}

	return nb_lignes
}

func training() {
	os.Remove("../yolo-api/coco8/labels/train.cache")
	os.Remove("../yolo-api/coco8/labels/val.cache")
	cmd := exec.Command("python", "-c", "import main; main.train()")
	cmd.Dir = "../yolo-api"
	cmd.Stdout = os.Stdout
	cmd.Run()
}

// Découpe les lignes en blocs et lance une goroutine par cœur
func working(nb_coeur int, nb_lignes int) {
	chunkSize := nb_lignes / nb_coeur

	var wg sync.WaitGroup
	for w := 0; w < nb_coeur; w++ {
		debut := w * chunkSize
		fin := debut + chunkSize

		if w == nb_coeur-1 {
			fin = nb_lignes // Le dernier coeur récupère le reste
		}

		wg.Add(1)
		go yolo(debut, fin, &wg)
	}

	wg.Wait()
}

// Exécution du script python pour l'utilisation de YOLO avec des goroutines
func yolo(debut int, fin int, wg *sync.WaitGroup) {
	defer wg.Done()

	cmd := exec.Command("python", "-c", fmt.Sprintf("import main; main.yolo(%d,%d)", debut, fin))
	cmd.Dir = "../yolo-api"
	cmd.Stdout = os.Stdout
	cmd.Run()
}

func connect() *sql.DB {
	// Les informations de connexion sont lues dans les variables d'environnement
	// (voir .env.example) : aucun identifiant n'est écrit dans le code.
	username := env("ORACLE_USER", "")
	password := env("ORACLE_PASSWORD", "")
	host := env("ORACLE_HOST", "localhost")
	port := env("ORACLE_PORT", "1521")
	serviceName := env("ORACLE_SERVICE", "ORCL")

	// Le texte pour se connecter à la BD Oracle
	connStr := fmt.Sprintf("oracle://%s:%s@%s:%s/%s?charset=utf8", username, password, host, port, serviceName)

	// Se connecter à la BD Oracle
	db, err := sql.Open("oracle", connStr)
	if err != nil {
		fmt.Println("pb connexion a la BD Oracle :", err)
	}
	return db
}

// Lit une variable d'environnement, avec une valeur par défaut
func env(cle string, defaut string) string {
	if v := os.Getenv(cle); v != "" {
		return v
	}
	return defaut
}
