"""Point d'entrée : exécute les étapes du pipeline via la ligne de commande."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    """Analyse les arguments CLI et exécute les étapes demandées."""
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Entraîner et sauvegarder le modèle",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Évaluer le modèle sauvegardé",
    )
    parser.add_argument("--all", action="store_true", help="Lancer toutes les étapes")
    args = parser.parse_args()

    # --all active toutes les étapes
    if args.all:
        args.prepare = args.train = args.evaluate = True

    if not (args.prepare or args.train or args.evaluate):
        parser.print_help()
        return

    try:
        # Étape 1 : préparation des données
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        print(
            "✅ Préparation des données réussie : "
            f"{len(x_train)} train / {len(x_test)} test\n"
        )

        # Étape 2 : entraînement + sauvegarde
        if args.train:
            model = train_model(x_train, y_train)
            print("✅ Entraînement du modèle réussi\n")
            save_model(model, MODEL_PATH)
            print("✅ Sauvegarde du modèle réussie\n")

        # Étape 3 : évaluation
        if args.evaluate:
            model = load_model(MODEL_PATH)
            print("✅ Chargement du modèle réussi\n")
            evaluate_model(model, x_test, y_test)
            print("\n✅ Évaluation du modèle réussie")

    except FileNotFoundError as e:
        print(f"❌ Erreur : {e}")


if __name__ == "__main__":
    main()
