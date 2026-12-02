"""Pipeline Prefect : orchestration des étapes du projet ML."""

import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

# Seuls les fichiers du projet sont analysés (pas le venv)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Exécute une commande Python (-m) ; lève une erreur si elle échoue."""
    subprocess.run([sys.executable, "-m", *command], check=True)


# ---------------------------------------------------------------- TASKS
@task(name="Installer les dépendances")
def task_install_dependencies():
    """Installe les dépendances listées dans requirements.txt."""
    run_command(["pip", "install", "-r", "requirements.txt"])
    print("✅ Dépendances installées")


@task(name="Formatage du code")
def task_format_code():
    """Formate le code avec black."""
    run_command(["black", *PROJECT_FILES])
    print("✅ Formatage terminé")


@task(name="Qualité du code")
def task_code_quality():
    """Analyse la qualité du code avec flake8."""
    run_command(["flake8", "--max-line-length", "88", *PROJECT_FILES])
    print("✅ Qualité du code validée")


@task(name="Sécurité du code")
def task_code_security():
    """Analyse la sécurité du code avec bandit (sévérité moyenne et plus)."""
    run_command(["bandit", "-ll", *PROJECT_FILES])
    print("✅ Sécurité du code validée")


@task(name="Tests unitaires")
def task_unit_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command(["pytest", "-q", "test_model_pipeline.py"])
    print("✅ Tests unitaires réussis")


@task(name="Préparation des données")
def task_prepare_data():
    """Charge et prétraite les données."""
    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
    print(f"✅ Données prêtes : {len(x_train)} train / {len(x_test)} test")
    return x_train, x_test, y_train, y_test


@task(name="Entraînement du modèle")
def task_train_model(x_train, y_train):
    """Entraîne le modèle."""
    model = train_model(x_train, y_train)
    print("✅ Modèle entraîné")
    return model


@task(name="Sauvegarde du modèle")
def task_save_model(model):
    """Sauvegarde le modèle avec joblib."""
    save_model(model, MODEL_PATH)
    print("✅ Modèle sauvegardé")


@task(name="Chargement du modèle")
def task_load_model():
    """Charge le modèle sauvegardé."""
    model = load_model(MODEL_PATH)
    print("✅ Modèle chargé")
    return model


@task(name="Évaluation du modèle")
def task_evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test."""
    accuracy = evaluate_model(model, x_test, y_test)
    print("✅ Évaluation terminée")
    return accuracy


@task(name="Lancement de l'API")
def task_launch_api():
    """Lance l'API FastAPI (uvicorn) sur le port 8000."""
    print("🚀 API disponible sur http://127.0.0.1:8000/docs (Ctrl+C pour arrêter)")
    run_command(
        ["uvicorn", "app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
    )


@task(name="Lancement de MLflow")
def task_launch_mlflow():
    """Lance l'interface MLflow (backend SQLite) sur le port 5000."""
    print("📊 MLflow disponible sur http://127.0.0.1:5000 (Ctrl+C pour arrêter)")
    run_command(
        [
            "mlflow",
            "ui",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
        ]
    )


# ---------------------------------------------------------------- FLOWS
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    task_install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : formatage, qualité, sécurité et tests unitaires."""
    task_format_code()
    task_code_quality()
    task_code_security()
    task_unit_tests()


@flow(name="test")
def test_flow():
    """Flow : exécution des tests unitaires."""
    task_unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données + entraînement (+ sauvegarde)."""
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle + évaluation."""
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_load_model()
    task_evaluate_model(model, x_test, y_test)


@flow(name="api")
def api_flow():
    """Flow : lancement de l'API FastAPI."""
    task_launch_api()


@flow(name="mlflow")
def mlflow_flow():
    """Flow : lancement de l'interface MLflow."""
    task_launch_mlflow()


@flow(name="all")
def all_flow():
    """Flow complet : contrôle du code, puis entraînement et évaluation."""
    task_format_code()
    task_code_quality()
    task_code_security()
    task_unit_tests()
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model)
    task_evaluate_model(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "test": test_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "install": install_flow,
    "api": api_flow,
    "mlflow": mlflow_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument(
        "--flow",
        choices=list(FLOWS),
        default="all",
        help="Flow à lancer (all, code, test, train, evaluate, install, api, mlflow)",
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
