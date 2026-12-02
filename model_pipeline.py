"""Pipeline ML modulaire pour la prédiction du churn bancaire."""

import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Configuration MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Churn_Prediction")


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge et prétraite les données.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    # Encodage de Gender (Female=0, Male=1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Suppression des colonnes inutiles
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])

    x = df.drop(columns=["Exited"])
    y = df["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le suit avec MLflow."""
    with mlflow.start_run(run_name="train"):
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(x_train, y_train)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et enregistre l'accuracy dans MLflow.

    Returns:
        float: l'accuracy sur le jeu de test.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy score :", accuracy * 100)
    print()
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print()
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))

    with mlflow.start_run(run_name="evaluate"):
        mlflow.log_metric("accuracy", accuracy)
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}. Lance d'abord --train.")
    model = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return model
