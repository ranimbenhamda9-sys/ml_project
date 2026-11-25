"""Tests unitaires de model_pipeline."""

import pandas as pd
import pytest

from model_pipeline import load_model, prepare_data


def make_csv(path, n=20):
    """Crée un petit CSV factice au format Churn_Modelling."""
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France", "Spain"] * (n // 2),
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [30 + i for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [1000.0 * i for i in range(n)],
            "NumOfProducts": [1 + i % 3 for i in range(n)],
            "HasCrCard": [i % 2 for i in range(n)],
            "IsActiveMember": [1 - i % 2 for i in range(n)],
            "EstimatedSalary": [50000.0 + i for i in range(n)],
            "Exited": [i % 2 for i in range(n)],
        }
    )
    df.to_csv(path, index=False)


def test_prepare_data_shapes(tmp_path):
    """Vérifie les dimensions des jeux train/test."""
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, x_test, y_train, y_test = prepare_data(str(csv))
    assert x_train.shape == (16, 9)
    assert x_test.shape == (4, 9)
    assert len(y_train) == 16
    assert len(y_test) == 4


def test_prepare_data_missing_file():
    """Une erreur claire doit être levée si le CSV est absent."""
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_load_model_missing_file():
    """Une erreur claire doit être levée si le modèle est absent."""
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.joblib")
