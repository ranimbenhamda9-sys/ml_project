"""Déploiements Prefect : planification quotidienne des flows."""

from prefect import serve

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    test_flow,
    train_flow,
)

if __name__ == "__main__":
    deployments = [
        # Pipeline complet : tous les jours à 02h00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        # Entraînement seul : tous les jours à 03h00
        train_flow.to_deployment(
            name="ml-pipeline-train",
            cron="0 3 * * *",
            tags=["training", "mlops"],
        ),
        # Flows sans planification (lancement manuel)
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        test_flow.to_deployment(name="ml-pipeline-test", tags=["test", "mlops"]),
        install_flow.to_deployment(
            name="ml-pipeline-install", tags=["setup", "mlops"]
        ),
    ]
    serve(*deployments)
