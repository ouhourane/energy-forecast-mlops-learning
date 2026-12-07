import mlflow
from mlflow import MlflowClient

REGISTERED_MODEL_NAME = "mlops_dev.energy_forecast.consumption_model"
CHAMPION_ALIAS = "champion"

MIN_R2 = 0.90
MAX_RMSE = 5.0
MAX_ABSOLUTE_BIAS = 1.0


def get_latest_model_version(
    client: MlflowClient,
):
    model_versions = client.search_model_versions(
        filter_string=f"name='{REGISTERED_MODEL_NAME}'",
    )

    if not model_versions:
        raise RuntimeError(
            f"No version found for model: {REGISTERED_MODEL_NAME}"
        )

    return max(
        model_versions,
        key=lambda model_version: int(model_version.version),
    )


def get_model_metrics(
    client: MlflowClient,
    run_id: str,
) -> dict[str, float]:
    run = client.get_run(run_id)
    metrics = run.data.metrics

    required_metrics = {
        "r2",
        "rmse",
        "bias",
    }

    missing_metrics = required_metrics - metrics.keys()

    if missing_metrics:
        raise RuntimeError(
            f"Missing metrics: {sorted(missing_metrics)}"
        )

    return {
        "r2": float(metrics["r2"]),
        "rmse": float(metrics["rmse"]),
        "bias": float(metrics["bias"]),
    }


def get_current_champion(
    client: MlflowClient,
):
    try:
        return client.get_model_version_by_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_ALIAS,
        )
    except mlflow.exceptions.MlflowException:
        return None


def evaluate_model() -> None:
    mlflow.set_registry_uri("databricks-uc")

    client = MlflowClient(
        registry_uri="databricks-uc",
    )

    # 1. Récupérer la nouvelle version candidate
    candidate = get_latest_model_version(client)

    candidate_version = candidate.version
    candidate_run_id = candidate.run_id

    if not candidate_run_id:
        raise RuntimeError(
            f"No run ID found for candidate version {candidate_version}."
        )

    candidate_metrics = get_model_metrics(
        client=client,
        run_id=candidate_run_id,
    )

    print(f"Candidate version : {candidate_version}")
    print(f"Candidate R2      : {candidate_metrics['r2']:.3f}")
    print(f"Candidate RMSE    : {candidate_metrics['rmse']:.3f} kWh")
    print(f"Candidate bias    : {candidate_metrics['bias']:.3f} kWh")

    # 2. Vérifier les seuils minimaux
    passes_thresholds = (
        candidate_metrics["r2"] >= MIN_R2
        and candidate_metrics["rmse"] <= MAX_RMSE
        and abs(candidate_metrics["bias"]) <= MAX_ABSOLUTE_BIAS
    )

    if not passes_thresholds:
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=candidate_version,
            key="validation_status",
            value="rejected_thresholds",
        )

        raise RuntimeError(
            f"Candidate version {candidate_version} "
            "failed the minimum thresholds."
        )

    # 3. Récupérer le Champion actuel
    champion = get_current_champion(client)

    if champion is None:
        print("No current Champion found.")

        candidate_is_better = True
    else:
        champion_run_id = champion.run_id

        if not champion_run_id:
            raise RuntimeError(
                f"No run ID found for Champion version {champion.version}."
            )

        champion_metrics = get_model_metrics(
            client=client,
            run_id=champion_run_id,
        )

        print(f"Champion version  : {champion.version}")
        print(f"Champion RMSE     : {champion_metrics['rmse']:.3f} kWh")

        candidate_is_better = (
            candidate_metrics["rmse"]
            <= champion_metrics["rmse"]
        )

    # 4. Promouvoir ou rejeter la candidate
    if candidate_is_better:
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=candidate_version,
            key="validation_status",
            value="approved",
        )

        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_ALIAS,
            version=candidate_version,
        )

        print("Validation        : approved")
        print(f"New Champion      : version {candidate_version}")
        return

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=candidate_version,
        key="validation_status",
        value="rejected_not_better",
    )

    print("Validation        : rejected")
    print("Reason            : candidate is not better than Champion")

    raise RuntimeError(
        f"Candidate version {candidate_version} "
        "did not outperform the current Champion."
    )


def main() -> None:
    evaluate_model()


if __name__ == "__main__":
    main()