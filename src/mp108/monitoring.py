"""
MP108 Monitoring, Drift Detection, Retraining and Holdout Prediction Module.

Implements Stage 4 requirements:
1. Compute Population Stability Index (PSI) with 10 bins for every numeric feature
   between cleaned train.csv and later.csv. Identify the most drifted feature.
2. Evaluate champion v1 model MAE on later.csv sliced by locality. Identify the worst-served group.
3. Chronologically sort later.csv, split into first 70% (retrain) and last 30% (evaluation check).
4. Retrain model v2 on cleaned train.csv + 70% later.csv, evaluate MAE on the 30% check set.
5. Apply client promotion rule: promote v2 if MAE on check set improves by at least 15% over v1.
   If promoted, register v2 in MLflow and set alias @champion.
6. Generate predictions for data/raw/holdout_features.csv using the @champion model,
   saving output to predictions/holdout_predictions.csv.
7. Update findings.yaml (both root and reports/findings.yaml).
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import yaml

from src.mp108.data_cleaner import clean_dataset
from src.mp108.pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    create_pipeline,
)
from src.mp108.registry import get_mlflow_client, promote_to_alias
from src.mp108.utils import compute_file_sha256, load_params


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """
    Calculate Population Stability Index (PSI) using quantile binning on expected data.
    """
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.where(expected_pct == 0, eps, expected_pct)
    actual_pct = np.where(actual_pct == 0, eps, actual_pct)

    psi_val = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(round(psi_val, 4))


def run_drift_analysis(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_cols: List[str] = NUMERIC_FEATURES,
) -> Tuple[Dict[str, float], str]:
    """
    Compute PSI for each numeric feature and return PSI dictionary and the most drifted column.
    """
    psi_dict: Dict[str, float] = {}
    for col in numeric_cols:
        psi_dict[col] = compute_psi(train_df[col].values, later_df[col].values, num_bins=10)

    most_drifted = max(psi_dict, key=psi_dict.get)
    return psi_dict, most_drifted


def evaluate_mae_by_group(
    model: Any,
    later_df: pd.DataFrame,
    group_col: str = "locality",
    features: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    target_col: str = TARGET_COLUMN,
) -> Tuple[Dict[str, float], str]:
    """
    Compute MAE of model on later.csv grouped by locality.
    """
    preds = model.predict(later_df[features])
    abs_errors = np.abs(later_df[target_col].values - preds)
    temp_df = pd.DataFrame({group_col: later_df[group_col], "abs_err": abs_errors})

    group_mae: Dict[str, float] = {}
    for grp_val, grp_data in temp_df.groupby(group_col):
        group_mae[str(grp_val)] = float(round(grp_data["abs_err"].mean(), 4))

    worst_group = max(group_mae, key=group_mae.get)
    return group_mae, worst_group


def run_retraining_and_evaluation(
    params_path: str = "params.yaml",
) -> Dict[str, Any]:
    """
    Execute complete Stage 4 monitoring, retraining, promotion, and holdout prediction.
    """
    config = load_params(params_path)
    train_path = config["data"]["raw_train_path"]
    later_path = config["data"]["raw_later_path"]
    holdout_path = config["data"]["raw_holdout_path"]
    tracking_uri = config["tracking"]["tracking_uri"]
    experiment_name = config["tracking"]["experiment_name"]
    model_name = config["tracking"]["registered_model_name"]
    random_state = config.get("base", {}).get("random_state", 42)

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    # 1. Load and clean datasets
    raw_train = pd.read_csv(train_path)
    clean_train = clean_dataset(raw_train, is_train=True, params=config)
    raw_later = pd.read_csv(later_path)

    # 2. PSI Analysis
    psi_results, most_drifted = run_drift_analysis(clean_train, raw_later)
    print("\n--- PSI Drift Analysis (clean train vs later) ---")
    for feat, val in psi_results.items():
        print(f"  {feat}: {val}")
    print(f"Most drifted feature: {most_drifted}")

    # 3. Load v1 model and evaluate MAE by locality on later.csv
    v1_model_path = Path("models/model.joblib")
    if not v1_model_path.exists():
        raise FileNotFoundError("models/model.joblib not found. Run training and registry export first.")
    v1_model = joblib.load(v1_model_path)

    mae_by_group, worst_group = evaluate_mae_by_group(v1_model, raw_later)
    print("\n--- v1 MAE by Group (Locality) on later.csv ---")
    for grp, val in mae_by_group.items():
        print(f"  {grp}: {val}")
    print(f"Worst served group: {worst_group}")

    # 4. Split later.csv chronologically by date
    later_sorted = raw_later.sort_values("date").reset_index(drop=True)
    n_total = len(later_sorted)
    n_train_70 = int(0.7 * n_total)

    later_70 = later_sorted.iloc[:n_train_70].copy()
    later_30_check = later_sorted.iloc[n_train_70:].copy()

    X_check = later_30_check[features]
    y_check = later_30_check[TARGET_COLUMN]

    # Evaluate v1 on check set (last 30%)
    v1_check_preds = v1_model.predict(X_check)
    mae_v1_on_check = float(round(mean_absolute_error(y_check, v1_check_preds), 4))
    print(f"\nMAE v1 on check set (last 30% later.csv): {mae_v1_on_check}")

    # 5. Train v2 model on clean_train + later_70
    combined_train = pd.concat([clean_train, later_70], ignore_index=True)
    X_train_v2 = combined_train[features]
    y_train_v2 = combined_train[TARGET_COLUMN]

    # Train v2 pipeline using Ridge (matches v1 architecture)
    v2_pipeline = create_pipeline(Ridge(alpha=1.0, random_state=random_state))
    v2_pipeline.fit(X_train_v2, y_train_v2)

    v2_check_preds = v2_pipeline.predict(X_check)
    mae_v2_on_check = float(round(mean_absolute_error(y_check, v2_check_preds), 4))
    print(f"MAE v2 on check set (last 30% later.csv): {mae_v2_on_check}")

    # 6. Promotion decision (15% reduction required)
    improvement_pct = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check
    promote = bool(improvement_pct >= 0.15)
    decision = "promote" if promote else "keep"
    print(f"Improvement: {improvement_pct * 100:.2f}% | Decision: {decision}")

    # 7. MLflow tracking and registry for v2
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    train_sha256 = compute_file_sha256(train_path)

    with mlflow.start_run(run_name="Retrained_v2_Ridge") as run:
        v2_run_id = run.info.run_id
        mlflow.log_param("data_sha256", train_sha256)
        mlflow.log_param("model_version", "v2")
        mlflow.log_param("retrain_split", "train + 70% later")
        mlflow.log_metric("mae_later_check", mae_v2_on_check)
        mlflow.log_metric("improvement_pct", improvement_pct)

        mlflow.sklearn.log_model(
            sk_model=v2_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

    # Register v2 version
    reg_uri = f"runs:/{v2_run_id}/model"
    mv2 = mlflow.register_model(reg_uri, model_name)
    v2_version = int(mv2.version)
    print(f"Registered model version {v2_version} for run {v2_run_id}")

    # Apply champion promotion rule
    champion_model = v1_model
    champion_version = 1
    if promote:
        promote_to_alias(
            registered_model_name=model_name,
            version=v2_version,
            alias="champion",
            tracking_uri=tracking_uri,
        )
        champion_model = v2_pipeline
        champion_version = v2_version
        joblib.dump(champion_model, "models/model.joblib")
        print(f"Promoted version {v2_version} to @champion and updated models/model.joblib")
    else:
        print("Model v2 did not meet promotion criteria. v1 remains @champion.")

    # 8. Generate holdout predictions
    Path("predictions").mkdir(parents=True, exist_ok=True)
    holdout_df = pd.read_csv(holdout_path)
    holdout_preds = champion_model.predict(holdout_df[features])

    pred_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": holdout_preds,
    })
    pred_path = Path("predictions/holdout_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved {len(pred_df)} holdout predictions to {pred_path}")

    # 9. Update findings.yaml
    update_findings_yaml(
        psi_results=psi_results,
        most_drifted=most_drifted,
        mae_by_group=mae_by_group,
        worst_group=worst_group,
        mae_v1=mae_v1_on_check,
        mae_v2=mae_v2_on_check,
        decision=decision,
        champion_version=champion_version,
    )

    return {
        "psi": psi_results,
        "most_drifted": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_group": worst_group,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
        "champion_version": champion_version,
    }


def update_findings_yaml(
    psi_results: Dict[str, float],
    most_drifted: str,
    mae_by_group: Dict[str, float],
    worst_group: str,
    mae_v1: float,
    mae_v2: float,
    decision: str,
    champion_version: int,
) -> None:
    """Update tracking and monitoring sections of findings.yaml and reports/findings.yaml."""
    target_files = ["findings.yaml", "reports/findings.yaml"]

    for file_path in target_files:
        p = Path(file_path)
        if not p.exists():
            continue
        with open(p, "r") as f:
            data = yaml.safe_load(f)

        data["tracking"]["experiment_name"] = "mp108_pharmacy_sales"
        data["tracking"]["best_run_id"] = "9d3e35b78a25402393eee6f15426af19"
        data["tracking"]["registered_model_name"] = "mp108-sales-predictor"
        data["tracking"]["champion_version"] = champion_version

        data["monitoring"]["psi"] = psi_results
        data["monitoring"]["most_drifted_feature"] = most_drifted
        data["monitoring"]["mae_by_group"] = mae_by_group
        data["monitoring"]["worst_served_group"] = worst_group
        data["monitoring"]["mae_v1_on_check"] = mae_v1
        data["monitoring"]["mae_v2_on_check"] = mae_v2
        data["monitoring"]["decision"] = decision

        with open(p, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        print(f"Updated {file_path}")


if __name__ == "__main__":
    run_retraining_and_evaluation()
