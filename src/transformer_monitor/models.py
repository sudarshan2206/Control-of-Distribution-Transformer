"""Model training, comparison, persistence, and inference."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from transformer_monitor.data import TARGET_COLUMN, make_training_data


def _available_models(seed: int, training_rows: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ),
        "support_vector_machine": SVC(
            probability=True, class_weight="balanced", random_state=seed
        ),
        "knn": KNeighborsClassifier(n_neighbors=min(5, training_rows)),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "adaboost": AdaBoostClassifier(n_estimators=100, random_state=seed),
    }


def _pipeline(classifier: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def train_and_compare(
    frame: pd.DataFrame,
    output_dir: str | Path,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.2,
    seed: int = 21,
) -> pd.DataFrame:
    """Fit the notebook's classifier family and save the best evaluated model."""
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5.")

    features, target = make_training_data(frame, target_column=target_column)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=seed,
            stratify=target,
        )
    except ValueError as exc:
        raise ValueError(
            "Could not create a stratified train/test split. Provide more rows "
            "for each target class or choose a larger test_size."
        ) from exc

    model_set = _available_models(seed, len(x_train))
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    reports: dict[str, dict[str, Any]] = {}
    matrices: dict[str, list[list[int]]] = {}

    for name, classifier in model_set.items():
        model = _pipeline(classifier)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        results.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_test, prediction)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
                "f1_macro": float(f1_score(y_test, prediction, average="macro")),
                "fault_recall": float(
                    recall_score(y_test, prediction, pos_label=1, zero_division=0)
                ),
            }
        )
        fitted_models[name] = model
        reports[name] = classification_report(
            y_test, prediction, output_dict=True, zero_division=0
        )
        matrices[name] = confusion_matrix(y_test, prediction, labels=[0, 1]).tolist()

    comparison = pd.DataFrame(results).sort_values(
        ["f1_macro", "fault_recall", "accuracy"],
        ascending=False,
        ignore_index=True,
    )
    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted_models[best_name]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": best_model,
        "feature_columns": features.columns.tolist(),
        "target_column": target_column,
        "model_name": best_name,
        "classes": [int(value) for value in best_model.classes_],
        "seed": seed,
    }
    joblib.dump(artifact, destination / "mog_a_classifier.joblib")
    comparison.to_csv(destination / "model_comparison.csv", index=False)
    metrics = {
        "target_column": target_column,
        "test_size": test_size,
        "seed": seed,
        "test_rows": len(x_test),
        "train_rows": len(x_train),
        "best_model": best_name,
        "selection_metric": "macro F1, then fault recall, then accuracy",
        "models": reports,
        "confusion_matrices": matrices,
    }
    with (destination / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
    return comparison


def load_model(path: str | Path) -> dict[str, Any]:
    """Load a persisted classifier artifact and validate its structure."""
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    required_keys = {"pipeline", "feature_columns", "target_column", "model_name"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
        raise ValueError(f"Invalid transformer model artifact: {artifact_path}")
    return artifact


def predict_frame(
    frame: pd.DataFrame, artifact: dict[str, Any]
) -> pd.DataFrame:
    """Predict MOG_A status and fault probability for sensor rows."""
    columns = artifact["feature_columns"]
    missing_columns = [column for column in columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            "Prediction input is missing required sensor features: "
            + ", ".join(missing_columns)
        )

    features = frame.loc[:, columns].copy()
    for column in columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    if features.isna().all(axis=1).any():
        row_numbers = (np.flatnonzero(features.isna().all(axis=1).to_numpy()) + 1).tolist()
        raise ValueError(
            "Prediction rows have no usable sensor values (1-based row numbers): "
            + ", ".join(map(str, row_numbers))
        )

    pipeline = artifact["pipeline"]
    predictions = pipeline.predict(features).astype(int)
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    fault_index = classes.index(1)
    probabilities = pipeline.predict_proba(features)[:, fault_index]
    return pd.DataFrame(
        {
            artifact["target_column"] + "_prediction": predictions,
            "fault_probability": probabilities.astype(float),
            "status": np.where(predictions == 1, "FAULT", "NORMAL"),
        },
        index=frame.index,
    )

