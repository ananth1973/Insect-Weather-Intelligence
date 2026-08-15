#!/usr/bin/env python3
"""Train a RainNext15Min classifier using physical parameters and time only."""

from __future__ import annotations

import argparse
import glob
import json
from datetime import date, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


MODEL_LABEL = "physical_parameters"

FEATURE_COLUMNS = [
    "Lux",
    "Lux_delta_5",
    "Lux_delta_15",
    "Temperature",
    "Humidity",
    "Humidity_delta_15",
    "Pressure",
    "Pressure_delta_15",
    "Hour_sin",
    "Hour_cos",
]
TARGET_COLUMN = "RainNext15Min"
TIMESTAMP_COLUMN = "Timestamp"
LOCAL_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


def expand_inputs(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = [Path(match) for match in glob.glob(pattern)]
        if not matches and Path(pattern).is_file():
            matches = [Path(pattern)]
        paths.extend(matches)
    unique = sorted({path.resolve() for path in paths})
    if not unique:
        raise FileNotFoundError("No derived CSV files matched the supplied paths/patterns")
    return unique


def parse_timestamp_as_ist(value) -> pd.Timestamp:
    """Normalize offset-aware and timezone-free log timestamps to IST."""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT
    timestamp = pd.Timestamp(parsed)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(LOCAL_TIMEZONE)
    return timestamp.tz_convert(LOCAL_TIMEZONE)


def load_derived_file(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    required = [TIMESTAMP_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS]
    missing_columns = [column for column in required if column not in raw.columns]
    if missing_columns:
        raise ValueError(f"{path.name}: missing columns {missing_columns}")

    data = pd.DataFrame(
        {TIMESTAMP_COLUMN: raw[TIMESTAMP_COLUMN].map(parse_timestamp_as_ist)}
    )
    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(raw[column], errors="coerce")
    data[TARGET_COLUMN] = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")

    missing_after_conversion = data.isna().sum().astype(int).to_dict()
    data = data.dropna(subset=[TIMESTAMP_COLUMN, TARGET_COLUMN]).copy()
    invalid_targets = ~data[TARGET_COLUMN].isin([0, 1])
    if invalid_targets.any():
        values = sorted(data.loc[invalid_targets, TARGET_COLUMN].unique().tolist())
        raise ValueError(f"{path.name}: target must contain only 0/1; found {values}")
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    data = (
        data.sort_values(TIMESTAMP_COLUMN)
        .drop_duplicates(TIMESTAMP_COLUMN, keep="last")
        .reset_index(drop=True)
    )

    report = {
        "file": str(path),
        "raw_rows": int(len(raw)),
        "usable_rows": int(len(data)),
        "positive_rows": int(data[TARGET_COLUMN].sum()),
        "negative_rows": int((data[TARGET_COLUMN] == 0).sum()),
        "missing_after_numeric_conversion": missing_after_conversion,
    }
    return data, report


def safe_auc(metric_function, actual: pd.Series, probability: np.ndarray) -> float | None:
    if actual.nunique() < 2:
        return None
    return float(metric_function(actual, probability))


def metrics_at_threshold(
    actual: pd.Series, probability: np.ndarray, threshold: float
) -> dict:
    prediction = (probability >= threshold).astype(int)
    matrix = confusion_matrix(actual, prediction, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision_rain": float(precision_score(actual, prediction, zero_division=0)),
        "recall_rain": float(recall_score(actual, prediction, zero_division=0)),
        "f1_rain": float(f1_score(actual, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, prediction)),
        "false_alarms": int(matrix[0, 1]),
        "missed_rain_rows": int(matrix[1, 0]),
        "detected_rain_rows": int(matrix[1, 1]),
    }


def iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Invalid date {value!r}; use YYYY-MM-DD"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Train the {MODEL_LABEL} classifier for rain in the next 15 minutes"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help='Derived CSV paths or patterns, for example "logs/derived/*.csv"',
    )
    parser.add_argument(
        "--model-out",
        default=f"rain_model_{MODEL_LABEL}.joblib",
        help="Saved model filename",
    )
    parser.add_argument(
        "--report-out",
        default=f"rain_model_{MODEL_LABEL}_report.json",
        help="Training report filename",
    )
    parser.add_argument(
        "--predictions-out",
        default=f"rain_model_{MODEL_LABEL}_test_predictions.csv",
        help="Timestamp-level held-out test predictions CSV",
    )
    parser.add_argument(
        "--train-through",
        type=iso_date,
        default=date(2026, 8, 7),
        help="Use observations on or before this date for training (default: 2026-08-07)",
    )
    parser.add_argument(
        "--test-date",
        type=iso_date,
        default=date(2026, 8, 8),
        help="Use observations from this date only for testing (default: 2026-08-08)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Probability at or above which future rain is predicted (default: 0.50)",
    )
    parser.add_argument(
        "--final-fit-through",
        type=iso_date,
        help=(
            "After evaluating on --test-date, refit the saved deployment model using "
            "all observations on or before this date"
        ),
    )
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=3,
        help="Feature-importance shuffles per feature (default: 3; use 0 to skip)",
    )
    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be between 0 and 1")
    if args.test_date <= args.train_through:
        raise ValueError("--test-date must be later than --train-through")
    if args.permutation_repeats < 0:
        raise ValueError("--permutation-repeats cannot be negative")

    print("[1/6] Reading and validating derived CSV files...", flush=True)
    frames: list[pd.DataFrame] = []
    file_reports: list[dict] = []
    for path in expand_inputs(args.inputs):
        frame, report = load_derived_file(path)
        frames.append(frame)
        file_reports.append(report)

    data = (
        pd.concat(frames, ignore_index=True)
        .sort_values(TIMESTAMP_COLUMN)
        .reset_index(drop=True)
    )
    observation_dates = data[TIMESTAMP_COLUMN].dt.date
    train = data.loc[observation_dates <= args.train_through].copy()
    test = data.loc[observation_dates == args.test_date].copy()
    excluded = data.loc[
        (observation_dates > args.train_through)
        & (observation_dates != args.test_date)
    ].copy()
    if len(train) < 20:
        raise ValueError(
            f"Only {len(train)} training rows exist through {args.train_through}"
        )
    if len(test) < 5:
        raise ValueError(
            f"Only {len(test)} test rows exist on {args.test_date}; check the input files"
        )
    if test[TARGET_COLUMN].nunique() < 2:
        raise ValueError(
            "The test date must contain both dry and future-rain rows for the "
            "requested diagnostics"
        )
    if train[TARGET_COLUMN].nunique() < 2:
        raise ValueError(
            "The chronological training portion does not contain both dry and "
            "future-rain examples. Add more rainy-day data or move --train-through."
        )

    print(
        f"[2/6] Training evaluation model on {len(train):,} rows through "
        f"{args.train_through}...",
        flush=True,
    )
    pipeline = Pipeline(
        [
            (
                "prepare",
                ColumnTransformer(
                    [
                        (
                            MODEL_LABEL,
                            SimpleImputer(strategy="median", add_indicator=True),
                            FEATURE_COLUMNS,
                        )
                    ]
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=600,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])

    print(
        f"[3/6] Evaluating on {len(test):,} held-out rows from {args.test_date}...",
        flush=True,
    )
    probability = pipeline.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    prediction = (probability >= args.threshold).astype(int)
    actual = test[TARGET_COLUMN]
    matrix = confusion_matrix(actual, prediction, labels=[0, 1])
    metrics = {
        "threshold": float(args.threshold),
        "accuracy": float(accuracy_score(actual, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, prediction)),
        "precision_rain": float(
            precision_score(actual, prediction, zero_division=0)
        ),
        "recall_rain": float(recall_score(actual, prediction, zero_division=0)),
        "f1_rain": float(f1_score(actual, prediction, zero_division=0)),
        "roc_auc": safe_auc(roc_auc_score, actual, probability),
        "average_precision": safe_auc(
            average_precision_score, actual, probability
        ),
        "confusion_matrix": {
            "true_dry_predicted_dry": int(matrix[0, 0]),
            "true_dry_predicted_rain": int(matrix[0, 1]),
            "true_rain_predicted_dry": int(matrix[1, 0]),
            "true_rain_predicted_rain": int(matrix[1, 1]),
        },
    }

    threshold_values = sorted(
        {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, args.threshold}
    )
    threshold_analysis = [
        metrics_at_threshold(actual, probability, threshold)
        for threshold in threshold_values
    ]

    feature_importance = []
    if args.permutation_repeats:
        print(
            f"[4/6] Calculating permutation importance "
            f"({len(FEATURE_COLUMNS)} features x {args.permutation_repeats} repeats)...",
            flush=True,
        )
        permutation = permutation_importance(
            pipeline,
            test[FEATURE_COLUMNS],
            actual,
            scoring="average_precision",
            n_repeats=args.permutation_repeats,
            random_state=42,
            # Serial execution is more predictable on Windows and avoids nested
            # process/thread contention with the parallel Random Forest.
            n_jobs=1,
        )
        feature_importance = sorted(
            [
                {
                    "feature": feature,
                    "importance_mean": float(permutation.importances_mean[index]),
                    "importance_std": float(permutation.importances_std[index]),
                }
                for index, feature in enumerate(FEATURE_COLUMNS)
            ],
            key=lambda item: item["importance_mean"],
            reverse=True,
        )
    else:
        print("[4/6] Skipping permutation importance as requested...", flush=True)

    test_predictions = pd.DataFrame(
        {
            "Timestamp": test[TIMESTAMP_COLUMN].astype(str).to_numpy(),
            "Actual_RainNext15Min": actual.to_numpy(dtype=int),
            "Rain_probability": np.round(probability, 6),
            f"Predicted_at_threshold_{args.threshold:g}": prediction,
        }
    )
    test_predictions.to_csv(args.predictions_out, index=False)

    dry_probabilities = probability[actual.to_numpy() == 0]
    rain_probabilities = probability[actual.to_numpy() == 1]
    probability_summary = {
        "dry_rows": {
            "minimum": float(np.min(dry_probabilities)),
            "median": float(np.median(dry_probabilities)),
            "maximum": float(np.max(dry_probabilities)),
        },
        "rain_rows": {
            "minimum": float(np.min(rain_probabilities)) if len(rain_probabilities) else None,
            "median": float(np.median(rain_probabilities)) if len(rain_probabilities) else None,
            "maximum": float(np.max(rain_probabilities)) if len(rain_probabilities) else None,
        },
    }

    final_training_data = train
    if args.final_fit_through is not None:
        final_training_data = data.loc[
            observation_dates <= args.final_fit_through
        ].copy()
        if final_training_data[TARGET_COLUMN].nunique() < 2:
            raise ValueError(
                "The final-fit data does not contain both target classes"
            )
        print(
            f"[5/6] Refitting deployment model on {len(final_training_data):,} rows "
            f"through {args.final_fit_through}...",
            flush=True,
        )
        pipeline.fit(
            final_training_data[FEATURE_COLUMNS],
            final_training_data[TARGET_COLUMN],
        )
    else:
        print("[5/6] Keeping the evaluation fit as the deployment model...", flush=True)

    artifact = {
        "model": pipeline,
        "model_label": MODEL_LABEL,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "prediction_horizon_minutes": 15,
        "classification_threshold": float(args.threshold),
        "positive_class_meaning": "Visual rain begins within the next 15 minutes",
        "trained_through": str(final_training_data[TIMESTAMP_COLUMN].max()),
        "test_date": str(args.test_date),
        "sklearn_version": sklearn.__version__,
    }
    print("[6/6] Saving model, report, and timestamp-level predictions...", flush=True)
    joblib.dump(artifact, args.model_out)

    report = {
        "model_label": MODEL_LABEL,
        "model_type": "RandomForestClassifier",
        "features": FEATURE_COLUMNS,
        "files": file_reports,
        "total_rows": int(len(data)),
        "total_positive_rows": int(data[TARGET_COLUMN].sum()),
        "train_rows": int(len(train)),
        "train_positive_rows": int(train[TARGET_COLUMN].sum()),
        "test_rows": int(len(test)),
        "test_positive_rows": int(test[TARGET_COLUMN].sum()),
        "train_through_date": str(args.train_through),
        "test_date": str(args.test_date),
        "excluded_rows_outside_split": int(len(excluded)),
        "test_starts": str(test[TIMESTAMP_COLUMN].min()),
        "test_ends": str(test[TIMESTAMP_COLUMN].max()),
        "saved_model_fit_rows": int(len(final_training_data)),
        "saved_model_fit_positive_rows": int(
            final_training_data[TARGET_COLUMN].sum()
        ),
        "saved_model_fit_through": str(final_training_data[TIMESTAMP_COLUMN].max()),
        "metrics": metrics,
        "probability_summary": probability_summary,
        "threshold_analysis": threshold_analysis,
        "permutation_importance_average_precision": feature_importance,
        "test_predictions_file": str(Path(args.predictions_out).resolve()),
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved model: {Path(args.model_out).resolve()}")
    print(f"Saved report: {Path(args.report_out).resolve()}")
    print(f"Saved test predictions: {Path(args.predictions_out).resolve()}")


if __name__ == "__main__":
    main()
