#!/usr/bin/env python3
"""Read the latest raw log observation and emit a combined-model JSON forecast."""

from __future__ import annotations

import argparse
import json
from datetime import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


RAW_COLUMNS = {
    "timestamp": "Timestamp",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "pressure": "Pressure",
    "lux": "Lux",
    "bee_in": "BeeIn over the last 1 minute",
    "bee_out": "BeeOut over the last 1 minute",
}

EXPECTED_FEATURES = [
    "Lux", "Lux_delta_5", "Lux_delta_15", "Temperature", "Humidity",
    "Humidity_delta_15", "Pressure", "Pressure_delta_15", "OF_5", "OF_15",
    "OF_30", "OF15_delta_5",
    "Activity_5", "Activity_15", "Activity_30", "BeeIn_15", "BeeOut_15",
]


def emit(payload: dict) -> None:
    print(json.dumps(payload, indent=2, allow_nan=False))


def rolling_sum(values: pd.Series, timestamps: pd.Series, minutes: int) -> np.ndarray:
    indexed = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(timestamps))
    return indexed.rolling(f"{minutes}min", min_periods=1).sum().to_numpy()


def fraction(inward: np.ndarray, outward: np.ndarray) -> np.ndarray:
    total = inward + outward
    return np.divide(outward, total, out=np.full(len(total), np.nan), where=total != 0)


def exact_change(values: np.ndarray, timestamps: pd.Series, minutes: int) -> np.ndarray:
    index = pd.DatetimeIndex(timestamps)
    lookup = pd.Series(np.asarray(values, dtype=float), index=index)
    earlier = lookup.reindex(index - pd.Timedelta(minutes=minutes)).to_numpy()
    return np.asarray(values, dtype=float) - earlier


def calculate_latest_features(raw: pd.DataFrame) -> tuple[pd.Timestamp, dict, int]:
    missing = [column for column in RAW_COLUMNS.values() if column not in raw.columns]
    if missing:
        raise ValueError(f"Raw log is missing columns: {missing}")
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(raw[RAW_COLUMNS["timestamp"]], errors="coerce"),
        **{
            role: pd.to_numeric(raw[column], errors="coerce")
            for role, column in RAW_COLUMNS.items() if role != "timestamp"
        },
    })
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if data.empty:
        raise ValueError("Raw log contains no valid timestamped rows")
    if data[["bee_in", "bee_out"]].isna().any().any():
        raise ValueError("BeeIn or BeeOut contains missing/non-numeric values")

    timestamps = data["timestamp"]
    in5, in15, in30 = (rolling_sum(data["bee_in"], timestamps, n) for n in (5, 15, 30))
    out5, out15, out30 = (rolling_sum(data["bee_out"], timestamps, n) for n in (5, 15, 30))
    of5, of15, of30 = fraction(in5, out5), fraction(in15, out15), fraction(in30, out30)
    lux = data["lux"].to_numpy(dtype=float)
    humidity = data["humidity"].to_numpy(dtype=float)
    pressure = data["pressure"].to_numpy(dtype=float)
    latest = timestamps.iloc[-1]
    features = {
        "Lux": lux[-1],
        "Lux_delta_5": exact_change(lux, timestamps, 5)[-1],
        "Lux_delta_15": exact_change(lux, timestamps, 15)[-1],
        "Temperature": float(data["temperature"].iloc[-1]),
        "Humidity": humidity[-1],
        "Humidity_delta_15": exact_change(humidity, timestamps, 15)[-1],
        "Pressure": pressure[-1],
        "Pressure_delta_15": exact_change(pressure, timestamps, 15)[-1],
        "OF_5": of5[-1], "OF_15": of15[-1], "OF_30": of30[-1],
        "OF15_delta_5": exact_change(of15, timestamps, 5)[-1],
        "Activity_5": in5[-1] + out5[-1],
        "Activity_15": in15[-1] + out15[-1],
        "Activity_30": in30[-1] + out30[-1],
        "BeeIn_15": in15[-1], "BeeOut_15": out15[-1],
    }
    history_minutes = int((latest - timestamps.iloc[0]).total_seconds() // 60)
    return latest, features, history_minutes


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit a live next-15-minute rain forecast as JSON")
    parser.add_argument("--model", required=True, help="Combined model .joblib file")
    parser.add_argument("--log", required=True, help="Current raw daily log CSV")
    parser.add_argument("--start-time", default="06:30")
    parser.add_argument("--end-time", default="18:30")
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    if artifact.get("feature_columns") != EXPECTED_FEATURES:
        raise ValueError(f"Model is not the expected combined model; features are {artifact.get('feature_columns')}")
    latest, features, history_minutes = calculate_latest_features(pd.read_csv(Path(args.log)))
    start = time.fromisoformat(args.start_time)
    end = time.fromisoformat(args.end_time)
    current_time = latest.time().replace(tzinfo=None)
    base = {
        "timestamp": latest.isoformat(),
        "model": artifact.get("model_label", "combined_parameters_no_time"),
        "prediction_horizon_minutes": 15,
        "history_minutes_available": history_minutes,
    }
    if current_time < start or current_time > end:
        emit({**base, "status": "outside_prediction_window", "rain_probability": None, "rain_prediction": None})
        return
    # Rolling OF is mathematically undefined when there is no bee traffic, and
    # delta values can be absent across logger gaps. The trained pipeline has a
    # median imputer plus missing-value indicators specifically for these cases.
    # Only the current physical sensor readings must be present here.
    essential_features = ["Lux", "Temperature", "Humidity", "Pressure"]
    missing_essential = [
        name for name in essential_features if pd.isna(features[name])
    ]
    imputed_features = [
        name for name, value in features.items() if pd.isna(value)
    ]
    if history_minutes < 30 or missing_essential:
        emit({**base, "status": "insufficient_history", "missing_features": missing_essential, "rain_probability": None, "rain_prediction": None})
        return

    frame = pd.DataFrame([features], columns=EXPECTED_FEATURES)
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    threshold = float(artifact.get("classification_threshold", 0.5))
    emit({
        **base,
        "status": "prediction_available",
        "warmup_complete": True,
        "imputed_features": imputed_features,
        "rain_probability": round(probability, 6),
        "rain_prediction": bool(probability >= threshold),
        "threshold": threshold,
    })


if __name__ == "__main__":
    main()
