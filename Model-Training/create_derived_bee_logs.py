#!/usr/bin/env python3
"""Create model-ready feature files from minute-level bee sensor logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_ALIASES = {
    "timestamp": ["Timestamp"],
    "bee_in": ["BeeIn over the last 1 minute"],
    "bee_out": ["BeeOut over the last 1 minute"],
    "lux": ["Lux"],
    "humidity": ["Humidity"],
    "pressure": ["Pressure"],
    "rain_visual": ["RainNow_Visual", "RainNow_visual"],
}

TRUE_RAIN_VALUES = {"1", "true", "yes", "y", "rain", "raining", "wet"}
FALSE_RAIN_VALUES = {
    "0",
    "false",
    "no",
    "n",
    "dry",
    "none",
    "clear",
    # The application emits UNKNOWN after a restart until the user sets the
    # visual rain state. For preprocessing purposes, the user has defined this
    # state as no visually observed rain.
    "unknown",
}


def resolve_columns(columns: list[str]) -> dict[str, str]:
    lookup = {str(column).strip().casefold(): column for column in columns}
    resolved: dict[str, str] = {}
    for role, aliases in REQUIRED_ALIASES.items():
        match = next(
            (lookup[alias.casefold()] for alias in aliases if alias.casefold() in lookup),
            None,
        )
        if match is None:
            raise ValueError(
                f"Missing {role!r}; tried {aliases}. Available columns: {columns}"
            )
        resolved[role] = match
    return resolved


def parse_visual_rain(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.casefold()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result.loc[normalized.isin(TRUE_RAIN_VALUES)] = True
    result.loc[normalized.isin(FALSE_RAIN_VALUES)] = False
    return result


def rolling_sum(values: pd.Series, timestamps: pd.Series, minutes: int) -> np.ndarray:
    """Sum values in (t - minutes, t], including the current minute."""
    indexed = pd.Series(
        values.to_numpy(dtype=float), index=pd.DatetimeIndex(timestamps)
    )
    return indexed.rolling(f"{minutes}min", min_periods=1).sum().to_numpy()


def outward_fraction(
    rolling_in: np.ndarray, rolling_out: np.ndarray
) -> np.ndarray:
    """Rolling BeeOut / (rolling BeeOut + rolling BeeIn)."""
    total = rolling_in + rolling_out
    return np.divide(
        rolling_out,
        total,
        out=np.full(len(total), np.nan, dtype=float),
        where=total != 0,
    )


def change_over_minutes(
    values: pd.Series | np.ndarray, timestamps: pd.Series, minutes: int
) -> np.ndarray:
    """Current value minus the value at exactly t - minutes."""
    numeric = np.asarray(values, dtype=float)
    time_index = pd.DatetimeIndex(timestamps)
    lookup = pd.Series(numeric, index=time_index)
    earlier = lookup.reindex(time_index - pd.Timedelta(minutes=minutes)).to_numpy()
    return numeric - earlier


def future_rain_target(
    rain: pd.Series, timestamps: pd.Series, minutes: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    """Return whether visual rain occurs in (t, t + minutes] and horizon validity."""
    times = timestamps.to_numpy(dtype="datetime64[ns]")
    rain_values = rain.astype(bool).to_numpy(dtype=int)
    prefix = np.r_[0, np.cumsum(rain_values)]
    starts = np.searchsorted(times, times, side="right")
    horizon_ends = times + np.timedelta64(minutes, "m")
    ends = np.searchsorted(times, horizon_ends, side="right")
    target = (prefix[ends] - prefix[starts] > 0).astype(int)
    complete_horizon = horizon_ends <= times[-1]
    return target, complete_horizon


def process_file(input_path: Path, output_path: Path) -> tuple[int, int, int]:
    raw = pd.read_csv(input_path)
    columns = resolve_columns(list(raw.columns))
    original_rows = len(raw)

    # Preserve all original columns while using parsed working columns for calculations.
    data = raw.copy()
    data["_timestamp"] = pd.to_datetime(data[columns["timestamp"]], errors="coerce")
    for role in ["bee_in", "bee_out", "lux", "humidity", "pressure"]:
        data[f"_{role}"] = pd.to_numeric(data[columns[role]], errors="coerce")
    data["_rain_visual"] = parse_visual_rain(data[columns["rain_visual"]])

    data = (
        data.dropna(subset=["_timestamp"])
        .sort_values("_timestamp")
        .drop_duplicates("_timestamp", keep="last")
        .reset_index(drop=True)
    )
    if data.empty:
        raise ValueError("No valid timestamps")
    if data[["_bee_in", "_bee_out"]].isna().any().any():
        raise ValueError("BeeIn or BeeOut contains missing/non-numeric values")
    if (data[["_bee_in", "_bee_out"]] < 0).any().any():
        raise ValueError("BeeIn and BeeOut cannot be negative")
    if data["_rain_visual"].isna().any():
        bad = data.loc[data["_rain_visual"].isna(), columns["rain_visual"]].unique()
        raise ValueError(f"Unrecognized visual-rain value(s): {bad.tolist()}")

    timestamp = data["_timestamp"]
    bee_in = data["_bee_in"]
    bee_out = data["_bee_out"]

    in_5 = rolling_sum(bee_in, timestamp, 5)
    in_15 = rolling_sum(bee_in, timestamp, 15)
    in_30 = rolling_sum(bee_in, timestamp, 30)
    out_5 = rolling_sum(bee_out, timestamp, 5)
    out_15 = rolling_sum(bee_out, timestamp, 15)
    out_30 = rolling_sum(bee_out, timestamp, 30)

    of_5 = outward_fraction(in_5, out_5)
    of_15 = outward_fraction(in_15, out_15)
    of_30 = outward_fraction(in_30, out_30)
    rain_target, complete_future = future_rain_target(
        data["_rain_visual"], timestamp, minutes=15
    )

    derived = pd.DataFrame(
        {
            "OF_5": np.round(of_5, 6),
            "OF_15": np.round(of_15, 6),
            "OF_30": np.round(of_30, 6),
            "OF15_delta_5": np.round(change_over_minutes(of_15, timestamp, 5), 6),
            "Activity_5": (in_5 + out_5).astype(int),
            "Activity_15": (in_15 + out_15).astype(int),
            "Activity_30": (in_30 + out_30).astype(int),
            "BeeIn_15": in_15.astype(int),
            "BeeOut_15": out_15.astype(int),
            "Lux_delta_5": change_over_minutes(data["_lux"], timestamp, 5),
            "Lux_delta_15": change_over_minutes(data["_lux"], timestamp, 15),
            "Humidity_delta_15": change_over_minutes(
                data["_humidity"], timestamp, 15
            ),
            "Pressure_delta_15": change_over_minutes(
                data["_pressure"], timestamp, 15
            ),
            "Hour_sin": np.sin(
                2
                * np.pi
                * (
                    timestamp.dt.hour
                    + timestamp.dt.minute / 60
                    + timestamp.dt.second / 3600
                )
                / 24
            ),
            "Hour_cos": np.cos(
                2
                * np.pi
                * (
                    timestamp.dt.hour
                    + timestamp.dt.minute / 60
                    + timestamp.dt.second / 3600
                )
                / 24
            ),
            "RainNext15Min": rain_target,
        }
    )

    original_column_names = list(raw.columns)
    output = pd.concat(
        [data[original_column_names].reset_index(drop=True), derived], axis=1
    )

    # Only dry rows with a fully observable future 15-minute interval are valid
    # prediction examples. Rows where rain is already happening are deliberately removed.
    currently_dry = ~data["_rain_visual"].astype(bool).to_numpy()
    valid_prediction_row = currently_dry & complete_future
    removed_raining = int((~currently_dry & complete_future).sum())
    output = output.loc[valid_prediction_row].reset_index(drop=True)
    output.to_csv(output_path, index=False, na_rep="")
    return original_rows, len(output), removed_raining


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create bee/weather features and a future visual-rain target."
    )
    parser.add_argument("log_directory", help="Directory containing raw log CSV files")
    parser.add_argument(
        "--output-subdirectory",
        default="derived",
        help="Subdirectory created inside the log directory (default: derived)",
    )
    args = parser.parse_args()

    log_directory = Path(args.log_directory)
    if not log_directory.is_dir():
        raise NotADirectoryError(f"Log directory not found: {log_directory}")
    output_directory = log_directory / args.output_subdirectory
    output_directory.mkdir(parents=True, exist_ok=True)

    input_files = sorted(log_directory.glob("*.csv"))
    if not input_files:
        raise FileNotFoundError(f"No CSV files found directly inside {log_directory}")

    completed = 0
    failed = 0
    for input_path in input_files:
        output_path = output_directory / f"{input_path.stem}_derived.csv"
        try:
            raw_rows, output_rows, removed_raining = process_file(
                input_path, output_path
            )
            completed += 1
            print(
                f"Created {output_path.name}: {output_rows}/{raw_rows} rows retained; "
                f"{removed_raining} currently-raining rows excluded"
            )
        except Exception as error:
            failed += 1
            print(f"SKIPPED {input_path.name}: {error}")

    print(f"\nFinished: {completed} file(s) created, {failed} file(s) skipped")
    print(f"Output directory: {output_directory.resolve()}")
    if completed == 0:
        raise RuntimeError("No derived files were created")


if __name__ == "__main__":
    main()
