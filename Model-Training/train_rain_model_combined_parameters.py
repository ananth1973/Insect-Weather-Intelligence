#!/usr/bin/env python3
"""Train RainNext15Min using combined physical, time, and bee features."""

from __future__ import annotations

import train_rain_model_physical_parameters as trainer


trainer.MODEL_LABEL = "combined_parameters_no_time"
trainer.FEATURE_COLUMNS = [
    "Lux",
    "Lux_delta_5",
    "Lux_delta_15",
    "Temperature",
    "Humidity",
    "Humidity_delta_15",
    "Pressure",
    "Pressure_delta_15",
    "OF_5",
    "OF_15",
    "OF_30",
    "OF15_delta_5",
    "Activity_5",
    "Activity_15",
    "Activity_30",
    "BeeIn_15",
    "BeeOut_15",
]


if __name__ == "__main__":
    trainer.main()
