"""Generates realistic IoT sensor datasets for training and live inference."""

import numpy as np
import pandas as pd


def generate_training_data(n_samples: int = 600, random_state: int = 42) -> pd.DataFrame:
    """Creates labeled sensor data across Healthy (0), Warning (1), and Critical (2) states."""
    rng = np.random.default_rng(random_state)

    # Healthy operating baseline (75% of dataset)
    n_healthy = int(n_samples * 0.75)
    healthy = pd.DataFrame({
        "vibration_mm_s": rng.normal(2.0, 0.3, n_healthy),
        "temp_c": rng.normal(52.0, 3.0, n_healthy),
        "current_a": rng.normal(13.5, 0.5, n_healthy),
        "health_state": 0,
    })

    # Early wear / Warning state (15% of dataset)
    n_warn = int(n_samples * 0.15)
    warning = pd.DataFrame({
        "vibration_mm_s": rng.normal(3.9, 0.4, n_warn),
        "temp_c": rng.normal(66.0, 2.5, n_warn),
        "current_a": rng.normal(15.8, 0.6, n_warn),
        "health_state": 1,
    })

    # Imminent breakdown / Critical state (10% of dataset)
    n_crit = n_samples - n_healthy - n_warn
    critical = pd.DataFrame({
        "vibration_mm_s": rng.normal(5.8, 0.6, n_crit),
        "temp_c": rng.normal(79.0, 3.5, n_crit),
        "current_a": rng.normal(18.5, 0.8, n_crit),
        "health_state": 2,
    })

    df = pd.concat([healthy, warning, critical], ignore_index=True)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
  
