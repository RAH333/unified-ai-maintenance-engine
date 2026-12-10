"""Hybrid Predictive Maintenance (PdM) Engine using Isolation Forest & Random Forest."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier


class PredictiveMaintenanceAI:
    """Detects anomalies, classifies severity, and estimates Remaining Useful Life (RUL)."""

    FEATURES = ["vibration_mm_s", "temp_c", "current_a"]

    def __init__(self, random_state: int = 42):
        self.anomaly_detector = IsolationForest(
            n_estimators=120, contamination=0.12, random_state=random_state
        )
        self.fault_classifier = RandomForestClassifier(
            n_estimators=120, max_depth=6, random_state=random_state
        )
        self.is_trained = False

    def train(self, training_df: pd.DataFrame) -> None:
        X = training_df[self.FEATURES]
        y = training_df["health_state"]

        # Fit unsupervised anomaly detector on healthy baseline rows
        healthy_X = training_df[training_df["health_state"] == 0][self.FEATURES]
        self.anomaly_detector.fit(healthy_X)

        # Fit supervised classifier across Healthy (0), Warning (1), Critical (2)
        self.fault_classifier.fit(X, y)
        self.is_trained = True

    def predict_health(self, sensor_reading: dict) -> dict:
        if not self.is_trained:
            raise RuntimeError("PredictiveMaintenanceAI must be trained before inference.")

        sample = pd.DataFrame([sensor_reading])[self.FEATURES]
        is_anomaly = int(self.anomaly_detector.predict(sample)[0]) == -1
        risk_level = int(self.fault_classifier.predict(sample)[0])
        probabilities = self.fault_classifier.predict_proba(sample)[0]

        # Estimate Remaining Useful Life (RUL) in operating hours
        failure_prob = float(probabilities[1] * 0.5 + probabilities[2] * 1.0)
        estimated_rul_hours = max(4, int(round((1.0 - failure_prob) * 500)))

        labels = {0: "HEALTHY", 1: "WARNING (EARLY WEAR)", 2: "CRITICAL (FAULT IMMINENT)"}
        return {
            "anomaly_flag": is_anomaly,
            "risk_level": risk_level,
            "status_label": labels[risk_level],
            "confidence_pct": round(float(np.max(probabilities)) * 100, 1),
            "estimated_rul_hours": estimated_rul_hours,
        }
      
