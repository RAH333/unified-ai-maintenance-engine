"""Unit tests verifying Predictive, Preventive, and Corrective AI modules."""

from pathlib import Path
from src.data_simulator import generate_training_data
from src.predictive_ai_engine import PredictiveMaintenanceAI
from src.preventive_scheduler import PreventiveMaintenanceScheduler
from src.corrective_assistant import CorrectiveMaintenanceAssistant


def test_pdm_and_pm_integration():
    df = generate_training_data(n_samples=300)
    pdm = PredictiveMaintenanceAI()
    pdm.train(df)

    # Critical sensor spike should trigger risk_level == 2
    critical_sample = {"vibration_mm_s": 6.2, "temp_c": 82.0, "current_a": 19.0}
    result = pdm.predict_health(critical_sample)
    assert result["risk_level"] == 2
    assert result["anomaly_flag"] is True

    # PM scheduler should tighten maintenance interval
    scheduler = PreventiveMaintenanceScheduler()
    asset = {"asset_id": "TEST-01", "base_pm_interval_hours": 1000, "current_run_hours": 680}
    pm_out = scheduler.evaluate_pm_schedule(asset, result["risk_level"])
    assert pm_out["adjusted_pm_interval"] == 700
    assert pm_out["pm_due_soon"] is True


def test_cm_nlp_assistant():
    logs_path = Path(__file__).resolve().parent.parent / "data" / "historical_repair_logs.csv"
    assistant = CorrectiveMaintenanceAssistant(str(logs_path))
    rec = assistant.recommend_repair("Vacuum pump high vibration bearing noise")
    assert rec["matched_log_id"] == "LOG-101"
    assert "6205" in rec["required_spare_part"]
  
