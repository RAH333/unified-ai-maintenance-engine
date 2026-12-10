"""Master Orchestrator combining Preventive, Predictive, and Corrective AI."""

import json
from pathlib import Path
from src.data_simulator import generate_training_data
from src.predictive_ai_engine import PredictiveMaintenanceAI
from src.preventive_scheduler import PreventiveMaintenanceScheduler
from src.corrective_assistant import CorrectiveMaintenanceAssistant


def build_symptom_text(asset_name: str, reading: dict, limits: dict) -> str:
    symptoms = [asset_name]
    if reading["vibration_mm_s"] > limits["max_vibration_mm_s"]:
        symptoms.append("high vibration and bearing noise")
    if reading["temp_c"] > limits["max_temp_c"]:
        symptoms.append("overheating temperature")
    if reading["current_a"] > limits["max_current_a"]:
        symptoms.append("high motor current overload")
    return " ".join(symptoms)


def run_unified_pipeline():
    base_dir = Path(__file__).resolve().parent.parent
    assets_path = base_dir / "config" / "plant_assets.json"
    logs_path = base_dir / "data" / "historical_repair_logs.csv"

    with open(assets_path, "r", encoding="utf-8") as f:
        assets = json.load(f)["assets"]

    # 1. Train Predictive AI Engine
    print("Training Unified Predictive Maintenance AI Engine...")
    train_df = generate_training_data()
    pdm_ai = PredictiveMaintenanceAI()
    pdm_ai.train(train_df)

    pm_scheduler = PreventiveMaintenanceScheduler()
    cm_assistant = CorrectiveMaintenanceAssistant(str(logs_path))

    # Simulated live IoT telemetry per asset
    live_telemetry = {
        "PECVD-PUMP-01": {"vibration_mm_s": 5.6, "temp_c": 77.5, "current_a": 17.8},
        "SCREEN-CONV-02": {"vibration_mm_s": 2.1, "temp_c": 51.0, "current_a": 11.2},
        "CHILLER-UNIT-01": {"vibration_mm_s": 3.8, "temp_c": 66.5, "current_a": 20.5},
    }

    print("\n=====================================================================")
    print("   UNIFIED AI MAINTENANCE REPORT (PdM -> PM -> CM CLOSED LOOP)")
    print("=====================================================================")

    for asset in assets:
        aid = asset["asset_id"]
        reading = live_telemetry[aid]

        # Step A: Predictive Maintenance Inference
        pdm_result = pdm_ai.predict_health(reading)

        # Step B: Dynamic Preventive Maintenance Adjustment
        pm_result = pm_scheduler.evaluate_pm_schedule(asset, pdm_result["risk_level"])

        print(f"\nAsset          : {asset['name']} ({aid}) [Criticality: {asset['criticality']}]")
        print(f"Live Sensors   : Vib={reading['vibration_mm_s']} mm/s | Temp={reading['temp_c']} C | Curr={reading['current_a']} A")
        print(f"PdM AI Status  : {pdm_result['status_label']} (Confidence: {pdm_result['confidence_pct']}%)")
        print(f"Estimated RUL  : ~{pdm_result['estimated_rul_hours']} operating hours")
        print(f"PM Schedule    : {pm_result['pm_priority']} (Due in {pm_result['remaining_hours_to_pm']} hrs)")

        # Step C: Trigger AI Corrective Assistant if Warning or Critical
        if pdm_result["risk_level"] >= 1:
            symptom_query = build_symptom_text(asset["name"], reading, asset["limits"])
            cm_plan = cm_assistant.recommend_repair(symptom_query)
            print("CM AI Guidance :")
            print(f"  -> Matched Log : {cm_plan['matched_log_id']} (Similarity: {cm_plan['similarity_score']})")
            print(f"  -> Root Cause  : {cm_plan['probable_root_cause']}")
            print(f"  -> Action Plan : {cm_plan['recommended_action']}")
            print(f"  -> Reserve Part: {cm_plan['required_spare_part']} (Est. MTTR: {cm_plan['expected_mttr_mins']} mins)")

        print("-" * 69)


if __name__ == "__main__":
    run_unified_pipeline()
  
