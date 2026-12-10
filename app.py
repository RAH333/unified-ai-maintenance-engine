"""
Interactive Streamlit Dashboard for the Unified AI Maintenance Engine.
Demonstrates real-time Predictive (PdM), Preventive (PM), and Corrective (CM) AI.
"""

import json
from pathlib import Path
import streamlit as st
from src.data_simulator import generate_training_data
from src.predictive_ai_engine import PredictiveMaintenanceAI
from src.preventive_scheduler import PreventiveMaintenanceScheduler
from src.corrective_assistant import CorrectiveMaintenanceAssistant
from src.unified_orchestrator import build_symptom_text


st.set_page_config(
    page_title="Unified AI Maintenance Engine",
    page_icon="⚙️",
    layout="wide",
)


@st.cache_resource
def load_system():
    """Trains the AI engine and loads configuration and historical repair logs once."""
    base_dir = Path(__file__).resolve().parent
    assets_path = base_dir / "config" / "plant_assets.json"
    logs_path = base_dir / "data" / "historical_repair_logs.csv"

    with open(assets_path, "r", encoding="utf-8") as f:
        assets = json.load(f)["assets"]

    train_df = generate_training_data(n_samples=600)
    pdm_ai = PredictiveMaintenanceAI()
    pdm_ai.train(train_df)

    pm_scheduler = PreventiveMaintenanceScheduler()
    cm_assistant = CorrectiveMaintenanceAssistant(str(logs_path))

    return assets, pdm_ai, pm_scheduler, cm_assistant


def main():
    st.title("⚙️ Unified AI Maintenance Engine (PM + PdM + CM)")
    st.markdown(
        "Simulate live IoT sensor telemetry to see how **Predictive Maintenance (PdM)** "
        "automatically tightens **Preventive Maintenance (PM)** schedules and triggers "
        "**Corrective Maintenance (CM)** Root Cause Analysis."
    )

    assets, pdm_ai, pm_scheduler, cm_assistant = load_system()
    asset_map = {f"{a['name']} ({a['asset_id']})": a for a in assets}

    # --- Sidebar: Asset Selection & Live Sensor Controls ---
    st.sidebar.header("1. Select Equipment")
    selected_label = st.sidebar.selectbox("Plant Asset", list(asset_map.keys()))
    asset = asset_map[selected_label]

    st.sidebar.markdown(
        f"**Criticality:** Category {asset['criticality']}  \n"
        f"**Current Run Hours:** {asset['current_run_hours']} hrs  \n"
        f"**Base PM Interval:** {asset['base_pm_interval_hours']} hrs"
    )

    st.sidebar.header("2. Live IoT Sensor Sliders")
    vib = st.sidebar.slider(
        "Vibration (mm/s)", min_value=0.5, max_value=8.0, value=2.2, step=0.1
    )
    temp = st.sidebar.slider(
        "Bearing Temperature (°C)", min_value=30.0, max_value=95.0, value=54.0, step=0.5
    )
    curr = st.sidebar.slider(
        "Motor Current (A)", min_value=5.0, max_value=25.0, value=13.8, step=0.2
    )

    # --- Run Unified Closed-Loop AI Inference ---
    reading = {"vibration_mm_s": vib, "temp_c": temp, "current_a": curr}
    pdm_result = pdm_ai.predict_health(reading)
    pm_result = pm_scheduler.evaluate_pm_schedule(asset, pdm_result["risk_level"])

    # --- Top KPI Metrics Row ---
    st.subheader(f"Live Diagnostics: {asset['name']}")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("PdM Health Status", pdm_result["status_label"])
    with col2:
        st.metric("AI Confidence", f"{pdm_result['confidence_pct']}%")
    with col3:
        st.metric("Estimated RUL", f"~{pdm_result['estimated_rul_hours']} hrs")
    with col4:
        st.metric(
            "PM Due In",
            f"{pm_result['remaining_hours_to_pm']} hrs",
            delta=pm_result["pm_priority"],
            delta_color="inverse" if pdm_result["risk_level"] > 0 else "normal",
        )

    st.divider()

    # --- Two-Column Closed-Loop Action Panel ---
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("📅 Dynamic Preventive Maintenance (PM)")
        st.info(
            f"**Schedule Priority:** `{pm_result['pm_priority']}`  \n"
            f"**Base PM Interval:** {asset['base_pm_interval_hours']} hrs  \n"
            f"**AI-Adjusted Interval:** {pm_result['adjusted_pm_interval']} hrs  \n"
            f"**PM Due Soon (≤48 hrs):** {'Yes' if pm_result['pm_due_soon'] else 'No'}"
        )

        st.markdown("**Active Threshold Limits:**")
        st.write(
            f"- Max Vibration: `{asset['limits']['max_vibration_mm_s']} mm/s`  \n"
            f"- Max Temperature: `{asset['limits']['max_temp_c']} °C`  \n"
            f"- Max Current: `{asset['limits']['max_current_a']} A`"
        )

    with right_col:
        st.subheader("🛠️ AI Corrective Maintenance (CM) Assistant")
        if pdm_result["risk_level"] == 0:
            st.success(
                "Equipment operating within healthy baseline. No corrective action required."
            )
        else:
            symptom_query = build_symptom_text(asset["name"], reading, asset["limits"])
            cm_plan = cm_assistant.recommend_repair(symptom_query)

            alert_fn = st.error if pdm_result["risk_level"] == 2 else st.warning
            alert_fn(
                f"**Matched Historical Log:** `{cm_plan['matched_log_id']}` "
                f"(Match Score: {cm_plan['similarity_score']})  \n"
                f"**Probable Root Cause:** {cm_plan['probable_root_cause']}  \n"
                f"**Recommended Action:** {cm_plan['recommended_action']}  \n"
                f"**Reserve Spare Part:** `{cm_plan['required_spare_part']}`  \n"
                f"**Estimated MTTR:** {cm_plan['expected_mttr_mins']} minutes"
            )


if __name__ == "__main__":
    main()
