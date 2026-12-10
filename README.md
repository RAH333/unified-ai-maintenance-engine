# Unified AI Maintenance Engine (Scratch to Pro)

An end-to-end Industrial AI framework that unifies **Preventive Maintenance (PM)**, **Predictive Maintenance (PdM)**, and **Corrective Maintenance (CM)** into a single closed-loop system for manufacturing plants.

## How the Closed-Loop AI System Works
1. **Foundation (Preventive Maintenance):** Tracks machine run-hours, load factors, and dynamic servicing intervals.
2. **Core Intelligence (Predictive Maintenance):** Uses Machine Learning (**Isolation Forest** + **Random Forest Failure Classifier**) to detect early anomalies in vibration, temperature, and motor current, estimating Remaining Useful Life (RUL).
3. **Rapid Execution (Corrective Maintenance):** Uses NLP similarity matching (**TF-IDF + Cosine Similarity**) over historical repair logs to generate instant Root Cause Analysis (RCA) and spare-part recommendations when a fault is predicted or occurs.

## Project Architecture
- `config/plant_assets.json` – Equipment thresholds, run-hours, and criticality ratings.
- `data/historical_repair_logs.csv` – Historical technician logs for AI Corrective Maintenance retrieval.
- `src/data_simulator.py` – Generates realistic IoT telemetry (healthy, degrading, and critical states).
- `src/preventive_scheduler.py` – Dynamic run-hour and condition-adjusted PM scheduler.
- `src/predictive_ai_engine.py` – Multi-stage ML anomaly detector and RUL estimator.
- `src/corrective_assistant.py` – AI troubleshooting and RCA recommender from past logs.
- `src/unified_orchestrator.py` – Master pipeline linking PdM alerts directly to PM & CM actions.

## Quick Start
```bash
git clone https://github.com/RAH333/unified-ai-maintenance-engine.git
cd unified-ai-maintenance-engine
pip install -r requirements.txt
python -m src.unified_orchestrator
```

## How to Run & Push the Dashboard

Run these commands in your terminal inside unified-ai-maintenance-engine:
```bash
pip install streamlit
streamlit run app.py
```

Once you verify it opens in your browser (http://localhost:8501)



# unified-ai-maintenance-engine
This repository builds a complete, end-to-end AI Maintenance System from scratch to production level. It integrates Preventive Maintenance (PM), Predictive Maintenance (PdM), and Corrective Maintenance (CM) into one unified Python architecture so that live sensor predictions automatically update PM schedules and guide fast CM repairs.

```
unified-ai-maintenance-engine/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── plant_assets.json
├── data/
│   └── historical_repair_logs.csv
├── src/
│   ├── __init__.py
│   ├── data_simulator.py
│   ├── preventive_scheduler.py
│   ├── predictive_ai_engine.py
│   ├── corrective_assistant.py
│   └── unified_orchestrator.py
└── tests/
    └── test_pipeline.py
```
