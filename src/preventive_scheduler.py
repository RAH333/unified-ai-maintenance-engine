"""Dynamic Preventive Maintenance (PM) Scheduler adjusted by AI health risk."""

from typing import Dict, Any


class PreventiveMaintenanceScheduler:
    """Computes dynamic PM due status by combining run-hours with AI health scores."""

    def evaluate_pm_schedule(self, asset: Dict[str, Any], ai_risk_level: int) -> Dict[str, Any]:
        base_interval = asset["base_pm_interval_hours"]
        run_hours = asset["current_run_hours"]

        # AI Ripple Effect: Tighten PM interval if predictive model detects early wear
        if ai_risk_level == 2:
            adjusted_interval = int(base_interval * 0.70)
            priority = "IMMEDIATE_SHUTDOWN_PM"
        elif ai_risk_level == 1:
            adjusted_interval = int(base_interval * 0.85)
            priority = "EXPEDITED_PM"
        else:
            adjusted_interval = base_interval
            priority = "ROUTINE_PM"

        remaining_hours = max(0, adjusted_interval - run_hours)
        is_due = remaining_hours <= 48

        return {
            "asset_id": asset["asset_id"],
            "run_hours": run_hours,
            "adjusted_pm_interval": adjusted_interval,
            "remaining_hours_to_pm": remaining_hours,
            "pm_due_soon": is_due,
            "pm_priority": priority,
        }
      
