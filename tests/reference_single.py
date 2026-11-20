"""Verified reference for the single-customer math currently in app.py.

Keep this independent of the Streamlit UI so batch tests can compare results
without importing app.py (which loads model artifacts and starts the UI).
"""

import math


PERSONA_DESCRIPTIONS = {
    "High-Value Loyal": "Elite spenders with high loyalty and massive transaction volumes.",
    "High Variability": "Erratic spenders with massive spikes in transaction amounts.",
    "Engaged Regulars": "Highly frequent, stable, and reliable daily users.",
    "Moderate Casual": "Average users with occasional, moderate-value transactions.",
    "Low Engagement": "Infrequent users with lower overall spend and engagement.",
}


def decision_label(annualized_ratio):
    """Return the exact recommendation category selected by app.py's rules."""
    if annualized_ratio < 0.95:
        return "\U0001F6A8 DECISION: Annualized spend is dropping. Trigger retention marketing immediately!"
    if annualized_ratio > 1.05:
        return "\U0001F4C8 DECISION: Annualized spend is growing. Offer premium upgrades!"
    return "\u2696\ufe0f DECISION: Annualized spending is predicted to remain stable. Monitor engagement."


def calculate(log_ratio, monetary_sum):
    """Reproduce app.py's calculations from XGBoost log output and spend."""
    forecast_ratio = math.exp(log_ratio)
    six_month_spend = forecast_ratio * monetary_sum
    annual_spend = six_month_spend * 2
    annualized_ratio = annual_spend / monetary_sum
    growth_pct = (annualized_ratio - 1.0) * 100
    return {
        "forecast_ratio": forecast_ratio,
        "annualized_ratio": annualized_ratio,
        "six_month_spend": six_month_spend,
        "annual_spend": annual_spend,
        "growth_pct": growth_pct,
        "recommendation": decision_label(annualized_ratio),
    }
