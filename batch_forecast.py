"""Batch customer spend forecasts using the application's saved model artifacts."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "active_duration_days",
    "avg_days_between_swipes",
    "frequency",
    "monetary_sum",
    "monetary_mean",
    "monetary_max",
    "monetary_std",
]

OUTPUT_COLUMNS = [
    "persona",
    "forecast_ratio",
    "estimated_6_month_spending",
    "estimated_annualized_spending",
    "annualized_ratio",
    "recommendation",
    "validation_errors",
    "validation_warnings",
]

RECOMMENDATION_DECLINE = (
    "\U0001F6A8 DECISION: Annualized spend is dropping. Trigger retention marketing immediately!"
)
RECOMMENDATION_GROWTH = (
    "\U0001F4C8 DECISION: Annualized spend is growing. Offer premium upgrades!"
)
RECOMMENDATION_STABLE = (
    "\u2696\ufe0f DECISION: Annualized spending is predicted to remain stable. Monitor engagement."
)

def load_artifacts(model_dir="models") -> dict:
    """Load the existing scaler, segmenter, persona map and forecast model."""
    model_path = Path(model_dir)
    return {
        "scaler": joblib.load(model_path / "clv_scaler.joblib"),
        "kmeans": joblib.load(model_path / "clv_kmeans_model.joblib"),
        "persona_map": joblib.load(model_path / "persona_map.joblib"),
        "xgb": joblib.load(model_path / "future_spend_xgboost_model.joblib"),
        "expected_features": joblib.load(
            model_path / "predictive_feature_columns.joblib"
        ),
    }


def _append_message(messages: pd.Series, index, message: str) -> None:
    current = messages.at[index]
    messages.at[index] = f"{current}; {message}" if current else message


def validate_batch(df):
    """Return model-ready numeric columns and row-level errors and warnings."""
    errors = pd.Series("", index=df.index, dtype=object, name="validation_errors")
    warnings = pd.Series("", index=df.index, dtype=object, name="validation_warnings")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    numeric_df = pd.DataFrame(index=df.index, columns=REQUIRED_COLUMNS, dtype=float)
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            numeric_df[column] = np.nan
        else:
            original = df[column]
            numeric = pd.to_numeric(original, errors="coerce")
            numeric_df[column] = numeric

            for index in df.index[original.isna()]:
                _append_message(errors, index, f"Missing value in '{column}'.")
            invalid = original.notna() & numeric.isna()
            for index in df.index[invalid]:
                _append_message(errors, index, f"'{column}' must be numeric.")
            non_finite = numeric.notna() & ~np.isfinite(numeric.astype(float))
            for index in df.index[non_finite]:
                _append_message(errors, index, f"'{column}' must be finite.")

    if missing_columns:
        message = "Missing required column(s): " + ", ".join(missing_columns) + "."
        for index in df.index:
            _append_message(errors, index, message)

    finite_rows = np.isfinite(numeric_df).all(axis=1)
    nonnegative_columns = [column for column in REQUIRED_COLUMNS if column not in {
        "active_duration_days", "frequency"
    }]
    for column in nonnegative_columns:
        invalid = finite_rows & (numeric_df[column] < 0)
        for index in numeric_df.index[invalid]:
            _append_message(errors, index, f"'{column}' cannot be negative.")

    for column in ("active_duration_days", "frequency"):
        finite_values = numeric_df[column].notna() & np.isfinite(numeric_df[column])
        below_minimum = finite_values & (numeric_df[column] < 1)
        for index in numeric_df.index[below_minimum]:
            _append_message(errors, index, f"'{column}' must be at least 1.")
        fractional = finite_values & (numeric_df[column] % 1 != 0)
        for index in numeric_df.index[fractional]:
            _append_message(errors, index, f"'{column}' must be an integer.")

    zero_spend = finite_rows & (numeric_df["monetary_sum"] == 0)
    for index in numeric_df.index[zero_spend]:
        _append_message(errors, index, "'monetary_sum' must be greater than zero.")

    valid_for_consistency = finite_rows & ~zero_spend
    invalid_mean = valid_for_consistency & (
        numeric_df["monetary_mean"] > numeric_df["monetary_sum"]
    )
    for index in numeric_df.index[invalid_mean]:
        _append_message(
            errors,
            index,
            "Average transaction cannot exceed Total Spend.",
        )

    invalid_max = valid_for_consistency & (
        numeric_df["monetary_max"] < numeric_df["monetary_mean"]
    )
    for index in numeric_df.index[invalid_max]:
        _append_message(
            errors,
            index,
            "Max transaction must be greater than or equal to Average transaction.",
        )

    unusual_frequency = valid_for_consistency & (
        numeric_df["frequency"] * numeric_df["monetary_mean"]
        > numeric_df["monetary_sum"] * 10
    )
    for index in numeric_df.index[unusual_frequency]:
        _append_message(
            warnings,
            index,
            "The combination of Frequency and Average Transaction seems highly unusual compared to Total Spend. Please verify.",
        )

    extrapolation = finite_rows & (
        (numeric_df["frequency"] > 2500) | (numeric_df["monetary_sum"] > 250000)
    )
    for index in numeric_df.index[extrapolation]:
        _append_message(
            warnings,
            index,
            "Input exceeds historical training limits; the model is extrapolating and predictions may carry higher variance.",
        )

    return numeric_df, errors, warnings


def predict_batch(valid_df, artifacts) -> pd.DataFrame:
    """Predict personas and six-month forecast ratios for validated rows."""
    if valid_df.empty:
        return pd.DataFrame(index=valid_df.index, columns=["persona", "forecast_ratio"])

    scaler_features = list(getattr(artifacts["scaler"], "feature_names_in_", REQUIRED_COLUMNS))
    if scaler_features != REQUIRED_COLUMNS:
        raise ValueError(
            "The saved scaler feature order does not match REQUIRED_COLUMNS."
        )

    scaled = artifacts["scaler"].transform(valid_df.loc[:, REQUIRED_COLUMNS])
    scaled_df = pd.DataFrame(scaled, index=valid_df.index, columns=REQUIRED_COLUMNS)
    cluster_ids = artifacts["kmeans"].predict(scaled_df)
    persona_map = artifacts["persona_map"]
    try:
        personas = [persona_map[cluster_id] for cluster_id in cluster_ids]
    except KeyError as exc:
        raise ValueError(f"No persona mapping exists for cluster {exc.args[0]!r}.") from exc

    expected_features = list(artifacts["expected_features"])
    if len(expected_features) != len(set(expected_features)):
        raise ValueError("Saved XGBoost feature columns contain duplicates.")
    seg_columns = [column for column in expected_features if column.startswith("Seg_")]
    model_input = pd.DataFrame(
        0.0, index=valid_df.index, columns=expected_features
    )
    for column in REQUIRED_COLUMNS:
        if column in model_input.columns:
            model_input[column] = valid_df[column]

    for index, persona in zip(valid_df.index, personas):
        persona_column = f"Seg_{persona}"
        if persona_column not in seg_columns:
            raise ValueError(
                f"Persona {persona!r} cannot be represented by the saved XGBoost feature columns."
            )
        model_input.at[index, persona_column] = 1.0

    if not model_input.loc[:, seg_columns].eq(1.0).sum(axis=1).eq(1).all():
        raise ValueError("Could not set exactly one Seg_ persona indicator for every row.")

    log_ratios = artifacts["xgb"].predict(model_input)
    forecast_ratios = np.exp(log_ratios)
    return pd.DataFrame(
        {"persona": personas, "forecast_ratio": forecast_ratios},
        index=valid_df.index,
    )


def run_batch_forecast(df, artifacts) -> pd.DataFrame:
    """Validate input, predict valid rows and retain all source rows and columns."""
    collisions = [column for column in OUTPUT_COLUMNS if column in df.columns]
    if collisions:
        raise ValueError(
            "Input contains reserved output column name(s), which cannot be preserved "
            "alongside generated results: " + ", ".join(collisions)
        )

    numeric_df, errors, warnings = validate_batch(df)
    output = df.copy()
    for column in OUTPUT_COLUMNS:
        output[column] = pd.Series(pd.NA, index=df.index, dtype=object)
    output["validation_errors"] = errors
    output["validation_warnings"] = warnings

    valid_mask = errors.eq("")
    if not valid_mask.any():
        return output

    valid_numeric = numeric_df.loc[valid_mask]
    predictions = predict_batch(valid_numeric, artifacts)
    output.loc[valid_mask, "persona"] = predictions["persona"]
    output.loc[valid_mask, "forecast_ratio"] = predictions["forecast_ratio"]

    six_month_spending = (
        predictions["forecast_ratio"] * valid_numeric["monetary_sum"]
    )
    annualized_spending = six_month_spending * 2
    annualized_ratio = annualized_spending / valid_numeric["monetary_sum"]
    recommendations = np.where(
        annualized_ratio < 0.95,
        RECOMMENDATION_DECLINE,
        np.where(
            annualized_ratio > 1.05,
            RECOMMENDATION_GROWTH,
            RECOMMENDATION_STABLE,
        ),
    )

    output.loc[valid_mask, "estimated_6_month_spending"] = six_month_spending
    output.loc[valid_mask, "estimated_annualized_spending"] = annualized_spending
    output.loc[valid_mask, "annualized_ratio"] = annualized_ratio
    output.loc[valid_mask, "recommendation"] = recommendations
    return output
