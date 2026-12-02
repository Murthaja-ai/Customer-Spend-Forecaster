"""Contract tests for the agreed batch_forecast public API."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reference_single import calculate


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "batch_forecast.py"
if MODULE_PATH.exists():
    spec = importlib.util.spec_from_file_location("batch_forecast", MODULE_PATH)
    batch_forecast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_forecast)
else:
    batch_forecast = None

requires_implementation = pytest.mark.skipif(
    batch_forecast is None, reason="batch_forecast.py is not available yet"
)


@pytest.fixture
def valid_rows():
    return pd.DataFrame(
        {
            "customer_id": ["C-2", "C-1"],
            "active_duration_days": [360, 720],
            "avg_days_between_swipes": [0.3, 2.0],
            "frequency": [1200, 800],
            "monetary_sum": [75000.0, 50000.0],
            "monetary_mean": [62.5, 40.0],
            "monetary_max": [2500.0, 1000.0],
            "monetary_std": [150.0, 70.0],
            "source_note": ["first", "second"],
        }
    )


class Scaler:
    def transform(self, frame):
        return frame.to_numpy(dtype=float)


class KMeans:
    def predict(self, frame):
        return np.zeros(len(frame), dtype=int)


class XGB:
    def __init__(self, log_value=0.0):
        self.calls = 0
        self.last_frame = None
        self.log_value = log_value

    def predict(self, frame):
        self.calls += 1
        self.last_frame = frame.copy()
        return np.full(len(frame), self.log_value)


@pytest.fixture
def artifacts():
    xgb = XGB()
    return {
        "scaler": Scaler(),
        "kmeans": KMeans(),
        "persona_map": {0: "High-Value Loyal"},
        "xgb": xgb,
        "expected_features": [
            "active_duration_days", "avg_days_between_swipes", "frequency",
            "monetary_sum", "monetary_mean", "monetary_max", "monetary_std",
            "Seg_High-Value Loyal", "Seg_High Variability",
        ],
    }


def require_columns():
    assert batch_forecast is not None
    assert set(batch_forecast.REQUIRED_COLUMNS) == {
        "active_duration_days", "avg_days_between_swipes", "frequency",
        "monetary_sum", "monetary_mean", "monetary_max", "monetary_std",
    }
    return batch_forecast.REQUIRED_COLUMNS


@requires_implementation
def test_missing_required_columns_are_row_level_errors():
    required = require_columns()
    frame = pd.DataFrame([{c: 1 for c in required[:-1]}])
    _, errors, _ = batch_forecast.validate_batch(frame)
    assert len(errors) == 1
    assert "Missing required column(s): monetary_std." in errors.iloc[0]


@requires_implementation
def test_empty_frame_with_missing_headers_is_returned_without_exception(artifacts):
    """The upload UI reports missing headers and zero rows before forecasting."""
    frame = pd.DataFrame()
    numeric, errors, warnings = batch_forecast.validate_batch(frame)
    assert numeric.empty
    assert errors.empty
    assert warnings.empty
    # The upload-level missing-header check can identify every absent feature;
    # run_batch_forecast itself returns an empty result rather than raising.
    missing_columns = [
        column for column in batch_forecast.REQUIRED_COLUMNS
        if column not in frame.columns
    ]
    assert missing_columns == batch_forecast.REQUIRED_COLUMNS
    result = batch_forecast.run_batch_forecast(frame, artifacts)
    assert result.empty
    assert artifacts["xgb"].calls == 0


@requires_implementation
def test_empty_frame_with_all_headers_returns_empty_result(artifacts):
    frame = pd.DataFrame(columns=batch_forecast.REQUIRED_COLUMNS)
    result = batch_forecast.run_batch_forecast(frame, artifacts)
    assert result.empty
    assert "validation_errors" in result.columns
    assert "validation_warnings" in result.columns
    assert artifacts["xgb"].calls == 0


@requires_implementation
@pytest.mark.parametrize("bad", ["", "   ", "not-a-number", np.inf, -np.inf, -1])
def test_blank_nonnumeric_infinite_and_negative_values_are_invalid(valid_rows, bad):
    frame = valid_rows.iloc[[0]].copy()
    # Preserve blank and nonnumeric input as strings under pandas 3 instead of
    # allowing assignment into the inferred numeric dtype to coerce it first.
    frame["monetary_mean"] = frame["monetary_mean"].astype(object)
    frame.loc[frame.index[0], "monetary_mean"] = bad
    assert frame["monetary_mean"].dtype == object
    assert frame.loc[frame.index[0], "monetary_mean"] == bad
    _, errors, _ = batch_forecast.validate_batch(frame)
    assert bool(errors.iloc[0])


@requires_implementation
def test_zero_monetary_sum_is_invalid(valid_rows):
    frame = valid_rows.iloc[[0]].copy()
    frame.loc[frame.index[0], "monetary_sum"] = 0
    _, errors, _ = batch_forecast.validate_batch(frame)
    assert bool(errors.iloc[0])


@requires_implementation
@pytest.mark.parametrize("column", ["active_duration_days", "frequency"])
def test_fractional_integer_features_are_invalid(valid_rows, column):
    frame = valid_rows.iloc[[0]].copy()
    frame[column] = frame[column].astype(float)
    fractional_value = 360.5 if column == "active_duration_days" else 1200.5
    frame.loc[frame.index[0], column] = fractional_value
    numeric, errors, _ = batch_forecast.validate_batch(frame)
    assert numeric.loc[frame.index[0], column] == fractional_value
    assert "must be an integer" in errors.iloc[0]


@requires_implementation
@pytest.mark.parametrize(
    "updates",
    [
        {"monetary_mean": 80000},  # mean exceeds total
        {"monetary_mean": 3000},   # maximum is below mean
    ],
)
def test_existing_inconsistency_rules_are_errors(valid_rows, updates):
    frame = valid_rows.iloc[[0]].copy()
    for column, value in updates.items():
        frame.loc[frame.index[0], column] = value
    _, errors, _ = batch_forecast.validate_batch(frame)
    assert bool(errors.iloc[0])


@requires_implementation
def test_frequency_mean_consistency_rule_is_a_warning(valid_rows):
    frame = valid_rows.iloc[[0]].copy()
    frame.loc[frame.index[0], "frequency"] = 20000
    _, errors, warnings = batch_forecast.validate_batch(frame)
    assert not bool(errors.iloc[0])
    assert bool(warnings.iloc[0])


@requires_implementation
def test_extra_columns_ids_and_input_order_are_preserved(valid_rows, artifacts):
    result = batch_forecast.run_batch_forecast(valid_rows, artifacts)
    assert result["customer_id"].tolist() == ["C-2", "C-1"]
    assert result["source_note"].tolist() == ["first", "second"]


@requires_implementation
def test_invalid_rows_remain_with_empty_predictions_and_skip_model_calls(valid_rows, artifacts):
    frame = valid_rows.copy()
    frame.loc[1, "monetary_mean"] = 90000
    result = batch_forecast.run_batch_forecast(frame, artifacts)
    assert len(result) == 2
    invalid = result.iloc[1]
    assert pd.isna(invalid["persona"]) or invalid["persona"] == ""
    assert pd.isna(invalid["forecast_ratio"]) or invalid["forecast_ratio"] == ""
    assert artifacts["xgb"].calls == 1
    assert len(artifacts["xgb"].last_frame) == 1


@requires_implementation
def test_exactly_one_seg_persona_indicator_per_valid_row(valid_rows, artifacts):
    numeric, errors, _ = batch_forecast.validate_batch(valid_rows)
    valid_mask = errors.eq("")
    valid = numeric.loc[valid_mask]
    assert valid_mask.all()
    assert len(valid) == len(valid_rows)
    batch_forecast.predict_batch(valid, artifacts)
    assert artifacts["xgb"].calls == 1
    assert artifacts["xgb"].last_frame is not None
    indicators = artifacts["xgb"].last_frame.filter(regex=r"^Seg_")
    assert indicators.shape[1] > 0
    assert (indicators.eq(1).sum(axis=1) == 1).all()


@requires_implementation
@pytest.mark.parametrize(
    ("log_value", "expected_label"),
    [
        (-1.0, "\U0001F6A8 DECISION: Annualized spend is dropping. Trigger retention marketing immediately!"),
        (np.log(0.5), "\u2696\ufe0f DECISION: Annualized spending is predicted to remain stable. Monitor engagement."),
        (-0.5, "\U0001F4C8 DECISION: Annualized spend is growing. Offer premium upgrades!"),
    ],
)
def test_batch_prediction_matches_single_customer_calculation_and_label(
    valid_rows, artifacts, log_value, expected_label
):
    artifacts["xgb"].log_value = log_value
    result = batch_forecast.run_batch_forecast(valid_rows.iloc[[0]], artifacts)
    expected = calculate(log_value, 75000.0)
    assert result.loc[0, "forecast_ratio"] == pytest.approx(
        expected["forecast_ratio"], rel=1e-6, abs=1e-8
    )
    assert result.loc[0, "annualized_ratio"] == pytest.approx(
        expected["annualized_ratio"], rel=1e-6, abs=1e-8
    )
    assert result.loc[0, "recommendation"] == expected_label
    assert result.loc[0, "recommendation"] == expected["recommendation"]


@requires_implementation
def test_multiple_clusters_map_to_correct_persona_indicators_and_names(valid_rows, artifacts):
    class MultiClusterKMeans:
        def predict(self, frame):
            return np.array([0, 1], dtype=int)

    artifacts["kmeans"] = MultiClusterKMeans()
    artifacts["persona_map"] = {0: "High-Value Loyal", 1: "High Variability"}
    result = batch_forecast.run_batch_forecast(valid_rows, artifacts)

    assert result["persona"].tolist() == ["High-Value Loyal", "High Variability"]
    indicators = artifacts["xgb"].last_frame.filter(regex=r"^Seg_")
    assert indicators.columns.tolist() == ["Seg_High-Value Loyal", "Seg_High Variability"]
    assert indicators.to_numpy().tolist() == [[1.0, 0.0], [0.0, 1.0]]


@requires_implementation
def test_invalid_first_row_keeps_valid_predictions_aligned(valid_rows, artifacts):
    class FrequencyXGB(XGB):
        def predict(self, frame):
            self.calls += 1
            self.last_frame = frame.copy()
            return frame["frequency"].to_numpy(dtype=float) / 1000

    frame = pd.concat(
        [valid_rows.iloc[[0]], valid_rows.iloc[[0]], valid_rows.iloc[[1]]],
        ignore_index=True,
    )
    frame.loc[0, "monetary_mean"] = 90000
    artifacts["xgb"] = FrequencyXGB()
    result = batch_forecast.run_batch_forecast(frame, artifacts)

    assert result["customer_id"].tolist() == frame["customer_id"].tolist()
    assert result.loc[0, "validation_errors"]
    assert pd.isna(result.loc[0, "forecast_ratio"])
    assert result.loc[1:, "forecast_ratio"].tolist() == pytest.approx(
        [np.exp(1.2), np.exp(0.8)], rel=1e-6, abs=1e-8
    )
    assert artifacts["xgb"].calls == 1
    assert artifacts["xgb"].last_frame["frequency"].tolist() == [1200, 800]


@requires_implementation
@pytest.mark.parametrize(
    ("column", "value"),
    [("frequency", 2501), ("monetary_sum", 250001)],
)
def test_extrapolation_thresholds_warn_without_validation_error(valid_rows, column, value):
    frame = valid_rows.iloc[[0]].copy()
    frame[column] = value
    _, errors, warnings = batch_forecast.validate_batch(frame)

    assert not errors.iloc[0]
    assert "exceeds historical training limits" in warnings.iloc[0]
