import pandas as pd

from agents.prediction_agent import PredictionAgent
from core.data_generator import hss_sample
from core.evaluation import classification
from core.feature_engineering import HSS_FEATURES, hss_features
from models.hss_model import prepare


def patient_days(patient="synthetic", days=10):
    index = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame({
        "patient_key": patient,
        "timestamp": index.repeat(3) + pd.to_timedelta([7, 14, 21] * days, unit="h"),
        "heart_rate": 70, "systolic_bp": 121.0, "spo2": 96.0,
    })


def test_reproducible_hss(hss_raw):
    candidate, evidence = hss_sample()
    assert candidate.equals(hss_raw)
    assert evidence["pre_issue_rows"] == 40 * 91 * 3


def test_risk_thresholds_at_boundaries():
    data = patient_days()
    data.loc[0:2, "spo2"] = 92
    data.loc[3, "spo2"] = 91.99
    data.loc[6, "systolic_bp"] = 160
    data.loc[9, "systolic_bp"] = 159.99
    daily = hss_features(data)
    assert list(daily["today_risk"][:4]) == [0, 1, 1, 0]
    assert list(daily["target"][:3]) == [1, 1, 0]


def test_missing_days_and_readings_remain_unknown():
    data = patient_days()
    data.loc[6, "spo2"] = None
    daily = hss_features(data.drop(index=[3, 4, 5]))
    assert pd.isna(daily.loc[0, "target"])
    assert pd.isna(daily.loc[1, "target"])
    assert pd.isna(daily.loc[2, "today_risk"])
    assert daily.loc[1, "missing_readings"] == 1


def test_latest_reading_is_distinct_from_daily_mean():
    data = patient_days()
    data.loc[0:2, "heart_rate"] = [66, 70, 80]
    daily = hss_features(data.iloc[::-1])
    assert daily.loc[0, "latest_heart_rate"] == 80
    assert daily.loc[0, "today_heart_rate"] == 72


def test_patient_isolation_and_future_reading_leakage():
    anchor = patient_days("a")
    unrelated = patient_days("b").assign(heart_rate=200)
    before = hss_features(anchor)
    anchor.loc[15:, "heart_rate"] = 180
    anchor.loc[15:, "spo2"] = 90
    combined = hss_features(pd.concat([anchor, unrelated])).query("patient_key == 'a'")
    pd.testing.assert_frame_equal(combined[list(HSS_FEATURES)].iloc[:5].reset_index(drop=True),
                                  before[list(HSS_FEATURES)].iloc[:5].reset_index(drop=True))
    assert combined.iloc[4]["target"] == 1


def test_stable_and_deteriorating_synthetic_features(hss_raw):
    _, data, _ = prepare(hss_raw)
    assert data["target"].value_counts().get(0, 0) > 100
    assert data["target"].value_counts().get(1, 0) > 10
    assert (data["spo2_change"] < -1).any()
    assert (data["spo2_change"].abs() < .1).any()


def test_single_class_fails_clearly(hss_raw):
    agent = PredictionAgent(None)
    data = hss_raw.assign(heart_rate=70, systolic_bp=115, spo2=98)
    result = agent.run_pipeline("HSS", data)
    assert result["status"] == "failed"
    assert "both positive and negative" in result["warnings"][0]


def test_hss_forecast_and_threshold_metrics(trained):
    state = trained.models["HSS"]
    assert state.split["cutoff"] == "2026-10-31"
    assert state.split["train_end"] < state.split["test_start"]
    assert len(trained.results["HSS"]["predictions"]) == 40
    high = trained.refresh("HSS", {"threshold": 1})
    assert all(row["RiskPrediction"] is None or row["RiskPrediction"] == 0 for row in high["predictions"])
    low = trained.refresh("HSS", {"threshold": 0})
    assert all(row["RiskPrediction"] is None or row["RiskPrediction"] == 1 for row in low["predictions"])
    assert all(0 <= row["RiskProbability"] <= 1 for row in low["predictions"] if row["RiskProbability"] is not None)
    assert {row["PredictionDate"] for row in low["predictions"]} == {"2026-12-01"}
    assert sum(row["ReviewPriority"] == "Insufficient data" for row in low["predictions"]) == 2
    expected = classification(state.test["target"], state.test["probability"] >= 0, state.test["probability"])
    assert low["model_metrics"]["False positives"] == expected["False positives"]
    assert low["model_metrics"]["Recall"] == expected["Recall"]
    assert trained.models["HSS"] is state
