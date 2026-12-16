import pandas as pd

from core.data_generator import ess_sample
from core.evaluation import improvement, regression
from core.feature_engineering import ESS_FEATURES, ess_features


def test_reproducible_ess_and_weekend_sales(ess_raw):
    candidate, evidence = ess_sample()
    assert candidate.equals(ess_raw)
    assert evidence["pre_issue_rows"] == 2796
    days = pd.to_datetime(candidate["date"])
    assert candidate.loc[days.dt.day_of_week >= 5, "units_sold"].mean() > candidate.loc[
        days.dt.day_of_week < 5, "units_sold"].mean()


def test_calendar_lags_and_same_day_sales_excluded():
    history = pd.DataFrame({"flower_type": ["Rose"] * 4, "date": pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-08"]),
        "units_sold": [1, 2, 4, 8], "stockout_flag": [0, 1, 0, 1]})
    old = ess_features(history).set_index("date")
    today = pd.Timestamp("2026-01-08")
    assert old.loc[today, "sales_lag_7"] == 1
    assert pd.isna(old.loc[today, "sales_lag_1"])
    assert old.loc[today, "sales_avg_7"] == 7 / 3
    history.loc[3, ["units_sold", "stockout_flag"]] = [500, 0]
    new = ess_features(history).set_index("date")
    pd.testing.assert_series_equal(old.loc[today, list(ESS_FEATURES)], new.loc[today, list(ESS_FEATURES)])
    assert new.loc[today, "target"] == 500


def test_ess_zero_wape_and_improvement():
    assert regression([0, 0], [1, 1])["WAPE (%)"] is None
    assert improvement(0, 1) is None


def test_forecast_split_and_stock_updates(trained):
    before = trained.models["ESS"]
    assert before.split["cutoff"] == "2026-09-01"
    assert before.split["train_end"] < before.split["test_start"]
    stock = trained.refresh("ESS", {"inventory": {"Rose": 10000, "Marigold": 0}, "safety_stock": 2})
    assert stock["model_metrics"]["Testing rows"] == len(before.test)
    rows = {row["FlowerType"]: row for row in stock["predictions"]}
    assert rows["Rose"]["RecommendedOrder"] == 0
    assert rows["Marigold"]["RecommendedOrder"] >= 0
    assert all(row["MLForecast"] >= 0 for row in rows.values())
    assert {row["ForecastDate"] for row in rows.values()} == {"2026-12-01"}
    assert rows["Lily"]["RecommendedOrder"] is None
    assert trained.models["ESS"] is before
