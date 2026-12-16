import numpy as np
import pandas as pd

from config import BP_LIMIT, READINGS_PER_DAY, SPO2_LIMIT
from core.data_generator import plans
from core.preprocessing import calendarize

HSS_FEATURES = (
    "today_heart_rate", "today_systolic_bp", "today_spo2", "min_spo2", "max_bp",
    "previous_hr", "previous_bp", "previous_spo2", "hr_change", "bp_change", "spo2_change",
    "today_risk", "recent_reading_count", "missing_readings", "spo2_trend_3d",
)
ESS_NUMERIC_FEATURES = ("sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_avg_7", "sales_avg_28",
                        "weekday", "weekend", "month", "planned_promotion", "known_event", "prior_stockouts")
ESS_FEATURES = ("flower_type", *ESS_NUMERIC_FEATURES)


def hss_features(clean):
    readings = clean.sort_values("timestamp").assign(date=lambda frame: frame["timestamp"].dt.normalize())
    readings["crossed"] = readings["spo2"].lt(SPO2_LIMIT) | readings["systolic_bp"].ge(BP_LIMIT)
    measurements = ["heart_rate", "systolic_bp", "spo2"]
    readings["complete_time"] = readings["timestamp"].where(readings[measurements].notna().all(axis=1))
    daily = readings.groupby(["patient_key", "date"]).agg(
        today_heart_rate=("heart_rate", "mean"), today_systolic_bp=("systolic_bp", "mean"),
        today_spo2=("spo2", "mean"), min_spo2=("spo2", "min"), max_bp=("systolic_bp", "max"),
        latest_heart_rate=("heart_rate", "last"), latest_systolic_bp=("systolic_bp", "last"),
        latest_spo2=("spo2", "last"),
        observed_count=("timestamp", "nunique"), complete_count=("complete_time", "nunique"),
        crossed=("crossed", "max"),
    )
    daily = calendarize(daily, "patient_key", daily.index.get_level_values("date").max())
    daily["today_risk"] = np.select(
        [daily["crossed"].eq(True), daily["complete_count"].ge(READINGS_PER_DAY)], [1.0, 0.0], default=np.nan
    )
    group = daily.groupby(level="patient_key")
    for short, column in zip(("hr", "bp", "spo2"), ("today_heart_rate", "today_systolic_bp", "today_spo2")):
        past = group[column].transform(lambda s: s.shift().rolling(7, min_periods=1).mean())
        daily[f"previous_{short}"] = past
        daily[f"{short}_change"] = daily[column] - past
    daily["recent_reading_count"] = group["observed_count"].transform(
        lambda s: s.rolling(7, min_periods=1).sum()
    )
    daily["missing_readings"] = daily["complete_count"].fillna(0).lt(READINGS_PER_DAY).astype(int)
    daily["spo2_trend_3d"] = daily["today_spo2"] - group["today_spo2"].shift(3)
    past_days = group["complete_count"].transform(lambda s: s.shift().gt(0).rolling(7, min_periods=1).sum())
    daily["eligible"] = daily["complete_count"].gt(0) & past_days.ge(3)
    daily["target"] = group["today_risk"].shift(-1)
    daily["target_date"] = daily.index.get_level_values("date") + pd.Timedelta(days=1)
    return daily.reset_index()


def ess_features(clean, known_schedule=False):
    daily = clean.set_index(["flower_type", "date"])[["units_sold", "stockout_flag"]]
    end = clean["date"].max() + pd.Timedelta(days=1)
    daily = calendarize(daily, "flower_type", end)
    group = daily.groupby(level="flower_type")
    for lag in (1, 7, 14):
        daily[f"sales_lag_{lag}"] = group["units_sold"].shift(lag)
    for window in (7, 28):
        daily[f"sales_avg_{window}"] = group["units_sold"].transform(
            lambda s: s.shift().rolling(window, min_periods=1).mean()
        )
    daily["prior_stockouts"] = group["stockout_flag"].transform(
        lambda s: s.shift().rolling(7, min_periods=1).mean()
    )
    dates = daily.index.get_level_values("date")
    daily["weekday"] = dates.day_of_week
    daily["weekend"] = (dates.day_of_week >= 5).astype(int)
    daily["month"] = dates.month
    daily["planned_promotion"] = 0
    daily["known_event"] = 0
    if known_schedule:
        for flower in group.groups:
            selected = daily.index.get_level_values("flower_type") == flower
            promotion, event = plans(dates[selected], flower)
            daily.loc[selected, "planned_promotion"] = promotion
            daily.loc[selected, "known_event"] = (event != "").astype(int)
    daily["target"] = daily["units_sold"]
    daily["target_date"] = dates
    return daily.reset_index()
