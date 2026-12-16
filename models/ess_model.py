import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from config import ESS_CUTOFF, MAE_IMPROVEMENT, SEED
from core.data_validator import add_gap, validate
from core.evaluation import improvement, regression
from core.feature_engineering import ESS_FEATURES, ESS_NUMERIC_FEATURES, ess_features
from core.preprocessing import chronological

CONFIGURATION = "Median imputation, one-hot encoding, random forest (50 trees, depth ≤10, leaf ≥3, seed=42)"
ESS_OUTPUT = ["FlowerType", "ForecastDate", "PreviousDaySales", "PreviousWeekSales", "AverageSevenDaySales",
              "BaselineForecast", "MLForecast", "AvailableStock", "SafetyStock", "RecommendedOrder",
              "PotentialShortage", "StockoutLimitation", "InventorySource"]


@dataclass
class ESSModel:
    model: object
    report: dict
    split: dict
    history: pd.DataFrame
    test: pd.DataFrame
    forecast: pd.DataFrame


def prepare(source, config):
    clean, report = validate("ESS", source)
    daily = ess_features(clean, known_schedule=config.get("known_schedule", False))
    old = daily["date"].lt(daily["date"].max())
    missing_days = int(old.sum()) - len(clean)
    add_gap(report, "ESS", "Missing sales dates", missing_days,
            "Calendar lags and histories are incomplete.", "Insert calendar gaps without filling sales with zero.")
    missing_baseline = old & daily["target"].notna() & daily["sales_lag_7"].isna()
    add_gap(report, "ESS", "Missing weekly baseline / insufficient history", missing_baseline.sum(),
            "No like-for-like baseline is available.", "Exclude from the common training and evaluation population.")
    report["excluded_supervised_rows"] = int((old & ~(daily["target"].notna() & daily["sales_lag_7"].notna())).sum())
    if not config.get("known_schedule", False):
        report["warnings"].append("Calendar promotions and event features are disabled for uploads without verified plans.")
    report["actions_taken"] = [item["HandlingStrategy"] for item in report["gaps"] if item["AffectedRows"]]
    return daily, report


def train(prepared, config):
    data, report = prepared
    eligible = data.loc[data["target"].notna() & data["sales_lag_7"].notna()]
    train_set, test_set, split = chronological(eligible, ESS_CUTOFF, "2026-11-30", 10, report)
    columns = ColumnTransformer([
        ("numerical", SimpleImputer(strategy="median", keep_empty_features=True), list(ESS_NUMERIC_FEATURES)),
        ("flower", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["flower_type"]),
    ])
    model = make_pipeline(columns, RandomForestRegressor(n_estimators=50, max_depth=10, min_samples_leaf=3,
                                                         random_state=SEED, n_jobs=-1))
    features = train_set[list(ESS_FEATURES)]
    try:
        model.fit(features, train_set["target"])
    except PermissionError:
        # Restricted Windows runtimes can disallow the pipes used by joblib's thread pool.
        model.set_params(randomforestregressor__n_jobs=1)
        model.fit(features, train_set["target"])
        report["warnings"].append("Restricted worker access required serial model training.")
    test = test_set[["flower_type", "target_date", "target", "sales_lag_7"]].copy()
    test["model"] = np.maximum(0, model.predict(test_set[list(ESS_FEATURES)]))
    forecast = data.loc[data["date"].eq(data["date"].max())].copy()
    scoreable = forecast["sales_avg_28"].notna() & forecast["flower_type"].isin(train_set["flower_type"])
    forecast["model"] = np.nan
    if scoreable.any():
        forecast.loc[scoreable, "model"] = np.maximum(0, model.predict(forecast.loc[scoreable, list(ESS_FEATURES)]))
    if (~scoreable).any():
        report["warnings"].append("Some products lack recent sales or were absent from training. Forecasts are unavailable for those products.")
    history = data.loc[data["date"].lt(data["date"].max()), ["date", "flower_type", "units_sold"]]
    return ESSModel(model, report, split, history, test, forecast)


def evaluate(state, _threshold):
    model = regression(state.test["target"], state.test["model"])
    baseline = regression(state.test["target"], state.test["sales_lag_7"])
    model[MAE_IMPROVEMENT] = improvement(baseline["MAE"], model["MAE"])
    return model, baseline


def predict(state, inputs):
    inventory = inputs.get("inventory", {})
    safety = inputs.get("safety_stock", 0)
    source = inputs.get("inventory_source", "User-entered")
    rows = []
    for _, product in state.forecast.iterrows():
        name = product["flower_type"]
        available = inventory.get(name)
        forecast = product["model"]
        calculable = available is not None and pd.notna(forecast)
        order = max(0, math.ceil(forecast + safety - available)) if calculable else None
        shortage = max(0, math.ceil(forecast - available)) if calculable else None
        stockouts = product["prior_stockouts"]
        limitation = ("Recent stockouts can hide unmet demand" if stockouts > 0 else
                      "Recent stockout status unknown" if pd.isna(stockouts) else
                      "Observed sales can understate demand")
        rows.append(dict(zip(ESS_OUTPUT, [
            name, product["date"].date().isoformat(), product["sales_lag_1"], product["sales_lag_7"],
            product["sales_avg_7"], product["sales_lag_7"], forecast, available, safety, order,
            shortage, limitation, source if available is not None else "Inventory required",
        ])))
    return rows
