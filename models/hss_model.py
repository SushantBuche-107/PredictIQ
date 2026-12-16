from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import HSS_CUTOFF, READINGS_PER_DAY, SEED
from core.data_validator import DataError, add_gap
from core.evaluation import classification
from core.explanations import hss_trends
from core.feature_engineering import HSS_FEATURES, hss_features
from core.preprocessing import chronological
from security.security_validator import protect_hss, validate_training_boundary

CONFIGURATION = "Median imputation, standard scaling, balanced logistic regression (max_iter=1000, seed=42)"
HSS_OUTPUT = ["PseudonymousPatientId", "PredictionDate", "LatestHeartRate", "LatestSystolicBP",
              "LatestSpO2", "SpO2Trend", "BPTrend", "RiskProbability", "RiskPrediction", "ReviewPriority",
              "ContributingTrends", "RecommendedAction", "DataQualityStatus"]


@dataclass
class HSSModel:
    model: object
    report: dict
    security: dict
    split: dict
    history: pd.DataFrame
    test: pd.DataFrame
    forecast: pd.DataFrame


def prepare(source):
    protected = protect_hss(source)
    data = hss_features(protected.cleaned)
    report = protected.report
    add_gap(report, "HSS", "Sensitive input records", report["total_rows"],
            "Identity and measurements require protection.", "Encrypt raw records and pseudonymize identifiers.")
    add_gap(report, "HSS", "Missing device reading days", data["observed_count"].isna().sum(),
            "Calendar histories have gaps.", "Keep missing dates without inventing measurements.")
    missing_slots = (READINGS_PER_DAY - data["observed_count"].fillna(0)).clip(lower=0).sum()
    add_gap(report, "HSS", "Missing expected reading slots", missing_slots,
            "Daily coverage is below the exercise schedule.", "Keep missing slots without inventing measurements.",
            limitation="Affected count measures reading slots rather than source rows.")
    add_gap(report, "HSS", "Insufficient patient-day history", (~data["eligible"]).sum(),
            "Too little information for scoring.", "Require a complete reading today and three prior complete-reading days within seven days.")
    historical = data["target_date"].le(data["date"].max())
    add_gap(report, "HSS", "Missing next-day risk labels", (historical & data["target"].isna()).sum(),
            "Next-day outcomes cannot be established.", "Exclude unknown labels from supervised evaluation.",
            limitation="A negative outcome requires three complete readings with no crossing.")
    report["excluded_supervised_rows"] = int((historical & ~(
        data["eligible"] & data["today_risk"].notna() & data["target"].notna())).sum())
    return protected, data, report


def train(prepared, config):
    protected, data, report = prepared
    eligible = data.loc[data["eligible"] & data["today_risk"].notna() & data["target"].notna()]
    train_set, test_set, split = chronological(eligible, HSS_CUTOFF, "2026-11-30", 5, report)
    if train_set["target"].nunique() < 2:
        raise DataError("HSS training needs both positive and negative next-day outcomes.", report)
    features = train_set[list(HSS_FEATURES)]
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))
    security = validate_training_boundary(protected, features, HSS_FEATURES, log_path=config["log_path"])
    model.fit(features, train_set["target"].astype(int))
    test = test_set[["target_date", "target", "today_risk"]].copy()
    test["probability"] = model.predict_proba(test_set[list(HSS_FEATURES)])[:, 1]
    if test["target"].nunique() < 2:
        report["warnings"].append("The HSS holdout has one outcome class. ROC-AUC is unavailable.")
    forecast = data.loc[data["date"].eq(data["date"].max())].copy()
    scoreable = forecast["eligible"]
    forecast["probability"] = np.nan
    if scoreable.any():
        forecast.loc[scoreable, "probability"] = model.predict_proba(forecast.loc[scoreable, list(HSS_FEATURES)])[:, 1]
    report["actions_taken"] = [item["HandlingStrategy"] for item in report["gaps"] if item["AffectedRows"]]
    history = data[["patient_key", "date", "today_heart_rate", "today_systolic_bp", "today_spo2"]]
    return HSSModel(model, report, security, split, history, test, forecast)


def evaluate(state, threshold):
    actual = state.test["target"].to_numpy(dtype=int)
    scores = state.test["probability"].to_numpy()
    persistence = state.test["today_risk"].to_numpy(dtype=int)
    return classification(actual, scores >= threshold, scores), classification(actual, persistence, persistence)


def predict(state, inputs):
    threshold = inputs["threshold"]
    rows = []
    for _, patient in state.forecast.sort_values("probability", ascending=False, na_position="last").iterrows():
        scored = pd.notna(patient["probability"])
        flagged = scored and patient["probability"] >= threshold
        priority = "Review recommended" if flagged else "Not flagged" if scored else "Insufficient data"
        action = "Clinician review" if flagged else "" if scored else "Data verification"
        quality = "Insufficient recent data" if not scored else "Incomplete daily readings" if patient["missing_readings"] else "Sufficient"
        rows.append(dict(zip(HSS_OUTPUT, [
            patient["patient_key"], patient["target_date"].date().isoformat(),
            patient["latest_heart_rate"], patient["latest_systolic_bp"], patient["latest_spo2"],
            patient["spo2_change"], patient["bp_change"],
            float(patient["probability"]) if scored else None, int(flagged) if scored else None,
            priority, hss_trends(patient), action, quality,
        ])))
    return rows
