import numpy as np
import pandas as pd

HSS_REQUIRED = ("patient_id", "timestamp", "heart_rate", "systolic_bp", "spo2")
ESS_REQUIRED = ("date", "flower_type", "units_sold")
MEASUREMENTS = {
    "heart_rate": (20, 260), "systolic_bp": (40, 300), "diastolic_bp": (20, 200),
    "spo2": (40, 100), "glucose": (15, 1000), "steps": (0, 100_000), "age": (0, 120),
}
INVENTORY = ("opening_stock", "closing_stock", "units_wasted")
ESS_NUMERIC = {"units_sold": (0, np.inf), "price": (0, np.inf), "promotion": (0, 1),
               "stockout_flag": (0, 1), **dict.fromkeys(INVENTORY, (0, np.inf))}
GAP_COLUMNS = ["UseCase", "DataGap", "AffectedRows", "BusinessImpact", "HandlingStrategy",
               "RecordsRemoved", "RecordsRetained", "RemainingLimitation"]


class DataError(ValueError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def add_gap(report, case, gap, count, impact, handling, removed=0, limitation=""):
    count = int(count)
    report["gaps"].append(dict(zip(GAP_COLUMNS, [
        case, gap, count, impact, handling, int(removed), count - int(removed), limitation,
    ])))
    if count:
        report["warnings"].append(f"{gap}: {count:,}.")


def cleaned_text(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def dates(series):
    source = cleaned_text(series).mask(
        lambda s: ~s.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])", na=False)
    )
    return pd.to_datetime(source, errors="coerce", format="mixed", utc=True).dt.tz_convert(None)


def validate(case, source):
    hss = case == "HSS"
    required, rules = (HSS_REQUIRED, MEASUREMENTS) if hss else (ESS_REQUIRED, ESS_NUMERIC)
    report = dict(total_rows=len(source), valid_rows=0, duplicate_rows=0, missing_values=0,
                  invalid_values=0, warnings=[], actions_taken=[], gaps=[])
    missing = sorted(set(required) - set(source))
    if missing:
        raise DataError("Missing required columns: " + ", ".join(missing) + ".", report)
    if source.empty:
        raise DataError("The dataset has no records.", report)

    duplicate = source.duplicated()
    report["duplicate_rows"] = int(duplicate.sum())
    add_gap(report, case, "Duplicate readings" if hss else "Duplicate sales records",
            duplicate.sum(), "Inflates counts or distorts aggregates.", "Remove exact duplicate rows.", duplicate.sum())
    columns = list(dict.fromkeys((*required, *rules, *(("device_id",) if hss else ("event",)))))
    data = source.loc[~duplicate].reindex(columns=columns).copy()
    data = data.apply(cleaned_text)
    report["missing_values"] = int(data.isna().sum().sum())
    id_col, date_col = ("patient_id", "timestamp") if hss else ("flower_type", "date")
    data[date_col] = dates(data[date_col])
    bad_date = data[date_col].isna()
    missing_id = data[id_col].isna()
    add_gap(report, case, "Invalid or missing timestamps" if hss else "Invalid or missing sales dates",
            bad_date.sum(), "Records cannot be placed in time.", "Discard unplaceable rows.", bad_date.sum())
    add_gap(report, case, "Missing patient identifiers" if hss else "Missing flower names",
            missing_id.sum(), "Records cannot be grouped.", "Discard unassignable rows.", missing_id.sum())
    report["invalid_values"] = int((bad_date & source.loc[~duplicate, date_col].notna()).sum())

    invalid = {}
    for column, (low, high) in rules.items():
        numeric = pd.to_numeric(data[column], errors="coerce").astype(float)
        valid = numeric.between(low, high) & np.isfinite(numeric)
        if column in ("stockout_flag", "promotion"):
            valid &= numeric.isin([0, 1])
        invalid[column] = data[column].notna() & ~valid
        report["invalid_values"] += int(invalid[column].sum())
        data[column] = numeric.where(valid)

    keep = ~bad_date & ~missing_id
    if hss:
        measurements = pd.DataFrame(invalid).any(axis=1)
        add_gap(report, case, "Impossible or non-numeric measurements", (measurements & keep).sum(),
                "Measurements cannot be trusted.", "Treat invalid cells as missing.",
                limitation="Risk status can become unknown.")
        incomplete = data[["heart_rate", "systolic_bp", "spo2"]].isna().any(axis=1) & keep
        add_gap(report, case, "Missing device measurements", incomplete.sum(),
                "Daily status or model features may be incomplete.", "Keep valid cells and flag incomplete readings.")
        data = data.loc[keep].copy()
        devices = data.dropna(subset=["device_id"]).sort_values("timestamp")
        previous = devices.groupby("patient_id")["device_id"].shift()
        changes = (previous.notna() & devices["device_id"].ne(previous)).sum()
        add_gap(report, case, "Recorded device changes", changes, "Differences may reflect device changes.",
                "Aggregate by patient across devices. Exclude device IDs from features.",
                limitation="Device substitutions are inferred from consecutive known IDs.")
        data = data.drop(columns="device_id")
    else:
        data = data.loc[keep].copy()
        data[date_col] = data[date_col].dt.normalize()
        name = data[id_col].str.replace(r"\s+", " ", regex=True).str.title()
        raw_name = source.loc[data.index, id_col].astype("string")
        unusual = name.ne(raw_name)
        add_gap(report, case, "Inconsistent flower names", unusual.sum(), "Splits product histories.",
                "Trim spaces and normalize case.")
        data[id_col] = name
        conflict = data.duplicated([id_col, date_col], keep=False)
        add_gap(report, case, "Conflicting product-days", conflict.sum(), "Daily sales become ambiguous.",
                "Exclude all rows for duplicate product-days after exact deduplication.", conflict.sum())
        data = data.loc[~conflict].copy()
        bad_sales = invalid["units_sold"].loc[data.index]
        for column, label in [("price", "Missing price information"), ("promotion", "Missing promotion information")]:
            add_gap(report, case, label, data[column].isna().sum(), "Raw context is incomplete.",
                    "Exclude prices and unverified promotion records from the model.")
        negative = pd.DataFrame({c: pd.to_numeric(source.loc[data.index, c], errors="coerce") < 0
                                 for c in INVENTORY if c in source})
        add_gap(report, case, "Negative stock or wastage values", negative.any(axis=1).sum(),
                "Inventory records are implausible.", "Treat negative inventory cells as missing.")
        inconsistent = data["units_sold"].gt(data["opening_stock"])
        data.loc[inconsistent, "units_sold"] = np.nan
        add_gap(report, case, "Sales greater than opening stock", inconsistent.sum(),
                "Daily sales exceed the recorded supply.", "Treat sales as unknown under the opening-stock-only definition.",
                limitation="Datasets with intraday replenishment require reconciled opening stock.")
        add_gap(report, case, "Invalid sales quantities", bad_sales.sum(),
                "Sales cannot be used as targets.", "Treat invalid quantities as missing.")
        # Explicit flags are preferred; if absent, inventory depletion is a proxy where units are known.
        depleted = data["opening_stock"].gt(0) & data["units_sold"].eq(data["opening_stock"])
        data["stockout_flag"] = data["stockout_flag"].fillna(depleted.astype(float).where(
            data["opening_stock"].notna() & data["units_sold"].notna()))
        add_gap(report, case, "Stockout-constrained sales", data["stockout_flag"].eq(1).sum(),
                "Observed sales can understate total demand.", "Retain observed quantities and flag stockout history.",
                limitation="True demand above available stock is unknown.")
    report["actions_taken"] = [entry["HandlingStrategy"] for entry in report["gaps"] if entry["AffectedRows"]]
    report["valid_rows"] = len(data)
    if data.empty or data[date_col].dt.normalize().nunique() < 5:
        raise DataError("Insufficient historical records. Provide at least five distinct usable dates.", report)
    report["start_date"] = data[date_col].min().date().isoformat()
    report["end_date"] = data[date_col].max().date().isoformat()
    if (data[date_col].max() - data[date_col].min()).days > 3653:
        raise DataError("The input spans more than ten calendar years. Upload a narrower date range.", report)
    groups = data[id_col].nunique()
    day_span = (data[date_col].max().normalize() - data[date_col].min().normalize()).days + 1
    if groups * day_span > 300_000:
        raise DataError("The patient/product calendar is too large for the local dashboard.", report)
    return data, report
