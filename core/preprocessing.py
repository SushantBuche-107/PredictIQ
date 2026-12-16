import math

import pandas as pd

from core.data_validator import DataError


def calendarize(frame, entity, end, start_global=None):
    groups = []
    for key, rows in frame.groupby(level=entity):
        rows = rows.droplevel(entity).sort_index()
        start = rows.index.min() if start_global is None else start_global
        indexed = rows.reindex(pd.date_range(start, end, name="date"))
        indexed[entity] = key
        groups.append(indexed.reset_index())
    return pd.concat(groups, ignore_index=True).set_index([entity, "date"]).sort_index()


def chronological(prepared, preferred_cutoff, preferred_end, min_dates, report):
    eligible = prepared.sort_values("target_date")
    days = eligible["target_date"].drop_duplicates()
    if len(days) < min_dates:
        raise DataError(f"Insufficient eligible history. At least {min_dates} distinct target dates are required.", report)

    fixed = pd.Timestamp(preferred_cutoff)
    use_fixed = days.iloc[0] < fixed <= days.iloc[-1] and days.iloc[-1].normalize() == pd.Timestamp(preferred_end)
    cutoff = fixed if use_fixed else days.iloc[math.floor(len(days) * .8)]
    train = eligible.loc[eligible["target_date"] < cutoff]
    test = eligible.loc[eligible["target_date"] >= cutoff]
    if train.empty or test.empty:
        raise DataError("The chronological split leaves too little training or testing data.", report)
    summary = {
        "cutoff": cutoff.date().isoformat(),
        "policy": "Exercise date cutoff" if use_fixed else "First 80% of eligible target dates (floor) for training",
        "train_start": train["target_date"].min().date().isoformat(),
        "train_end": train["target_date"].max().date().isoformat(),
        "test_start": test["target_date"].min().date().isoformat(),
        "test_end": test["target_date"].max().date().isoformat(),
        "train_rows": len(train), "test_rows": len(test),
    }
    return train, test, summary
