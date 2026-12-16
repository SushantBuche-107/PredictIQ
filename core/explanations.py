import pandas as pd


def hss_trends(row):
    fragments = []
    for label, column, unit in [("SpO2", "spo2_change", "percentage points"),
                                 ("Systolic BP", "bp_change", "mmHg"),
                                 ("Heart rate", "hr_change", "bpm")]:
        value = row[column]
        if pd.notna(value):
            fragments.append(f"{label} {value:+.1f} {unit} vs the previous seven-day average")
    return "; ".join(fragments) or "Historical comparison unavailable."
