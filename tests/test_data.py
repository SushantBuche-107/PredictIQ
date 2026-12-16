import pandas as pd
import pytest

from core.data_validator import DataError, validate
from security.phi_encryption import read_csv


def test_valid_csv(ess_raw):
    loaded = read_csv(ess_raw.to_csv(index=False).encode())
    clean, _ = validate("ESS", loaded)
    assert clean["units_sold"].notna().any()


@pytest.mark.parametrize("payload", [b"", b"\xff\xfe\xff", b'a,b\n"unclosed,two'])
def test_invalid_csv_has_safe_message(payload):
    with pytest.raises(ValueError, match="well-formed UTF-8"):
        read_csv(payload)


def test_missing_columns_have_friendly_error():
    with pytest.raises(DataError, match="units_sold"):
        validate("ESS", pd.DataFrame({"date": ["2026-01-01"]}))


def test_empty_header_only():
    with pytest.raises(DataError, match="no records"):
        validate("ESS", read_csv(b"date,flower_type,units_sold\n"))


def test_insufficient_history(ess_raw):
    with pytest.raises(DataError, match="Insufficient historical"):
        validate("ESS", ess_raw.iloc[:2])


def test_hss_dedup_dates_and_vitals(hss_raw):
    clean, report = validate("HSS", hss_raw)
    assert report["duplicate_rows"] == 20
    assert clean["timestamp"].notna().all()
    assert clean["spo2"].isna().sum() == 17
    assert clean["heart_rate"].isna().sum() == 65
    assert any(item["AffectedRows"] == 5 for item in report["gaps"] if "device changes" in item["DataGap"])


def test_ess_names_negative_stock_invalid_sales_gaps(ess_raw):
    raw = ess_raw.copy()
    raw.loc[0, "opening_stock"] = -3
    raw.loc[1, "units_sold"] = -8
    raw.loc[2, "units_sold"] = raw.loc[2, "opening_stock"] + 10
    cleanup, report = validate("ESS", raw)
    assert set(cleanup["flower_type"]) == {"Rose", "Marigold", "Lily", "Orchid"}
    assert report["duplicate_rows"] == 18
    assert cleanup.loc[0, "opening_stock"] != cleanup.loc[0, "opening_stock"]
    assert cleanup.loc[[1, 2], "units_sold"].isna().all()
    assert any(item["AffectedRows"] > 0 for item in report["gaps"] if "Stockout-constrained" in item["DataGap"])
