import base64
import os
from pathlib import Path

import pandas as pd
import pytest
from cryptography.fernet import Fernet

from agents.prediction_agent import PredictionAgent
from core.data_generator import sample_data, save_samples
from core.feature_engineering import HSS_FEATURES
from core.reporting import csv_bytes
from models import hss_model
from security.key_manager import SecurityError, load_keys
from security.phi_encryption import decrypt_bytes, decrypt_frame, encrypt_frame
from security.pseudonymization import pseudonymize
from security.security_validator import DIRECT_FIELDS, protect_hss, validate_training_boundary


def test_round_trip_and_plaintext_absent(hss_raw):
    raw = hss_raw.iloc[:9]
    original = raw.iloc[0]
    token = encrypt_frame(raw, load_keys())
    for column in ("patient_id", "patient_name", "email", "date_of_birth", "phone", "device_id"):
        assert str(original[column]).encode() not in token
    assert decrypt_frame(token, load_keys()).iloc[0]["email"] == original["email"]


def test_wrong_key_rejected(monkeypatch, hss_raw):
    token = encrypt_frame(hss_raw.iloc[:2], load_keys())
    monkeypatch.setenv("HSS_ENCRYPTION_KEY", Fernet.generate_key().decode())
    with pytest.raises(SecurityError, match="authentication"):
        decrypt_bytes(token, load_keys())


def test_tampering_rejected(hss_raw):
    token = encrypt_frame(hss_raw.iloc[:2], load_keys())
    contents = bytearray(base64.urlsafe_b64decode(token))
    contents[-1] ^= 1
    with pytest.raises(SecurityError, match="authentication"):
        decrypt_bytes(base64.urlsafe_b64encode(contents), load_keys())


@pytest.mark.parametrize("setting", ["absent", "malformed", "reused"])
def test_bad_configuration_fails_closed(setting, monkeypatch, hss_raw):
    if setting == "absent":
        monkeypatch.delenv("HSS_ENCRYPTION_KEY")
    elif setting == "malformed":
        monkeypatch.setenv("HSS_ENCRYPTION_KEY", "invalid")
    else:
        monkeypatch.setenv("HSS_HMAC_SECRET", os.environ["HSS_ENCRYPTION_KEY"])
    result = PredictionAgent(None).run_pipeline("HSS", hss_raw)
    assert result["status"] == "failed"
    assert "distinct valid" in result["warnings"][0]


def test_stable_distinct_pseudonyms():
    key = load_keys().hmac_secret
    assert pseudonymize("P001", key) == pseudonymize("P001", key)
    assert pseudonymize("P001", key) != pseudonymize("P002", key)


def test_direct_identifiers_not_in_features(hss_raw):
    protected = protect_hss(hss_raw)
    assert not set(DIRECT_FIELDS).intersection(protected.cleaned)
    assert not set(DIRECT_FIELDS).intersection(HSS_FEATURES)
    assert protected.cleaned["patient_key"].str.fullmatch(r"[a-f0-9]{64}").all()


def test_security_boundary_runs_before_fit(hss_raw, monkeypatch):
    events = []
    validate = hss_model.validate_training_boundary
    call_fit = hss_model.LogisticRegression.fit

    def validation(*args, **kwargs):
        status = validate(*args, **kwargs)
        events.append("verified")
        return status

    def train(self, *args, **kwargs):
        assert events == ["verified"]
        events.append("fit")
        return call_fit(self, *args, **kwargs)

    monkeypatch.setattr(hss_model, "validate_training_boundary", validation)
    monkeypatch.setattr(hss_model.LogisticRegression, "fit", train)
    result = PredictionAgent(None).run_pipeline("HSS", hss_raw)
    assert result["status"] == "completed" and events == ["verified", "fit"]


def test_security_failure_blocks_fit(hss_raw, monkeypatch):
    def block(*args, **kwargs):
        raise SecurityError("Security validation blocked training.")

    def unexpected_fit(*args, **kwargs):
        pytest.fail("The model fit ran after failed security validation.")

    monkeypatch.setattr(hss_model, "validate_training_boundary", block)
    monkeypatch.setattr(hss_model.LogisticRegression, "fit", unexpected_fit)
    result = PredictionAgent(None).run_pipeline("HSS", hss_raw)
    assert result["status"] == "failed" and "blocked training" in result["warnings"][0]


def test_validator_blocks_unapproved_features_and_sensitive_logs(hss_raw, tmp_path):
    protected = protect_hss(hss_raw)
    log = tmp_path / "activity.log"
    log.write_text(hss_raw.iloc[0]["email"])
    with pytest.raises(SecurityError, match="approved column"):
        validate_training_boundary(protected, pd.DataFrame({"patient_name": [1]}), HSS_FEATURES, log_path=log)
    with pytest.raises(SecurityError, match="activity log"):
        validate_training_boundary(protected, pd.DataFrame({col: [1] for col in HSS_FEATURES}),
                                   HSS_FEATURES, log_path=log)


def test_logs_and_demo_exports_omit_direct_identifiers(hss_raw, tmp_path):
    path = tmp_path / "activity.log"
    result = PredictionAgent(path).run_pipeline("HSS", hss_raw)
    assert result["status"] == "completed"
    saved = csv_bytes(pd.DataFrame(result["predictions"]))
    log = path.read_bytes()
    for column in ("patient_id", "patient_name", "email", "date_of_birth", "phone", "device_id"):
        for value in hss_raw[column].dropna().unique():
            text = str(value).encode()
            assert text not in saved and text not in log


def test_sample_files_encrypted_and_preserved(tmp_path):
    result = save_samples(directory=tmp_path)
    assert result["HSS"]["generated_rows"] > 10_000
    assert not (tmp_path / "hss_patient_readings.csv").exists()
    token = (tmp_path / "hss_patient_records.enc").read_bytes()
    assert b"Fictional Patient" not in token
    assert len(decrypt_frame(token, load_keys())) == result["HSS"]["generated_rows"]
    assert save_samples(directory=tmp_path)["HSS"]["status"] == "existing files preserved"
    assert (tmp_path / "hss_patient_records.enc").read_bytes() == token


def test_old_sample_key_falls_back_to_new_synthetic_input(tmp_path, monkeypatch):
    save_samples(cases=("HSS",), directory=tmp_path)
    token_path = tmp_path / "hss_patient_records.enc"
    saved_token = token_path.read_bytes()
    monkeypatch.setenv("HSS_ENCRYPTION_KEY", Fernet.generate_key().decode())
    fresh, provenance = sample_data("HSS", directory=tmp_path)
    assert "fresh synthetic sample" in provenance["cache_notice"]
    assert len(fresh) == provenance["generated_rows"]
    assert token_path.read_bytes() == saved_token


def test_repository_secret_exclusions():
    root = Path(__file__).resolve().parents[1]
    ignores = (root / ".gitignore").read_text()
    example = (root / ".env.example").read_text()
    assert ".env" in ignores.splitlines() and "*.enc" in ignores.splitlines()
    assert example.strip().splitlines() == ["HSS_ENCRYPTION_KEY=", "HSS_HMAC_SECRET="]
    assert not (root / ".env").exists()
