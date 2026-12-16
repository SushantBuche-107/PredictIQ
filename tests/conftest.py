

import pytest
from cryptography.fernet import Fernet

from agents.prediction_agent import PredictionAgent
from core.data_generator import ess_sample, hss_sample


@pytest.fixture(autouse=True)
def configured_keys(monkeypatch):
    monkeypatch.setenv("HSS_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("HSS_HMAC_SECRET", Fernet.generate_key().decode())
    monkeypatch.setenv("PREDICTIQ_EPHEMERAL_KEYS", "1")


@pytest.fixture(scope="session")
def hss_raw():
    return hss_sample()[0]


@pytest.fixture(scope="session")
def ess_raw():
    return ess_sample()[0]


@pytest.fixture
def trained(tmp_path, hss_raw, ess_raw):
    agent = PredictionAgent(tmp_path / "activity.log")
    for case, data in [("HSS", hss_raw), ("ESS", ess_raw)]:
        result = agent.run_pipeline(case, data, {"known_schedule": True})
        assert result["status"] == "completed", result["warnings"]
    return agent
