from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from agents.prediction_agent import PredictionAgent
from core.evaluation import comparison
from core.reporting import csv_bytes


def test_end_to_end_state_isolation_and_exports(trained):
    hss = trained.results["HSS"]
    ess = trained.results["ESS"]
    assert {"status", "data_quality", "model_metrics", "baseline_metrics", "predictions",
            "explanations", "execution_time_ms", "warnings"} <= hss.keys() == ess.keys()
    assert hss["security"]["training_boundary"] == "Verified"
    assert not ess["security"]
    assert hss["events"][-1]["state"] == "COMPLETED" and ess["events"][-1]["state"] == "COMPLETED"
    assert b"Baseline,ML Model" in csv_bytes(comparison(ess))
    assert b"PseudonymousPatientId" in csv_bytes(pd.DataFrame(hss["predictions"]))
    assert b"FlowerType" in csv_bytes(pd.DataFrame(ess["predictions"]))


def test_new_data_failure_invalidates_model(ess_raw):
    agent = PredictionAgent(None)
    assert agent.run_pipeline("ESS", ess_raw)["status"] == "completed"
    result = agent.run_pipeline("ESS", pd.DataFrame({"bad": ["private-content"]}))
    assert result["status"] == "failed"
    assert "Missing required columns" in result["warnings"][0]
    assert "private-content" not in result["warnings"][0]
    assert "ESS" not in agent.models


def test_csv_formula_escape():
    assert b"'=SUM" in csv_bytes(pd.DataFrame({"product": ["=SUM(A1)"], "inventory": [0]}))


def test_streamlit_dashboard_workflows():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45)
    app.run()
    assert not app.exception
    assert "PredictIQ" in app.title[0].value
    app.radio[0].set_value("HSS Patient Monitoring")
    next(button for button in app.button if button.label == "Train Model").click().run()
    assert not app.exception and app.dataframe
    app.slider[0].set_value(0.83).run()
    assert not app.exception
    app.radio[0].set_value("ESS Demand Forecasting").run()
    next(button for button in app.button if button.label == "Train Model").click().run()
    assert not app.exception and app.dataframe
    next(widget for widget in app.number_input if widget.label == "Safety stock per product").set_value(20).run()
    assert not app.exception
    app.radio[0].set_value("Data Quality and Agent Activity").run()
    assert not app.exception and app.dataframe
    app.radio[0].set_value("Submission & Security Center").run()
    assert not app.exception
