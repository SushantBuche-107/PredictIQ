import hashlib
import json
import os

import pandas as pd
import streamlit as st

from agents.prediction_agent import HANDLERS, PredictionAgent
from config import BP_LIMIT, DISCLAIMER, MAE_IMPROVEMENT, SPO2_LIMIT, SUBMISSION
from core.data_generator import generate, sample_data
from core.evaluation import comparison
from core.reporting import DEMO_STOCK, PACKAGE, REPORTS, csv_bytes
from security.key_manager import SecurityError, load_keys
from security.phi_encryption import encrypt_frame, read_csv

PAGES = ("Overview", "HSS Patient Monitoring", "ESS Demand Forecasting", "Model Performance",
         "Data Quality and Agent Activity", "Submission & Security Center")


@st.cache_data(show_spinner=False)
def make_ess_sample():
    return generate("ESS")


def sample(case, fresh=False):
    if case == "HSS":
        load_keys()
        return generate(case) if fresh or os.getenv("PREDICTIQ_EPHEMERAL_KEYS") == "1" else sample_data(case)
    return make_ess_sample() if fresh else sample_data(case)


def data_table(rows, *, limit=None, hide_index=True):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    st.dataframe(frame.head(limit) if limit else frame, hide_index=hide_index, width="stretch")


def metrics(items):
    for offset in range(0, len(items), 4):
        subset = items[offset:offset + 4]
        for cell, (label, value) in zip(st.columns(len(subset)), subset):
            cell.metric(label, value)


def number(number_value, places=1, suffix=""):
    return "Unavailable" if pd.isna(number_value) else f"{number_value:,.{places}f}{suffix}"


def percent(value):
    return "Unavailable" if value is None else f"{value:.1%}"


def downloads(case, result):
    frame = pd.DataFrame(result["predictions"])
    if case == "HSS" and not result.get("sample"):
        token = encrypt_frame(frame, load_keys())
        st.download_button("Download encrypted HSS predictions", token, "hss_predictions.enc",
                           mime="application/octet-stream")
    else:
        st.download_button("Download predictions CSV", csv_bytes(frame),
                           f"{case.lower()}_predictions.csv", "text/csv")


def scores(result):
    compare = comparison(result).drop(columns="UseCase")
    st.subheader("Historical holdout comparison")
    data_table(compare)
    case = result["use_case"]
    if case == "HSS":
        st.caption("Changing the threshold trades off missed events against false alarms. The persistence baseline is unchanged.")
    else:
        st.caption("Lower MAE, RMSE and WAPE are preferred. Both methods use the same evaluated product-days.")


def hss_page(result, model):
    st.header("Patient Monitoring")
    st.caption("Probabilities are model estimates for this synthetic exercise.")
    upcoming = pd.DataFrame(result["predictions"])
    status = upcoming["ReviewPriority"].value_counts()
    probs = upcoming["RiskProbability"].notna()
    model_metrics = result["model_metrics"]
    st.subheader(f"Next unobserved day · {upcoming['PredictionDate'].iloc[0]}")
    metrics([
        ("Total patients", len(upcoming)), ("With sufficient data", int(probs.sum())),
        ("Flagged for review", int(status.get("Review recommended", 0))),
        ("Not flagged", int(status.get("Not flagged", 0))),
        ("Insufficient data", int(status.get("Insufficient data", 0))),
        ("Holdout recall", percent(model_metrics["Recall"])),
        ("Holdout precision", percent(model_metrics["Precision"])),
        ("Missed holdout events", model_metrics["False negatives"]),
    ])
    data_table(upcoming)
    downloads("HSS", result)
    chosen = st.selectbox("Pseudonymous patient", upcoming["PseudonymousPatientId"],
                          format_func=lambda value: value[:12])
    patient = upcoming.set_index("PseudonymousPatientId").loc[chosen]
    trend, matrix_column = st.columns([3, 2])
    with trend:
        prob = patient["RiskProbability"]
        st.metric("Model-estimated probability", percent(prob) if pd.notna(prob) else "Insufficient data")
        st.write(patient["ContributingTrends"])
    with matrix_column:
        st.markdown("**Holdout confusion matrix**")
        matrix = pd.DataFrame(model_metrics["Confusion matrix"], index=["Actual 0", "Actual 1"],
                              columns=["Predicted 0", "Predicted 1"])
        data_table(matrix, hide_index=False)
    readings = model.history.loc[model.history["patient_key"].eq(chosen)].set_index("date")
    for column, label, limit in [("today_heart_rate", "Mean heart rate · bpm", None),
                                  ("today_systolic_bp", "Mean systolic BP · mmHg", BP_LIMIT),
                                  ("today_spo2", "Mean SpO₂ · %", SPO2_LIMIT)]:
        chart = readings[[column]].rename(columns={column: label})
        if limit is not None:
            chart["Exercise threshold"] = limit
        st.line_chart(chart)
    scores(result)


def ess_page(result, model):
    st.header("Demand Forecasting")
    st.caption("Forecasts estimate observed sales. Stockouts can hide customer demand above available inventory.")
    table = pd.DataFrame(result["predictions"])
    measure = result["model_metrics"]
    st.subheader(f"Next unobserved day · {table['ForecastDate'].iloc[0]}")
    metrics([
        ("Flower types", len(table)), ("Forecast sales", number(table["MLForecast"].sum(min_count=1), 1)),
        ("Usable stock entered", number(table["AvailableStock"].sum(min_count=1), 0)),
        ("Recommended purchases", number(table["RecommendedOrder"].sum(min_count=1), 0)),
        ("Holdout MAE", number(measure["MAE"], 2)), ("Holdout WAPE", number(measure["WAPE (%)"], 1, "%")),
        ("MAE improvement", number(measure[MAE_IMPROVEMENT], 1, "%")),
    ])
    data_table(table)
    if table["AvailableStock"].isna().any():
        st.info("Enter current usable stock in the sidebar to calculate purchases and potential shortages.")
    if table["StockoutLimitation"].str.startswith("Recent stockouts").any():
        st.warning("Some products had recent stockouts. Their observed sales may understate demand.")
    st.caption("Purchases use forecast sales plus safety stock minus usable stock, rounded up and floored at zero.")
    downloads("ESS", result)
    st.bar_chart(table.set_index("FlowerType")[["MLForecast", "AvailableStock"]])
    choice = st.selectbox("Flower type", table["FlowerType"])
    history = model.history.loc[model.history["flower_type"].eq(choice)].set_index("date")
    holdout = model.test.loc[model.test["flower_type"].eq(choice)].set_index("target_date")
    st.subheader("Sales history")
    st.line_chart(history["units_sold"].rename("Observed sales"))
    st.subheader("Historical holdout · actual vs forecast")
    if holdout.empty:
        st.caption("This flower has no eligible holdout rows.")
    else:
        st.line_chart(holdout[["target", "sales_lag_7", "model"]].rename(
            columns={"target": "Actual", "sales_lag_7": "Weekly baseline", "model": "ML forecast"}))
    weekdays = history["units_sold"].groupby(history.index.day_of_week).mean().reindex(range(7))
    weekdays.index = ["1 Mon", "2 Tue", "3 Wed", "4 Thu", "5 Fri", "6 Sat", "7 Sun"]
    st.subheader("Mean sales by weekday")
    st.bar_chart(weekdays.rename("Mean observed units"))
    scores(result)


def performance(case, result):
    st.header("Model Performance")
    st.write(HANDLERS[case].CONFIGURATION)
    split = result["split"]
    metrics([
        ("Training target dates", f"{split['train_start']} → {split['train_end']}"),
        ("Holdout target dates", f"{split['test_start']} → {split['test_end']}"),
        ("Training rows", split["train_rows"]), ("Testing rows", split["test_rows"]),
    ])
    st.caption(split["policy"])
    metrics([("Pipeline", f"{result['execution_time_ms']:,.1f} ms"),
             ("Fit and score", f"{result['training_ms']:,.1f} ms"),
             ("Latest prediction", f"{result['prediction_ms']:,.1f} ms")])
    st.caption("Evaluation uses observed historical outcomes. The next-day outputs are forecasts.")
    scores(result)


def quality(result):
    st.header("Data Quality and Agent Activity")
    report = result.get("data_quality", {})
    if report:
        metrics([("Input rows", report["total_rows"]), ("Retained source rows", report["valid_rows"]),
                 ("Duplicates", report["duplicate_rows"]), ("Missing cells", report["missing_values"]),
                 ("Invalid cells", report["invalid_values"]),
                 ("Excluded from supervised evaluation", report.get("excluded_supervised_rows", 0))])
        data_table(report["gaps"])
        st.download_button("Download gaps CSV", csv_bytes(pd.DataFrame(report["gaps"])),
                           "data_quality.csv", "text/csv")
        st.download_button("Download validation JSON", json.dumps(report, indent=2),
                           "data_quality.json", "application/json")
    st.subheader("Agent activity")
    data_table(result["events"])
    for warning in result.get("warnings", []):
        st.caption(warning)


def submission_center(agent):
    st.header("Submission & Security Center")
    evidence_file = SUBMISSION / "EXECUTION_EVIDENCE.json"
    if evidence_file.exists():
        evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
        test = evidence["test"]
        metrics([("Automated tests passed", f"{test['passed']}/{test['total']}"),
                 ("Security tests passed", test["security_passed"]), ("Live startup", evidence["startup"]["status"])])
        hss = evidence["security"]
        st.write(f"Submission validation · Encryption {hss['encryption'].lower()} · "
                 f"Pseudonymization {hss['pseudonymization'].lower()} · "
                 f"Pre-fit boundary {hss['training_boundary'].lower()}")
        st.caption("Individual team attribution is awaiting confirmation.")
        if PACKAGE.exists():
            st.download_button("Download complete sanitized ZIP", PACKAGE.read_bytes(), PACKAGE.name,
                               "application/zip", type="primary")
        tabs = st.tabs(["Score comparison", "Final HSS output", "Final ESS output", "Data gaps", "Outstanding issues"])
        for tab, filename in zip(tabs, ["MODEL_COMPARISON.csv", "HSS_FINAL_OUTPUT.csv",
                                       "ESS_FINAL_OUTPUT.csv", "DATA_GAPS.csv", "UNRESOLVED_ISSUES.md"]):
            with tab:
                path = SUBMISSION / filename
                if path.suffix == ".csv":
                    data_table(pd.read_csv(path))
                else:
                    st.markdown(path.read_text(encoding="utf-8"))
        st.subheader("Execution evidence")
        data_table([
            {"Use case": case, "Completed at UTC": item["completed_at"], "Pipeline (ms)": item["execution_time_ms"]}
            for case, item in evidence["runs"].items()
        ])
        with st.expander("Download individual reports"):
            for filename in REPORTS:
                path = SUBMISSION / filename
                if path.exists():
                    st.download_button(filename, path.read_bytes(), filename, key=f"report_{filename}")
        generation = SUBMISSION / "DATA_GENERATION.json"
        with st.expander("Synthetic dataset generation"):
            st.json(json.loads(generation.read_text(encoding="utf-8")), expanded=False)
    else:
        st.info("Generate verified submission files with the release command in the README.")
    live = agent.results.get("HSS", {}).get("security")
    if live:
        st.subheader("Current HSS session")
        st.json(live)
    elif not evidence_file.exists():
        st.caption("Current HSS security checks are pending a successful protected training run.")


def overview(agent, case, source, upload, generation):
    st.header("Overview")
    st.write("Forecast next-day exercise threshold crossings for patient review and next-day observed flower sales for purchasing.")
    current = agent.results.get(case, {})
    metrics([("Selected use case", case), ("Dataset source", source),
             ("Latest status", current.get("status", "ready").title())])
    if upload:
        st.caption(f"Upload received · {upload.size:,} bytes")
    if generation:
        st.write(f"Generated {generation['generated_rows']:,} synthetic rows using seed {generation['seed']}.")
    if "completed_at" in current:
        st.write(f"Last successful run · {current['completed_at']} UTC")
    st.subheader("Models")
    for code, handler in HANDLERS.items():
        st.write(f"**{code}** · {handler.CONFIGURATION}")
    st.subheader("Workflow")
    st.write("Validate → Prepare calendar features → Train chronologically → Compare baseline → Forecast → Export")


def main():
    st.set_page_config(page_title="PredictIQ", page_icon="📈", layout="wide")
    st.title("PredictIQ — Intelligent Prediction Platform")
    st.caption(DISCLAIMER)
    if "agent" not in st.session_state:
        st.session_state.agent = PredictionAgent()
    agent = st.session_state.agent
    with st.sidebar:
        page = st.radio("Page", PAGES)
        case = st.selectbox("Use case", ["HSS", "ESS"])
        view_case = {"HSS Patient Monitoring": "HSS", "ESS Demand Forecasting": "ESS"}.get(page, case)
        if view_case != case:
            st.caption(f"Controls apply to the {view_case} page.")
        source = st.radio("Data source", ["Sample Data", "CSV Upload"], horizontal=True, key=f"source_{view_case}")
        upload = None
        approved = source == "Sample Data" or view_case == "ESS"
        if source == "CSV Upload":
            upload = st.file_uploader("Upload UTF-8 CSV", type="csv", key=f"upload_{view_case}")
            if not approved:
                approved = st.checkbox("I confirm this upload contains only fictional patient data")
        fresh = st.button("Generate Synthetic Data", disabled=source != "Sample Data")
        generation_key = f"generation_{view_case}"
        if fresh:
            try:
                _, report = sample(view_case, fresh=True)
                st.session_state[generation_key] = report
                st.session_state[f"revision_{view_case}"] = st.session_state.get(f"revision_{view_case}", 0) + 1
                st.success(f"Generated {report['generated_rows']:,} records.")
            except (SecurityError, ValueError) as error:
                st.error(str(error))
        generation = st.session_state.get(generation_key)
        revision = st.session_state.get(f"revision_{view_case}", 0)
        fingerprint = (source, hashlib.sha256(upload.getvalue()).hexdigest() if upload else revision, approved)
        identity_key = f"fingerprint_{view_case}"
        if st.session_state.get(identity_key) != fingerprint:
            agent.clear(view_case)
            st.session_state[identity_key] = fingerprint
        train = st.button("Train Model", type="primary")
        predict = st.button("Run Prediction")
        st.markdown("**Model settings**")
        config = {"known_schedule": source == "Sample Data"}
        if view_case == "HSS":
            config["threshold"] = st.slider("HSS probability threshold", 0.0, 1.0, .5, step=.01)
        else:
            stock = {}
            config["safety_stock"] = st.number_input("Safety stock per product", min_value=0, value=0, step=1)
            fitted = agent.models.get("ESS")
            products = (list(fitted.forecast["flower_type"]) if fitted is not None else
                        list(DEMO_STOCK) if source == "Sample Data" else [])
            if products:
                st.markdown("**Current usable inventory**")
            for name in products:
                default = DEMO_STOCK.get(name) if source == "Sample Data" else None
                value = st.number_input(f"{name} usable stock", min_value=0, value=default, step=1,
                                        key=f"stock_{source}_{name}")
                if value is not None:
                    stock[name] = value
            config.update(inventory=stock, inventory_source=("Synthetic demonstration"
                          if source == "Sample Data" and stock == DEMO_STOCK else "User-entered"))
        report = agent.results.get(view_case, {}).get("data_quality", {})
        if report.get("start_date"):
            st.caption(f"{report['start_date']} → {report['end_date']} · {report['total_rows']:,} input rows")
        else:
            st.caption("Train Model to profile the selected dataset.")
        if st.button("Reset session"):
            st.session_state.clear()
            st.rerun()

    if train:
        try:
            with st.spinner(f"Validating data and training {view_case}…"):
                if source == "Sample Data":
                    frame, generated = sample(view_case, fresh=bool(revision))
                    st.session_state[generation_key] = generation = generated
                    if generated.get("cache_notice"):
                        st.warning(generated["cache_notice"])
                else:
                    if upload is None:
                        raise ValueError("Choose a CSV file before training.")
                    if not approved:
                        raise ValueError("Confirm the HSS upload contains only fictional patient data.")
                    frame = read_csv(upload.getvalue())
                result = agent.run_pipeline(view_case, frame, config)
                result["sample"] = source == "Sample Data"
        except (SecurityError, ValueError) as error:
            agent.clear(view_case)
            st.error(str(error))
    result = agent.results.get(view_case)
    if result and result["status"] == "completed":
        settings = agent._settings(config)
        if predict or result["settings"] != settings:
            try:
                result = agent.refresh(view_case, settings)
            except (SecurityError, ValueError) as error:
                agent.clear(view_case)
                result = None
                st.error(str(error))
    elif predict:
        st.info("Train the selected model before running predictions.")
    if result and result["status"] == "failed":
        st.error(result["warnings"][0] if result["warnings"] else "The pipeline could not complete.")

    if page == "Overview":
        overview(agent, view_case, source, upload, generation)
        if result and result["status"] == "completed":
            scores(result)
    elif page == "Submission & Security Center":
        submission_center(agent)
    elif page == "Data Quality and Agent Activity" and result:
        quality(result)
    elif not result or result["status"] != "completed":
        st.info("Select sample data or upload a CSV, then choose Train Model.")
    elif page == "HSS Patient Monitoring":
        hss_page(result, agent.models["HSS"])
    elif page == "ESS Demand Forecasting":
        ess_page(result, agent.models["ESS"])
    elif page == "Model Performance":
        performance(view_case, result)



main()
