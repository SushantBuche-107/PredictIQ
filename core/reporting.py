import csv
import hashlib
import io
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from agents.prediction_agent import PredictionAgent
from config import ARTIFACTS, ROOT, SUBMISSION
from core.data_generator import generate
from core.data_validator import GAP_COLUMNS
from core.evaluation import comparison
from security.key_manager import load_keys
from security.phi_encryption import encrypt_frame, write_bytes
from security.security_validator import DIRECT_FIELDS

DEMO_STOCK = {"Rose": 66, "Marigold": 45, "Lily": 32, "Orchid": 22}
PACKAGE = ROOT / "PredictIQ_Submission.zip"
REPORTS = (
    "SUBMISSION_REPORT.md", "MODEL_COMPARISON.csv", "HSS_FINAL_OUTPUT.csv", "ESS_FINAL_OUTPUT.csv",
    "DATA_GAPS.csv", "TEAM_CONTRIBUTIONS.md", "UNRESOLVED_ISSUES.md", "SECURITY_REPORT.md",
    "TEST_RESULTS.md", "DATA_GENERATION.json", "EXECUTION_EVIDENCE.json",
)
DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "streamlit", "cryptography", "pytest")


def csv_bytes(table):
    table = table.copy()
    for column in table.select_dtypes(include=["object", "string"]).columns:
        def sanitize(value):
            if isinstance(value, str) and value.lstrip(" \r\n\t").startswith(("=", "+", "-", "@")):
                return "'" + value
            return value
        table[column] = table[column].map(sanitize)
    return table.to_csv(index=False, lineterminator="\n", quoting=csv.QUOTE_MINIMAL).encode("utf-8")


def write_report(directory, filename, body):
    contents = body.encode("utf-8") if isinstance(body, str) else body
    write_bytes(directory / filename, contents)


def md_table(rows, columns):
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"

    def fmt(value):
        if value is None:
            return "Unavailable"
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join([header, separator, *[
        "| " + " | ".join(fmt(row.get(column)) for column in columns) + " |" for row in rows
    ]])


def package_bytes(directory=SUBMISSION):
    data = io.BytesIO()
    files = [
        ROOT / name for name in ("app.py", "config.py", "README.md", "requirements.txt",
                                 "run.ps1", "run.bat", "generate_keys.ps1", ".env.example", "pytest.ini",
                                 ".gitignore", ".streamlit/config.toml")
    ]
    for directory_name in ("agents", "core", "models", "security", "tests"):
        files.extend(sorted((ROOT / directory_name).glob("*.py")))
    files.extend(directory / name for name in REPORTS)
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            path = (Path("submission") / file.name if file.parent == directory else file.relative_to(ROOT))
            archive.write(file, Path("PredictIQ") / path)
    with ZipFile(data) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("The submission archive failed its integrity check.")
    return data.getvalue()


def check_submission_privacy(directory, hss, archive_payload):
    sensitive = set()
    for column in DIRECT_FIELDS:
        if column in hss:
            sensitive.update(str(value).encode("utf-8") for value in hss[column].dropna().unique())
    for name in ("HSS_ENCRYPTION_KEY", "HSS_HMAC_SECRET"):
        value = os.environ.get(name)
        if value:
            sensitive.add(value.encode())
    with ZipFile(io.BytesIO(archive_payload)) as archive:
        for name in archive.namelist():
            contents = archive.read(name)
            if name.split("/")[-1] in REPORTS:
                if any(value and value in contents for value in sensitive):
                    raise RuntimeError("Sensitive values were detected in the sanitized submission reports.")
            for key_name in ("HSS_ENCRYPTION_KEY", "HSS_HMAC_SECRET"):
                key = os.environ.get(key_name, "").encode()
                if key and key in contents:
                    raise RuntimeError("A configured HSS secret was detected in the archive.")
    final = pd.read_csv(directory / "HSS_FINAL_OUTPUT.csv", dtype={"PseudonymousPatientId": str})
    if not final["PseudonymousPatientId"].str.fullmatch(r"[0-9a-f]{64}").all():
        raise RuntimeError("Submission HSS identifiers failed validation.")


def build_submission(test_evidence, startup_evidence, directory=SUBMISSION):
    directory = Path(directory)
    results, sample_reports = {}, {}
    agent = PredictionAgent()
    raw_hss = None
    for use_case in ("HSS", "ESS"):
        frame, generated = generate(use_case)
        if use_case == "HSS":
            raw_hss = frame
        result = agent.run_pipeline(use_case, frame, {
            "inventory": DEMO_STOCK if use_case == "ESS" else {},
            "inventory_source": "Synthetic demonstration", "known_schedule": True,
        })
        if result["status"] != "completed":
            raise RuntimeError(f"{use_case} submission run failed: {' '.join(result['warnings'])}")
        results[use_case], sample_reports[use_case] = result, generated
        final = pd.DataFrame(result["predictions"])
        write_report(directory, f"{use_case}_FINAL_OUTPUT.csv", csv_bytes(final))
        if use_case == "HSS":
            write_bytes(ARTIFACTS / "predictions/hss_final.enc", encrypt_frame(final, load_keys()))
        else:
            write_bytes(ARTIFACTS / "predictions/ess_forecast.csv", csv_bytes(final))
        metrics = {key: result[key] for key in ("model_metrics", "baseline_metrics", "split", "execution_time_ms")}
        write_report(ARTIFACTS / "metrics", f"{use_case.lower()}.json", json.dumps(metrics, indent=2))

    comparisons = pd.concat([comparison(result) for result in results.values()], ignore_index=True)
    gaps = pd.DataFrame([gap for result in results.values() for gap in result["data_quality"]["gaps"]],
                        columns=GAP_COLUMNS)
    write_report(directory, "MODEL_COMPARISON.csv", csv_bytes(comparisons))
    write_report(directory, "DATA_GAPS.csv", csv_bytes(gaps))
    write_report(directory, "DATA_GENERATION.json", json.dumps(sample_reports, indent=2))
    security = results["HSS"]["security"]
    runtime = {"python": platform.python_version(), "dependencies": {name: version(name) for name in DEPENDENCIES}}
    evidence = {
        "runtime": runtime, "test": test_evidence, "startup": startup_evidence, "security": security,
        "runs": {case: {key: result[key] for key in ("split", "completed_at", "execution_time_ms",
                                                    "training_ms", "prediction_ms", "settings")}
                 for case, result in results.items()},
    }
    write_report(directory, "EXECUTION_EVIDENCE.json", json.dumps(evidence, indent=2))
    write_report(directory, "TEST_RESULTS.md", test_markdown(test_evidence, startup_evidence))
    write_report(directory, "SECURITY_REPORT.md", security_markdown(security))
    write_bytes(ARTIFACTS / "security/validation.json", json.dumps(security, indent=2).encode())
    for static in ("TEAM_CONTRIBUTIONS.md", "UNRESOLVED_ISSUES.md"):
        template = ROOT / "submission" / static
        if template.resolve() != (directory / static).resolve():
            write_report(directory, static, template.read_bytes())
    write_report(directory, "SUBMISSION_REPORT.md",
                 submission_markdown(results, sample_reports, test_evidence, startup_evidence, gaps, runtime))
    update_readme(results, test_evidence, startup_evidence, runtime)
    archive_payload = package_bytes(directory)
    check_submission_privacy(directory, raw_hss, archive_payload)
    write_bytes(PACKAGE, archive_payload)
    return results, hashlib.sha256(archive_payload).hexdigest()


def update_readme(results, tests, startup, runtime):
    path = ROOT / "README.md"
    original = path.read_text(encoding="utf-8")
    opening, closing = "<!-- GENERATED-METRICS:START -->", "<!-- GENERATED-METRICS:END -->"
    before, _, remainder = original.partition(opening)
    _, _, after = remainder.partition(closing)
    hss, ess = results["HSS"], results["ESS"]
    h, hb = hss["model_metrics"], hss["baseline_metrics"]
    e, eb = ess["model_metrics"], ess["baseline_metrics"]
    scores = [
        *[(f"HSS {name}", f"{hb[name]:.1%}", f"{h[name]:.1%}")
          for name in ("Accuracy", "Precision", "Recall", "F1-score")],
        *[(f"HSS {name}", str(hb[name]), str(h[name])) for name in ("False negatives", "False positives")],
        ("HSS ROC-AUC", f"{hb['ROC-AUC']:.3f}", f"{h['ROC-AUC']:.3f}"),
        *[(f"ESS {name} (units)", f"{eb[name]:.2f}", f"{e[name]:.2f}") for name in ("MAE", "RMSE")],
        ("ESS WAPE", f"{eb['WAPE (%)']:.2f}%", f"{e['WAPE (%)']:.2f}%"),
    ]
    columns = ("Holdout metric", "Baseline", "ML model")
    table = md_table([dict(zip(columns, row)) for row in scores], columns)
    content = "\n\n".join([
        table,
        f"At threshold 0.50, HSS improved recall and generated more false alarms. "
        f"ESS reduced MAE by {e['MAE improvement (%)']:.1f}%.",
        f"HSS used {h['Training rows']:,} training rows and {h['Testing rows']:,} holdout rows. "
        f"ESS used {e['Training rows']:,} training rows and {e['Testing rows']:,} holdout rows.",
        f"Recorded verification on Python {runtime['python']} passed {tests['passed']}/{tests['total']} tests, "
        f"including {tests['security_passed']} security tests. Local startup status was {startup['status'].lower()}.",
        "Run the release command below to regenerate the detailed comparison and execution evidence.",
    ])
    if opening in original and closing in remainder:
        write_bytes(path, f"{before}{opening}\n{content}\n{closing}{after}".encode("utf-8"))


def test_markdown(tests, startup):
    lines = ["# Automated test results", "", "Command: `python -m pytest -q` with JUnit XML.",
             "", f"- Executed: {tests['total']}", f"- Passed: {tests['passed']}",
             f"- Failed: {tests['failed']}", f"- Errors: {tests['errors']}", f"- Skipped: {tests['skipped']}",
             f"- Security tests passed: {tests['security_passed']}",
             f"- Duration: {tests['seconds']:.2f} seconds",
             f"- Live app startup: {startup['status']}. {startup['detail']}", "",
             "## Results by test", ""]
    lines.extend(f"- {item['name']} — {item['status']}" for item in tests["cases"])
    return "\n".join(lines) + "\n"


def security_markdown(status):
    return f"""# HSS security verification

| Control | Result |
| --- | --- |
| Raw data encrypted and authenticated | {status['encryption']} |
| HMAC-SHA256 patient pseudonyms verified | {status['pseudonymization']} |
| Numerical feature allowlist before fit | {status['training_boundary']} ({status['approved_features']} features) |
| Activity log scan against input identifiers | {status['activity_log_scan']} |

The upload or generated frame is encrypted with Fernet before it enters preprocessing. The process authenticates the token, handles the raw records in memory, and replaces the original patient identifier with a keyed pseudonym. Raw identifiers, contact fields, dates of birth, and device IDs stay outside the approved training columns. Model fitting uses the resulting numerical features. During upload training, the input ciphertext lives in memory. The sample generation command can persist ciphertext locally. Persisted patient-level runtime predictions use encrypted storage. The plaintext submission table contains approved synthetic demonstration fields and pseudonyms.

Set `HSS_ENCRYPTION_KEY` and `HSS_HMAC_SECRET` to separate 32-byte URL-safe Base64 secrets through the process environment. Use `generate_keys.ps1` for a local session. Persist stable keys in an external key store if the same pseudonyms or encrypted samples need to remain readable across sessions.

The dashboard binds to loopback and assumes the local user is authorized. Pseudonyms can link a patient's records within a session, and the approved health summaries remain sensitive. Process memory, machine access, key management and real-data privacy would require separate security controls before any production use.

References: [Fernet](https://cryptography.io/en/latest/fernet/) and [Python HMAC](https://docs.python.org/3/library/hmac.html).
"""


def submission_markdown(results, generation, tests, startup, gaps, runtime):
    hss, ess = results["HSS"], results["ESS"]
    h, e = hss["model_metrics"], ess["model_metrics"]
    bh, be = hss["baseline_metrics"], ess["baseline_metrics"]
    versions = ", ".join(f"{name} {number}" for name, number in runtime["dependencies"].items())
    model_rows = pd.concat([comparison(item) for item in results.values()]).astype(object)
    model_rows = model_rows.where(pd.notna(model_rows), None).to_dict("records")
    output = [
        "# PredictIQ submission report", "", "## Project overview", "",
        "PredictIQ forecasts synthetic next-day patient threshold crossings and next-day observed flower sales for inventory planning.",
        f"The local application uses Python {runtime['python']} with {versions}.",
        "Run `.\\run.ps1` on Windows PowerShell. The dashboard defaults to `http://localhost:8501`.",
        "Executable source package: `PredictIQ_Submission.zip`. The reports are also included under `submission/` inside the package.",
        "", "## Dataset summary", "",
        *[f"- {case}: {item['generated_rows']:,} rows after intentional modifications "
          f"({item['pre_issue_rows']:,} before), {item['start']} through {item['end']}, seed {item['seed']}."
          for case, item in generation.items()],
        "Individual injected issues are in [DATA_GENERATION.json](DATA_GENERATION.json). Observed gaps are counted below.",
        "", "## Security summary", "",
        "Fernet authenticates encrypted raw HSS records. A separate HMAC-SHA256 secret derives pseudonyms. "
        "Before fitting, the application checked the raw-data token, training allowlist, pseudonyms and activity log. "
        "See [SECURITY_REPORT.md](SECURITY_REPORT.md) for verification and local-access limits.",
        "", "## Model results", "",
        *[f"- {case}: trained on target dates {item['split']['train_start']} through {item['split']['train_end']} "
          f"and evaluated on {item['split']['test_start']} through {item['split']['test_end']}."
          for case, item in results.items()],
        "", md_table(model_rows, ["UseCase", "Metric", "Baseline", "ML Model", "Difference", "Preferred Direction"]),
        "", f"At the default 0.50 threshold, HSS recall was {h['Recall']:.1%} versus {bh['Recall']:.1%}. "
        f"The model missed {h['False negatives']} events versus {bh['False negatives']} and generated "
        f"{h['False positives']} false alarms versus {bh['False positives']}.",
        f"ESS model MAE was {e['MAE']:.2f} units versus {be['MAE']:.2f} for the weekly baseline. "
        "Both baselines used the same eligible holdout rows as their corresponding models.",
        "", "## Final predictions", "",
        f"- [HSS_FINAL_OUTPUT.csv](HSS_FINAL_OUTPUT.csv) contains {len(hss['predictions'])} patients including "
        f"{sum(row['RiskProbability'] is None for row in hss['predictions'])} marked insufficient.",
        "- ESS values below use synthetic demonstration usable stock. [ESS_FINAL_OUTPUT.csv](ESS_FINAL_OUTPUT.csv) contains all fields.",
        "", md_table(ess["predictions"], ["FlowerType", "ForecastDate", "BaselineForecast", "MLForecast",
                                         "AvailableStock", "RecommendedOrder", "PotentialShortage"]),
        "", "## Data gaps", "",
        md_table(gaps.to_dict("records"), ["UseCase", "DataGap", "AffectedRows", "HandlingStrategy"]),
        "", "## Team contributions", "",
        "See [TEAM_CONTRIBUTIONS.md](TEAM_CONTRIBUTIONS.md) for AI-assisted work and roles awaiting team confirmation.",
        "", "## Unresolved issues", "",
        "Stockouts censor observed sales. Synthetic HSS results do not establish clinical validity. "
        "See [UNRESOLVED_ISSUES.md](UNRESOLVED_ISSUES.md) for impact and mitigation.",
        "", "## Testing and verification", "",
        f"{tests['passed']} of {tests['total']} tests passed. Failed: {tests['failed']}. Errors: {tests['errors']}. "
        f"Security tests passed: {tests['security_passed']}. Startup: {startup['status']}. "
        "See [TEST_RESULTS.md](TEST_RESULTS.md) and [EXECUTION_EVIDENCE.json](EXECUTION_EVIDENCE.json).",
        "", "## Submission checklist", "",
        "| Requirement | Status | Evidence |", "| --- | --- | --- |",
        "| Executable source | Completed | PredictIQ_Submission.zip |",
        "| Baseline comparisons, final tables, and data gaps | Completed | Four CSVs in submission/ |",
        "| Independently generated synthetic input | Completed | DATA_GENERATION.json |",
        "| Raw HSS encryption and pre-fit verification | Completed | SECURITY_REPORT.md |",
        f"| Security and regression tests | {'Completed' if tests['passed'] == tests['total'] else 'Partially completed'} | TEST_RESULTS.md |",
        f"| Local web server startup | {'Completed' if startup['status'] == 'Passed' else 'Blocked'} | TEST_RESULTS.md |",
        "| README and startup commands | Completed | README.md, run.ps1, run.bat |",
        "| Individual team member attribution | Pending | Confirm the editable entries in TEAM_CONTRIBUTIONS.md |",
        "| Unresolved technical and business issues | Completed | UNRESOLVED_ISSUES.md |", "",
    ]
    return "\n".join(output)
