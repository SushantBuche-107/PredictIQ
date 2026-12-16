# PredictIQ — Intelligent Risk & Demand Forecasting

PredictIQ is a local Streamlit app for two next-day decisions. **HSS** helps a reviewer prioritize synthetic patient records. **ESS** forecasts observed flower sales and estimates how much inventory to buy. Both workflows run on a CPU with scikit-learn. The app needs no hosted model, API key, paid service, or LLM at runtime.

**Use fictional patient records only. HSS is a synthetic exercise for clinician review and does not provide a medical diagnosis.**

## Quick start on Windows

Install Python 3.11 or later with pip. In PowerShell, run these commands from a directory where you want to keep the project.

```powershell
git clone https://github.com/SushantBuche-107/PredictIQ.git
cd PredictIQ
.\run.ps1
```

If you already have the project folder or the submission ZIP, open the project folder and start at `.\run.ps1`. You can also double-click `run.bat`. The launcher creates `.venv`, installs dependencies when needed, prepares sample data, and starts the dashboard on loopback. Open [localhost:8501](http://localhost:8501). If port 8501 is busy, run `.\run.ps1 -Port 8502` and open [localhost:8502](http://localhost:8502). Press **Ctrl+C** in the launcher terminal to stop the server.

## Demo walkthrough

| Demo | Dashboard steps | What to show |
| --- | --- | --- |
| **HSS patient risk** | Open **HSS Patient Monitoring**, choose **Sample Data**, and click **Train Model**. Inspect the top-ranked patient and lower the threshold from **0.50** to **0.40**. | The **December 1, 2026** sample moves from zero to two patients recommended for review. Two patients have insufficient data. Show the top patient's 45.2% model estimate and compare their recent vital readings with their earlier trends. |
| **ESS observed demand** | Open **ESS Demand Forecasting**, choose **Sample Data**, train, and select **Rose**. Change **Safety stock per product** from **0** to **10**. | The model forecasts **107.26 roses** for **December 1, 2026**, against a weekly baseline of **115**. With **66 usable roses**, the calculated order rises from **42 to 52**. |
| **Validation and reports** | Open **Data Quality and Agent Activity**, then **Model Performance**. Generate the submission files and open **Submission & Security Center**. | Show validation counts, holdout metrics, the final tables, and the verified security and test evidence. |

The sidebar also accepts UTF-8 CSV uploads up to 15 MB. Select a use case, choose **CSV Upload**, pick a file that follows the schema below, then click **Train Model**. HSS uploads require a fictional-data confirmation. Once trained, use the page controls to change the HSS probability threshold or ESS inventory settings. Those controls reuse the scored model outputs.

## How the system works

```mermaid
flowchart TD
    A["Synthetic sample or CSV upload"] --> B["Streamlit dashboard"]
    B --> C["Prediction agent"]
    C --> H["HSS: encrypt and authenticate raw input"]
    C --> E["ESS: validate product sales"]
    H --> P["Pseudonymize and build patient-day features"]
    P --> S["Check training security boundary"]
    E --> L["Build calendar lags and planned-event features"]
    S --> M["Train and compare on chronological holdout"]
    L --> M
    M --> D["Score next day and present results"]
    D --> R["Dashboard, approved exports and submission evidence"]
```

[PredictionAgent](agents/prediction_agent.py) coordinates input checks, feature preparation, training, evaluation, and forecasts. The app keeps trained models in the current dashboard session. Its activity log records timestamps, use-case codes, and processing states. Changing the selected input invalidates that use case's session result. The two workflows have separate models, settings, and outputs.

### HSS — Predict patient risk

| Aspect | Implementation |
| --- | --- |
| Input | Time-stamped readings grouped by a keyed patient pseudonym. Sample data covers 40 fictional patients from September through November 2026, with three scheduled daily readings. |
| Target | A patient-day is positive when any valid reading crosses **SpO₂ below 92%** or **systolic BP at least 160 mmHg**. A negative label requires three distinct complete readings and no crossing. Incomplete outcomes are excluded as unknown. The training target is the outcome on the next calendar day. |
| Features | Today's mean heart rate, systolic BP, and SpO₂, today's lowest SpO₂ and highest systolic BP, changes versus the previous seven calendar days, three-day SpO₂ change, today's threshold status, and reading coverage. |
| Model and baseline | Balanced logistic regression with training-fitted median imputation and scaling. The persistence baseline uses today's threshold status as tomorrow's prediction. |
| Output | Per-patient estimated probability, recent vital readings, descriptive trends, review category, and data quality. A patient needs at least one complete reading on the scoring day and prior readings on three of the preceding seven days. Smaller histories surface as **Insufficient data**. |

The **probability threshold** defaults to 0.50 and determines which scoreable records are flagged for review. The dashboard shows recall and false alarms at the selected threshold. The input thresholds and model probabilities are specific to the exercise dataset. Descriptive trends summarize prior readings and carry no clinical or causal interpretation. [HSS implementation](models/hss_model.py)

### ESS — Predict next-day flower sales

| Aspect | Implementation |
| --- | --- |
| Input | Product-day sales for **Rose**, **Marigold**, **Lily**, and **Orchid** in the sample. The synthetic history spans January 2025 to November 2026 and includes missing dates, promotional effects, and stockouts. |
| Target | Actual recorded units sold for the forecast date. A missing sale stays missing. |
| Features | Sales 1, 7, and 14 calendar days earlier, trailing 7- and 28-day means, flower type, weekday, weekend, month, and recent stockout history. The sample uses promotions and events from a schedule known before the forecast. Uploaded sales use calendar and historical features with planned events and promotions disabled. |
| Model and baseline | Random forest regressor with 50 trees, training-fitted median imputation, and one-hot product encoding. The baseline uses sales from the same weekday one week earlier. |
| Output | Next-day model and baseline forecasts, usable inventory, safety stock, order quantity, potential shortage, and stockout context. Enter usable inventory to calculate purchase quantities for an uploaded dataset. |

```text
recommended_order = max(0, ceil(forecast + safety_stock - usable_inventory))
potential_shortage = max(0, ceil(forecast - usable_inventory))
```

Recorded sales can understate customer demand during stockouts. The purchase formula supports basic planning. Shelf life, costs, and replenishment lead times sit outside the MVP. [ESS implementation](models/ess_model.py)

### CSV input contract

| Use case | Required fields | Optional fields |
| --- | --- | --- |
| HSS | `patient_id`, `timestamp`, `heart_rate`, `systolic_bp`, `spo2` | `device_id`, `age`, `diastolic_bp`, `glucose`, `steps` and fictional identity fields used in the sample generator |
| ESS | `date`, `flower_type`, `units_sold` | `opening_stock`, `closing_stock`, `units_wasted`, `price`, `promotion`, `event`, `stockout_flag` |

Use ISO dates such as `2026-11-30` and ISO HSS timestamps such as `2026-11-30T07:00:00Z`. HSS timestamps are grouped by UTC calendar day. Provide one ESS sales row per product and calendar day. Validation removes exact duplicates and reports missing dates, conflicting ESS product-day rows, invalid measurements, sales and inventory values, and other gaps. Unknown readings, risk outcomes, and sales are preserved as missing. Training and evaluation require enough usable history to create calendar features and holdout rows, and HSS training requires both outcome classes.

## Evaluation and verified results

The sample uses chronological splits by **target date**. HSS uses an October 31, 2026 cutoff and ESS uses a September 1, 2026 cutoff. Other date ranges use the first 80% of distinct eligible target dates for training. Model preprocessing learns from training rows. Each model uses the same holdout rows as its baseline.

<!-- GENERATED-METRICS:START -->
| Holdout metric | Baseline | ML model |
| --- | --- | --- |
| HSS Accuracy | 97.2% | 91.8% |
| HSS Precision | 66.0% | 32.4% |
| HSS Recall | 67.3% | 89.8% |
| HSS F1-score | 66.7% | 47.6% |
| HSS False negatives | 16 | 5 |
| HSS False positives | 17 | 92 |
| HSS ROC-AUC | 0.829 | 0.971 |
| ESS MAE (units) | 8.21 | 6.32 |
| ESS RMSE (units) | 11.71 | 9.06 |
| ESS WAPE | 11.74% | 9.03% |

At threshold 0.50, HSS improved recall and generated more false alarms. ESS reduced MAE by 23.1%.

HSS used 2,125 training rows and 1,183 holdout rows. ESS used 2,369 training rows and 356 holdout rows.

Recorded verification on Python 3.13.14 passed 40/40 tests, including 15 security tests. Local startup status was passed.

Run the release command below to regenerate the detailed comparison and execution evidence.
<!-- GENERATED-METRICS:END -->

## Security and reproducibility

Before fitting HSS, the [security boundary](security/security_validator.py) encrypts raw records with Fernet, authenticates the encrypted input, pseudonymizes patient IDs with HMAC-SHA256, and checks the numeric feature allowlist and activity log. Direct identifiers stay out of model features. HSS prediction exports from uploaded files use encrypted storage. A plaintext HSS submission export is available for the independently generated fictional demonstration.

For normal use, the Windows launcher provisions both secrets for the session when neither is set. For manual commands, `.\generate_keys.ps1` sets `HSS_ENCRYPTION_KEY` and `HSS_HMAC_SECRET` in the current PowerShell session without printing their values. Both keys must be present and distinct. Store persistent keys in an external secret store if you need to decrypt the same file or reproduce the same patient pseudonyms across sessions. The public repository includes source, tests, and documentation. It excludes local keys, datasets, logs, and generated patient and submission outputs.

### Run tests and build the submission

```powershell
python -m venv --without-pip .venv
python -m pip --python .venv/Scripts/python.exe install -r requirements.txt
.\generate_keys.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m core.cli release
```

The release command runs pytest and a temporary localhost health check, rebuilds the synthetic demo reports using seed 42, and writes `PredictIQ_Submission.zip`. It generates `MODEL_COMPARISON.csv`, `DATA_GAPS.csv`, final HSS and ESS output CSVs, and security and test reports under `submission/`. Restart the dashboard if needed and open **Submission & Security Center** to view and download them.

To save sample input files locally, run `.\.venv\Scripts\python.exe -m core.cli samples` after setting both keys. The generator preserves existing files and stores raw HSS data as authenticated ciphertext. When a previously saved sample cannot be authenticated with a new key, the dashboard can generate a fresh in-memory synthetic sample.

## Project map

| Path | Responsibility |
| --- | --- |
| [app.py](app.py) | Dashboard pages, settings, charts, and downloads |
| [agents/](agents/) | Use-case dispatch, session state, and pipeline orchestration |
| [core/](core/) | Synthetic generation, validation, calendar features, evaluation, reports, and CLI |
| [models/](models/) | HSS classifier and ESS regressor with their respective baselines |
| [security/](security/) | Key validation, encryption, HMAC pseudonyms, and pre-fit checks |
| [tests/](tests/) | Model, data, security, and Streamlit workflow tests |
| [submission/](submission/) | Team and limitation notes, plus release reports after local generation |

## Roadmap

| Priority | Future work | What would establish progress |
| --- | --- | --- |
| 1 · Forecast validation | Add multiple rolling evaluation windows, rare-event slices for HSS, and forecast intervals for ESS. | Report performance variation by window and interval coverage. |
| 2 · Stockout demand | Collect lost-sale or request events, stock availability, and intraday replenishment data. Estimate unmet demand where those observations support it. | Backtest against uncensored or replenished periods and compare purchasing errors. |
| 3 · Perishable purchasing | Add lead time, pack sizes, shelf life, and spoilage and shortage costs. | Compare order policies using inventory service levels and waste. |
| 4 · HSS evidence and governance | Define outcomes with clinicians, validate calibration and performance under an approved study, and design access, retention, and auditing controls. | Establish independent validation and clinical and privacy review before any patient-facing use. |

See [unresolved issues](submission/UNRESOLVED_ISSUES.md) and [team contributions](submission/TEAM_CONTRIBUTIONS.md). Individual team assignments are awaiting confirmation.
