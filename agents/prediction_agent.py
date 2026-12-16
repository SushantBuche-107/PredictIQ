import math
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd

from config import LOG
from core.data_validator import DataError, validate
from models import ess_model, hss_model
from security.key_manager import SecurityError, load_keys
from security.security_validator import protect_hss

HANDLERS = {"HSS": hss_model, "ESS": ess_model}


def _safe_row(row):
    return {name: (value.item() if isinstance(value, np.generic) and pd.notna(value)
                   else value if pd.notna(value) else None) for name, value in row.items()}


class PredictionAgent:
    def __init__(self, log_path=LOG):
        self.models = {}
        self.results = {}
        self.state = "IDLE"
        self.events = []
        self.log_path = log_path

    def _state(self, use_case, state):
        self.state = state
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        event = {"time_utc": when, "use_case": use_case, "state": state}
        self.events.append(event)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(f"{when} {use_case} {state}\n")

    def clear(self, use_case):
        self.models.pop(use_case, None)
        self.results.pop(use_case, None)

    def validate_data(self, use_case, dataframe):
        if use_case == "HSS":
            return protect_hss(dataframe).report
        return validate("ESS", dataframe)[1]

    def prepare_data(self, use_case, dataframe, config=None):
        handler = HANDLERS[use_case]
        if use_case == "HSS":
            return handler.prepare(dataframe)
        return handler.prepare(dataframe, config or {})

    def train(self, use_case, dataframe, config=None):
        self.clear(use_case)
        return self._fit(use_case, self.prepare_data(use_case, dataframe, config), config or {})

    def _fit(self, use_case, prepared, config):
        state = HANDLERS[use_case].train(prepared, config | {"log_path": self.log_path})
        self.models[use_case] = state
        return state

    def _settings(self, inputs):
        settings = dict(inputs or {})
        settings.setdefault("threshold", .5)
        settings.setdefault("safety_stock", 0)
        threshold = settings["threshold"]
        safety = settings["safety_stock"]
        stock = settings.get("inventory", {}).values()
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("The HSS threshold must be between zero and one.")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in (safety, *stock)):
            raise ValueError("Usable inventory and safety stock must be non-negative numbers.")
        return settings

    def evaluate(self, use_case, threshold=.5):
        state = self.models[use_case]
        model, baseline = HANDLERS[use_case].evaluate(state, self._settings({"threshold": threshold})["threshold"])
        counts = {"Training rows": state.split["train_rows"], "Testing rows": state.split["test_rows"]}
        return model | counts, baseline | counts

    def predict(self, use_case, inputs=None):
        if use_case == "HSS":
            load_keys()
        return [_safe_row(row) for row in HANDLERS[use_case].predict(self.models[use_case], self._settings(inputs))]

    def explain(self, use_case, predictions):
        key, explanation = (("PseudonymousPatientId", "ContributingTrends") if use_case == "HSS"
                            else ("FlowerType", "StockoutLimitation"))
        return [{key: row[key], "explanation": row[explanation]} for row in predictions]

    def refresh(self, use_case, inputs=None):
        result = self.results[use_case]
        settings = self._settings(inputs)
        start = perf_counter()
        if use_case == "HSS" and result["settings"].get("threshold") != settings["threshold"]:
            result["model_metrics"], result["baseline_metrics"] = self.evaluate(use_case, settings["threshold"])
        predictions = self.predict(use_case, settings)
        result.update(predictions=predictions, explanations=self.explain(use_case, predictions), settings=settings,
                      prediction_ms=round(1000 * (perf_counter() - start), 1))
        return result

    def run_pipeline(self, use_case, dataframe, config=None):
        if use_case not in HANDLERS:
            raise ValueError("Choose HSS or ESS.")
        start = perf_counter()
        config = self._settings(config)
        self.clear(use_case)
        self.events = []
        result = dict(status="failed", use_case=use_case, data_quality={}, model_metrics={}, baseline_metrics={},
                      predictions=[], explanations=[], execution_time_ms=0, warnings=[], security={})
        try:
            self._state(use_case, "VALIDATING")
            if not isinstance(dataframe, pd.DataFrame):
                raise DataError("Provide a tabular CSV dataset.")
            self._state(use_case, "PREPROCESSING")
            prepared = self.prepare_data(use_case, dataframe, config)
            result["data_quality"] = prepared[-1]
            self._state(use_case, "TRAINING")
            started = perf_counter()
            fitted = self._fit(use_case, prepared, config)
            training_ms = round(1000 * (perf_counter() - started), 1)
            self._state(use_case, "EVALUATING")
            model, baseline = self.evaluate(use_case, config["threshold"])
            self._state(use_case, "PREDICTING")
            started = perf_counter()
            predictions = self.predict(use_case, config)
            prediction_ms = round(1000 * (perf_counter() - started), 1)
            self._state(use_case, "COMPLETED")
            result.update(status="completed", model_metrics=model, baseline_metrics=baseline,
                          predictions=predictions, explanations=self.explain(use_case, predictions),
                          security=getattr(fitted, "security", {}), split=fitted.split, settings=config,
                          completed_at=self.events[-1]["time_utc"], training_ms=training_ms,
                          prediction_ms=prediction_ms)
        except (SecurityError, DataError) as error:
            self.clear(use_case)
            self._state(use_case, "FAILED")
            if isinstance(error, DataError) and error.report:
                result["data_quality"] = error.report
            result["warnings"].append(str(error))
        result["warnings"].extend(result["data_quality"].get("warnings", []))
        result["events"] = list(self.events)
        result["execution_time_ms"] = round(1000 * (perf_counter() - start), 1)
        self.results[use_case] = result
        return result
