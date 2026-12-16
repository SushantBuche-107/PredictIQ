import re
from dataclasses import dataclass, field

import numpy as np

from config import LOG
from core.data_validator import HSS_REQUIRED, validate
from security.key_manager import SecurityError, load_keys
from security.phi_encryption import decrypt_frame, encrypt_frame
from security.pseudonymization import pseudonymize

DIRECT_FIELDS = ("patient_id", "patient_name", "name", "date_of_birth", "dob", "email",
                 "email_address", "phone", "phone_number", "device_id")
PSEUDONYM = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class ProtectedHSS:
    cleaned: object = field(repr=False)
    report: dict
    token: bytes = field(repr=False)


def protect_hss(source):
    keys = load_keys()
    token = encrypt_frame(source, keys)
    raw = decrypt_frame(token, keys)
    cleaned, report = validate("HSS", raw)
    identifiers = cleaned.pop("patient_id")
    mapping = {value: pseudonymize(value, keys.hmac_secret) for value in identifiers.unique()}
    cleaned["patient_key"] = identifiers.map(mapping)
    # Keep only the readings needed by the model. Optional data is evaluated for quality in memory.
    fields = [column for column in HSS_REQUIRED if column != "patient_id"]
    return ProtectedHSS(cleaned[["patient_key", *fields]], report, token)


def validate_training_boundary(protected, training, feature_allowlist, *, log_path=LOG):
    keys = load_keys()
    if not isinstance(protected, ProtectedHSS) or not protected.token:
        raise SecurityError("Training requires authenticated encryption of the raw HSS records.")
    raw = decrypt_frame(protected.token, keys)
    allowed = ["patient_key", *[column for column in HSS_REQUIRED if column != "patient_id"]]
    identifiers = raw["patient_id"].dropna().str.strip()
    expected = {pseudonymize(value, keys.hmac_secret) for value in identifiers.unique() if value}
    if list(protected.cleaned.columns) != allowed or not protected.cleaned["patient_key"].isin(expected).all():
        raise SecurityError("The HSS preprocessing boundary contains unauthorized identifiers or columns.")
    if list(training.columns) != list(feature_allowlist) or set(DIRECT_FIELDS).intersection(training.columns):
        raise SecurityError("The HSS model feature matrix violates the approved column list.")
    if any(dtype.kind not in "biuf" for dtype in training.dtypes) or np.isinf(training.to_numpy(dtype=float)).any():
        raise SecurityError("The HSS model feature matrix must contain finite or missing numerical values.")

    if log_path and log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        for field_name in DIRECT_FIELDS:
            if field_name in raw:
                for value in raw[field_name].dropna().str.strip().unique():
                    if value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text):
                        raise SecurityError("Sensitive values were detected in the application activity log.")
    return {"encryption": "Verified", "pseudonymization": "Verified",
            "training_boundary": "Verified", "activity_log_scan": "Passed",
            "approved_features": len(feature_allowlist)}
