from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SUBMISSION = ROOT / "submission"
LOG = ROOT / "logs" / "application.log"
SEED = 42
FLOWERS = ("Rose", "Marigold", "Lily", "Orchid")
HSS_CUTOFF = "2026-10-31"
ESS_CUTOFF = "2026-09-01"
SPO2_LIMIT = 92
BP_LIMIT = 160
READINGS_PER_DAY = 3
MAE_IMPROVEMENT = "MAE improvement (%)"
DISCLAIMER = "Synthetic demonstration data only. HSS predictions support clinician review and are not medical diagnoses."
