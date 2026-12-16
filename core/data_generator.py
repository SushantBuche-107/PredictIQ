import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from config import DATA, FLOWERS, SEED
from security.key_manager import SecurityError, load_keys
from security.phi_encryption import decrypt_frame, encrypt_frame, read_csv, write_bytes

# Fixed exercise calendar dates. Promotion dates are scheduled deterministically.
DIWALI = (pd.Timestamp("2025-10-20"), pd.Timestamp("2026-11-08"))


def plans(dates, flower):
    offset = FLOWERS.index(flower) if flower in FLOWERS else 0
    valentines = (dates.month == 2) & (dates.day == 14)
    diwali = np.logical_or.reduce([abs(dates - day).days <= 1 for day in DIWALI])
    promotion = (dates.day_of_year + offset * 3) % 17 == 0
    return promotion.astype(int), np.select([valentines, diwali], ["Valentine's Day", "Diwali"], default="")


def hss_sample(seed=SEED):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-09-01", "2026-11-30", freq="D")
    t = np.arange(len(days))
    frames = []
    for n in range(40):
        fluctuations = np.sin(t / 4 + n) * 0.55
        for center in rng.choice(t[5:-5], 3, replace=False):
            if n % 5:
                fluctuations += rng.uniform(1.0, 3.9) * np.maximum(0, 1 - abs(t - center) / rng.integers(3, 12))
        if n % 7 == 0:
            fluctuations += np.maximum(0, 1 - abs(t - (45 + n % 13)) / 15) * 4.0
        hr = rng.uniform(63, 91) + fluctuations * 3
        bp = rng.uniform(116, 148) + fluctuations * 5.5
        oxygen = rng.uniform(94.4, 98.8) - fluctuations
        main = {
            "patient_id": f"P{n + 1:03}",
            "patient_name": f"Fictional Patient {n + 1:03}",
            "date_of_birth": f"{1940 + (n * 7) % 62}-{1 + n % 12:02}-15",
            "email": f"fictional.patient.{n + 1:03}@example.invalid",
            "phone": f"+1-202-555-{100 + n:04}",
            "device_id": np.where(np.repeat(t, 3) >= (43 if n % 8 == 0 else 999),
                                  f"SIM-{n + 1:03}-B", f"SIM-{n + 1:03}-A"),
            "timestamp": (days.repeat(3) + pd.to_timedelta(np.tile([7, 14, 21], len(t)), unit="h"))
                         .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "heart_rate": np.round(np.repeat(hr, 3) + rng.normal(0, 3.0, len(t) * 3), 1),
            "systolic_bp": np.round(np.repeat(bp, 3) + rng.normal(0, 4.5, len(t) * 3), 1),
            "diastolic_bp": np.round(rng.normal(78, 6, len(t) * 3), 1),
            "spo2": np.round(np.minimum(100, np.repeat(oxygen, 3) + rng.normal(0, .55, len(t) * 3)), 1),
            "glucose": np.round(rng.normal(106, 13, len(t) * 3), 1),
            "steps": rng.integers(0, 4800, len(t) * 3),
        }
        frames.append(pd.DataFrame(main))
    raw = pd.concat(frames, ignore_index=True)
    original = len(raw)
    gaps = raw.index[(raw["patient_id"].isin(["P006", "P037"])) & raw["timestamp"].str.startswith("2026-11-30")]
    rows = rng.choice(raw.index.difference(gaps), 135, replace=False)
    missing, corrupt, timestamps, unnamed, variants, dupe = np.split(rows, [65, 82, 92, 97, 115])
    raw["spo2"] = raw["spo2"].astype(object)
    raw.loc[missing, "heart_rate"] = np.nan
    raw.loc[corrupt[:8], "spo2"] = "bad-reading"
    raw.loc[corrupt[8:], "spo2"] = 125
    raw.loc[timestamps, "timestamp"] = "bad-timestamp"
    raw.loc[unnamed, "patient_id"] = pd.NA
    raw.loc[variants, "timestamp"] = raw.loc[variants, "timestamp"].str.replace("T", " ").str.replace("Z", "+00:00")
    raw = pd.concat([raw.drop(gaps), raw.loc[dupe]], ignore_index=True)
    report = dict(seed=seed, pre_issue_rows=original, generated_rows=len(raw), start=str(days[0].date()),
                  end=str(days[-1].date()), patients=40, device_replacement_patients=5,
                  missing_heart_rate=len(missing), invalid_spo2=len(corrupt),
                  invalid_timestamps=len(timestamps), alternate_timestamps=len(variants),
                  missing_identifiers=len(unnamed), missing_day_readings=len(gaps), duplicate_rows=len(dupe))
    return raw, report


def ess_sample(seed=SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2026-11-30", freq="D")
    frames = []
    for index, flower in enumerate(FLOWERS):
        base = [94, 67, 52, 32][index]
        promotion, event = plans(dates, flower)
        season = 1 + 0.17 * np.cos(dates.day_of_year * 2 * np.pi / 365 + index)
        weekend = (dates.day_of_week >= 5).astype(float)
        event_lift = (event == "Valentine's Day") * [1.0, .15, .42, .39][index]
        event_lift += (event == "Diwali") * [.20, 1.10, .20, .15][index]
        demand = np.maximum(0, np.round(base * (season + .28 * weekend + .22 * promotion + event_lift)
                                         + rng.normal(0, base * .09, len(dates)))).astype(int)
        stock = np.round(base * (1.36 + .24 * weekend + rng.normal(0, .13, len(dates)))).astype(int)
        scarce = rng.choice(len(dates), 38, replace=False)
        stock[scarce] = (stock[scarce] * rng.uniform(.42, .74, len(scarce))).astype(int)
        sold = np.minimum(demand, stock)
        wasted = ((stock - sold) * rng.uniform(0, .22, len(dates))).astype(int)
        frames.append(pd.DataFrame(dict(
            date=dates, flower_type=flower, units_sold=sold, opening_stock=stock,
            closing_stock=stock - sold - wasted, units_wasted=wasted,
            price=[2.6, 1.2, 3.5, 5.1][index] * (1 - .12 * promotion),
            promotion=promotion, event=event, stockout_flag=(demand > stock).astype(int),
        )))
    raw = pd.concat(frames, ignore_index=True)
    original = len(raw)
    gaps, names, prices, promos, dupes = np.split(rng.choice(raw.index[30:-7], 94, replace=False), [22, 49, 64, 76])
    raw.loc[names, "flower_type"] = " " + raw.loc[names, "flower_type"].str.upper() + " "
    raw.loc[prices, "price"] = np.nan
    raw.loc[promos, "promotion"] = np.nan
    raw = pd.concat([raw.drop(gaps), raw.loc[dupes]], ignore_index=True)
    report = dict(seed=seed, pre_issue_rows=original, generated_rows=len(raw), start=str(dates[0].date()),
                  end=str(dates[-1].date()), missing_days=len(gaps), naming_variants=len(names),
                  missing_price=len(prices), missing_promotion=len(promos), duplicate_rows=len(dupes),
                  stockout_rows=int(raw["stockout_flag"].sum()))
    return raw, report


GENERATORS = {"HSS": hss_sample, "ESS": ess_sample}


def generate(use_case):
    started = perf_counter()
    frame, report = GENERATORS[use_case]()
    report["generation_ms"] = round(1000 * (perf_counter() - started), 1)
    return frame, report


def sample_data(use_case, directory=DATA):
    directory = Path(directory)
    provenance = directory / f"{use_case.lower()}_generation.json"
    path = directory / ("hss_patient_records.enc" if use_case == "HSS" else "ess_flower_sales.csv")
    if path.exists() and provenance.exists():
        manifest = json.loads(provenance.read_text(encoding="utf-8"))
        payload = path.read_bytes()
        # Sample designation is valid only for the exact generated payload.

        if manifest.get("sha256") == hashlib.sha256(payload).hexdigest():
            if use_case == "HSS":
                keys = load_keys()
                try:
                    frame = decrypt_frame(payload, keys)
                except SecurityError:
                    frame, report = generate(use_case)
                    report["cache_notice"] = "The saved HSS sample could not be authenticated with this key. A fresh synthetic sample was generated."
                    return frame, report
            else:
                frame = read_csv(payload)
            return frame, manifest["report"]
    # Generate independently if user data occupies the target paths.
    return generate(use_case)


def save_samples(cases=("HSS", "ESS"), directory=DATA):


    directory = Path(directory)
    output = {}
    for use_case in cases:
        path = directory / ("hss_patient_records.enc" if use_case == "HSS" else "ess_flower_sales.csv")
        manifest = directory / f"{use_case.lower()}_generation.json"
        if path.exists() or manifest.exists():
            output[use_case] = {"status": "existing files preserved"}
            continue
        frame, report = generate(use_case)
        if use_case == "HSS":
            contents = encrypt_frame(frame, load_keys())
        else:
            contents = frame.to_csv(index=False).encode("utf-8")
        write_bytes(path, contents)
        evidence = {"sha256": hashlib.sha256(contents).hexdigest(), "report": report}
        write_bytes(manifest, json.dumps(evidence, indent=2).encode("utf-8"))
        output[use_case] = report
    return output
