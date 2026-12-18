import io
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

TUS_FEATURE_NAMES = [
    "Overshoot / Tol Ratio",
    "Under-Temp / Tol Ratio",
    "Steady Spread / Tol Ratio",
    "Mean Offset / Tol Ratio",
    "Front-vs-Rear Gradient / Tol",
    "Top-vs-Bottom Gradient / Tol",
    "Max Single-TC Outlier / Tol",
    "Late-Soak Max Drift / Tol",
]

FAULT_ACTIONS = {
    "Healthy Uniform Furnace": "No corrective action required; continue scheduled AMS 2750H SAT/TUS cadence.",
    "Door-Seal Cold Leak (Front Zone)": "Inspect front door perimeter gasket, vestibule insulation, and front-zone heating elements.",
    "PID Ramp Overshoot": "De-tune PID proportional/integral ramp gain and inspect solid-state relays (SSRs) for sticking.",
    "Single-TC Calibration Drift": "Cross-check suspect TUS wire continuity, extension jack polarity, and calibration certificate.",
    "Asymmetric Warm Offset (Tunable)": "Open Step C TUS Offset Optimizer to re-center controller within AMS 2750H §3.2.6.1.2 limits.",
}


def find_local_data_file(filename: str) -> Path | None:
    """Search data/<filename> and ./<filename> relative to the project folder."""
    base = Path(__file__).resolve().parent
    for candidate in (base / "data" / filename, base / filename):
        if candidate.exists():
            return candidate
    return None


def is_graphtec_gl840(raw_bytes: bytes) -> bool:
    """Detect GRAPHTEC GL-series logger CSV exports from header signature."""
    head = raw_bytes[:600].decode("utf-8", errors="replace")
    return ("GRAPHTEC" in head) and ("GL840" in head or "Amp setting" in head)


def parse_graphtec_gl840(raw_bytes: bytes, max_rows: int = 1200) -> tuple[pd.DataFrame | None, dict]:
    """Parse raw GRAPHTEC GL840 multi-channel CSV (auto-skipping 32 metadata rows + units row)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    meta = {"vendor": "GRAPHTEC", "model": "GL840", "sampling": "Unknown", "tc_type": "Unknown"}
    header_idx = None

    for idx, line in enumerate(lines[:65]):
        s = line.strip()
        if s.startswith("Vendor,"):
            meta["vendor"] = s.split(",", 1)[1].strip()
        elif s.startswith("Model,"):
            meta["model"] = s.split(",", 1)[1].strip()
        elif s.startswith("Sampling,"):
            meta["sampling"] = s.split(",", 1)[1].strip()
        elif s.startswith("Start time,"):
            meta["start_time"] = s.split(",", 1)[1].strip()
        elif s.startswith("CH1,"):
            parts = [p.strip() for p in s.split(",")]
            if len(parts) >= 5:
                meta["tc_type"] = parts[4]
        elif s.startswith("No.,") and "CH1" in s:
            header_idx = idx
            break

    if header_idx is None:
        return None, meta

    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    if len(df) > 0 and str(df.iloc[0, 0]).strip().upper() == "NO.":
        df = df.iloc[1:].reset_index(drop=True)

    time_cols = [c for c in df.columns if "Date" in c or "Time" in c]
    ch_cols = [c for c in df.columns if c.strip().startswith("CH")]
    if not time_cols or not ch_cols:
        return None, meta

    ts = pd.to_datetime(df[time_cols[0]], errors="coerce")
    valid_ts = ts.notna()
    df = df[valid_ts].reset_index(drop=True)
    ts = ts[valid_ts].reset_index(drop=True)

    time_min = (ts - ts.iloc[0]).dt.total_seconds() / 60.0
    out = pd.DataFrame({"Time_min": np.round(time_min.to_numpy(dtype=float), 2)})
    for c in ch_cols:
        out[c.strip()] = pd.to_numeric(df[c], errors="coerce")

    ch_clean = [c.strip() for c in ch_cols]
    meta["total_rows"] = len(out)
    meta["channels"] = len(ch_clean)
    meta["dt_min"] = float(np.median(np.diff(out["Time_min"]))) if len(out) > 1 else 0.0
    meta["temp_min_c"] = float(out[ch_clean].min().min())
    meta["temp_max_c"] = float(out[ch_clean].max().max())

    if max_rows and len(out) > max_rows:
        out = out.iloc[:max_rows].reset_index(drop=True)
        meta["truncated_to"] = max_rows
    else:
        meta["truncated_to"] = len(out)

    return out, meta


def extract_tus_features(df: pd.DataFrame, setpoint_c: float, tol_c: float) -> np.ndarray:
    """Extract 8 physics-informed spatial-temporal features from any multi-TC TUS log."""
    tc_cols = [c for c in df.columns if c != "Time_min"]
    tol = max(float(tol_c), 0.5)
    vals = df[tc_cols].to_numpy(dtype=float)
    t = df["Time_min"].to_numpy(dtype=float)
    n = len(df)
    steady_mask = t >= (t.max() - 30.0) if n > 5 else np.ones(n, dtype=bool)
    steady = vals[steady_mask]
    if len(steady) == 0:
        steady = vals

    overshoot_r = float(np.nanmax(vals) - setpoint_c) / tol
    undertemp_r = float(setpoint_c - np.nanmin(steady)) / tol
    spread_r = float(np.nanmax(steady) - np.nanmin(steady)) / tol
    mean_off_r = float(np.nanmean(steady) - setpoint_c) / tol

    front_idx = [i for i, c in enumerate(tc_cols) if "Front" in c]
    rear_idx = [i for i, c in enumerate(tc_cols) if "Rear" in c]
    top_idx = [i for i, c in enumerate(tc_cols) if "Top" in c]
    bot_idx = [i for i, c in enumerate(tc_cols) if "Bot" in c]

    if front_idx and rear_idx:
        fr_grad = float(np.nanmean(steady[:, rear_idx]) - np.nanmean(steady[:, front_idx])) / tol
    else:
        mid = max(1, len(tc_cols) // 2)
        fr_grad = float(np.nanmean(steady[:, mid:]) - np.nanmean(steady[:, :mid])) / tol

    if top_idx and bot_idx:
        tb_grad = float(np.nanmean(steady[:, top_idx]) - np.nanmean(steady[:, bot_idx])) / tol
    else:
        tb_grad = 0.0

    tc_means = np.nanmean(steady, axis=0)
    med = float(np.nanmedian(tc_means))
    single_outlier_r = float(np.nanmax(np.abs(tc_means - med))) / tol

    if len(steady) >= 6:
        k = max(2, len(steady) // 3)
        drift_per_tc = np.abs(np.nanmean(steady[-k:], axis=0) - np.nanmean(steady[:k], axis=0))
        late_drift_r = float(np.nanmax(drift_per_tc)) / tol
    else:
        late_drift_r = 0.0

    feats = np.array([
        overshoot_r, undertemp_r, spread_r, mean_off_r,
        fr_grad, tb_grad, single_outlier_r, late_drift_r,
    ], dtype=float)
    return np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)


def train_tus_fault_classifier(tc_names: list[str], n_per_class: int = 80, seed: int = 42) -> dict:
    """Train physics-informed RandomForestClassifier for automated TUS root-cause diagnosis."""
    if not SKLEARN_AVAILABLE:
        return {"available": False}

    rng = np.random.default_rng(seed)
    classes = list(FAULT_ACTIONS.keys())
    X_list, y_list = [], []
    time_min = np.arange(0, 102, 2)

    for label in classes:
        for _ in range(n_per_class):
            sp = float(rng.choice([121.0, 230.0, 475.0, 718.0, 730.0]))
            tol = float(rng.choice([3.0, 6.0, 8.0, 10.0]))
            data = {"Time_min": time_min}
            drift_target = int(rng.integers(0, len(tc_names)))
            for idx, name in enumerate(tc_names):
                tau = 10.5 + rng.uniform(-1.5, 1.8)
                noise = rng.normal(0, 0.22, size=len(time_min))
                if label == "Asymmetric Warm Offset (Tunable)":
                    bias = rng.uniform(0.65, 1.15) * tol + rng.uniform(-0.28, 0.28) * tol
                else:
                    bias = rng.uniform(-0.34, 0.34) * tol
                curve = 25.0 + (sp - 25.0 + bias) * (1.0 - np.exp(-time_min / tau)) + noise

                if label == "Door-Seal Cold Leak (Front Zone)" and "Front" in name:
                    curve -= tol * rng.uniform(0.85, 1.50) * (1.0 - np.exp(-time_min / 15.0))
                elif label == "PID Ramp Overshoot" and idx in [2, 3, 4, 8]:
                    peak = tol * rng.uniform(1.15, 2.00)
                    t_pk = rng.uniform(28.0, 40.0)
                    curve += peak * np.exp(-((time_min - t_pk) ** 2) / (2 * 5.0 ** 2))
                elif label == "Single-TC Calibration Drift" and idx == drift_target:
                    sign = rng.choice([-1.0, 1.0])
                    rate = tol * rng.uniform(0.035, 0.075)
                    curve += sign * np.where(time_min > 36, (time_min - 36) * rate, 0.0)
                data[name] = curve

            X_list.append(extract_tus_features(pd.DataFrame(data), sp, tol))
            y_list.append(label)

    X = np.vstack(X_list)
    y = np.array(y_list)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=seed)
    clf.fit(X_tr, y_tr)
    holdout_acc = float(accuracy_score(y_te, clf.predict(X_te)))

    return {
        "available": True,
        "model": clf,
        "holdout_acc": holdout_acc,
        "feature_names": TUS_FEATURE_NAMES,
        "importances": clf.feature_importances_.tolist(),
    }


def diagnose_tus_fault(bundle: dict, df: pd.DataFrame, setpoint_c: float, tol_c: float) -> dict:
    """Predict probable TUS root cause with class probabilities and physical feature values."""
    if not bundle.get("available"):
        return {"available": False}
    feats = extract_tus_features(df, setpoint_c, tol_c)
    clf = bundle["model"]
    probs = clf.predict_proba(feats.reshape(1, -1))[0]
    classes = list(clf.classes_)
    top_idx = int(np.argmax(probs))
    pred_label = classes[top_idx]

    prob_df = pd.DataFrame({
        "Fault Signature": classes,
        "Confidence (%)": np.round(probs * 100.0, 1),
    }).sort_values("Confidence (%)", ascending=False).reset_index(drop=True)

    feat_df = pd.DataFrame({
        "Feature": bundle["feature_names"],
        "Measured Value": np.round(feats, 2),
        "RF Importance (%)": np.round(np.array(bundle["importances"]) * 100.0, 1),
    }).sort_values("RF Importance (%)", ascending=False).reset_index(drop=True)

    return {
        "available": True,
        "predicted_fault": pred_label,
        "confidence_pct": float(probs[top_idx] * 100.0),
        "recommended_action": FAULT_ACTIONS.get(pred_label, "Inspect furnace control and sensor logs."),
        "prob_df": prob_df,
        "feat_df": feat_df,
    }


def load_tu_berlin_npz(source) -> dict:
    """Load TU Berlin 12-TC experimental dataset (.npz path or BytesIO/uploaded file)."""
    npz = np.load(source, allow_pickle=True)
    data_c = npz["data"].astype(np.float64) - 273.15
    mask = npz["mask"].astype(bool)
    seq_ids = npz["seq_ids"].astype(int)
    feat_names = [str(x) for x in npz["feature_names"]]
    seq_peaks = np.nanmax(data_c, axis=(1, 2))
    return {
        "data_c": data_c,
        "mask": mask,
        "seq_ids": seq_ids,
        "feature_names": feat_names,
        "seq_peaks": seq_peaks,
        "n_sequences": int(data_c.shape[0]),
        "n_steps": int(data_c.shape[1]),
        "n_channels": int(data_c.shape[2]),
    }


def _anomaly_summary_features(res_mat: np.ndarray, chan_std: np.ndarray) -> np.ndarray:
    """Compact 3D standardized residual summary [max|z|, 2nd_max|z|, RMS_z] per timestep."""
    z = np.abs(res_mat) / np.maximum(chan_std, 0.1)
    z_sorted = np.sort(z, axis=1)
    return np.column_stack([z_sorted[:, -1], z_sorted[:, -2], np.sqrt(np.mean(z ** 2, axis=1))])


def train_tu_berlin_ml_suite(dataset: dict, seed: int = 42) -> dict:
    """Train 12 leave-one-channel-out Ridge Virtual Sensors + IsolationForest drift detector."""
    if not SKLEARN_AVAILABLE:
        return {"available": False}

    data_c = dataset["data_c"]
    mask = dataset["mask"]
    seq_ids = dataset["seq_ids"]
    feat_names = dataset["feature_names"]
    n_ch = dataset["n_channels"]

    idx_all = np.arange(len(seq_ids))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.2, random_state=seed, stratify=seq_ids)

    X_tr = data_c[tr_idx][mask[tr_idx]]
    X_te = data_c[te_idx][mask[te_idx]]

    models = {}
    metrics_rows = []
    for ch in range(n_ch):
        other = [j for j in range(n_ch) if j != ch]
        reg = Ridge(alpha=1.0).fit(X_tr[:, other], X_tr[:, ch])
        pred_te = reg.predict(X_te[:, other])
        models[ch] = reg
        metrics_rows.append({
            "Channel": feat_names[ch],
            "Holdout_MAE_C": round(float(mean_absolute_error(X_te[:, ch], pred_te)), 3),
            "Holdout_R2": round(float(r2_score(X_te[:, ch], pred_te)), 5),
        })

    # Sequence-baseline-centered residuals on training runs for IsolationForest
    centered_blocks = []
    for i in tr_idx:
        seq = data_c[i][mask[i]]
        if len(seq) < 30:
            continue
        base_end = max(10, int(len(seq) * 0.15))
        rm = np.zeros_like(seq)
        for ch in range(n_ch):
            other = [j for j in range(n_ch) if j != ch]
            r = seq[:, ch] - models[ch].predict(seq[:, other])
            rm[:, ch] = r - np.mean(r[:base_end])
        centered_blocks.append(rm)

    all_centered = np.vstack(centered_blocks)
    chan_std = np.std(all_centered, axis=0)

    F_tr = _anomaly_summary_features(all_centered, chan_std)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(F_tr), size=min(15000, len(F_tr)), replace=False)
    iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=seed)
    iso.fit(F_tr[sub])

    metrics_df = pd.DataFrame(metrics_rows)
    return {
        "available": True,
        "models": models,
        "iso_forest": iso,
        "chan_std": chan_std,
        "train_indices": sorted([int(i) for i in tr_idx]),
        "test_indices": sorted([int(i) for i in te_idx]),
        "metrics_df": metrics_df,
        "mean_mae_c": float(metrics_df["Holdout_MAE_C"].mean()),
        "mean_r2": float(metrics_df["Holdout_R2"].mean()),
        "feature_names": feat_names,
    }


def inject_sensor_fault(
    seq_clean: np.ndarray,
    target_ch: int,
    fault_type: str,
    magnitude_c: float,
    start_frac: float = 0.35,
) -> np.ndarray:
    """Inject realistic thermocouple fault into a clean real experimental sequence."""
    corrupted = seq_clean.copy()
    n_s = len(corrupted)
    t_idx = np.arange(n_s, dtype=float)
    t0 = int(n_s * start_frac)

    if fault_type == "No Fault (Clean Experimental Run)":
        return corrupted
    if fault_type == "Silent Gradual Ramp Drift":
        ramp = np.where(t_idx >= t0, (t_idx - t0) / max(n_s - t0, 1) * magnitude_c, 0.0)
        corrupted[:, target_ch] += ramp
    elif fault_type == "Sudden Step / Calibration Bias":
        corrupted[t0:, target_ch] += magnitude_c
    elif fault_type == "Open-Circuit / Complete Dropout":
        corrupted[t0:, target_ch] = 25.0
    return corrupted


def analyze_experimental_sequence(
    suite: dict,
    seq_clean: np.ndarray,
    seq_corrupted: np.ndarray,
    target_ch: int,
    start_frac: float = 0.35,
) -> dict:
    """Run IsolationForest drift detection, channel localization & Virtual Sensor reconstruction."""
    models = suite["models"]
    iso = suite["iso_forest"]
    chan_std = suite["chan_std"]
    feat_names = suite["feature_names"]
    n_s, n_ch = seq_corrupted.shape
    base_end = max(10, int(n_s * min(0.15, start_frac * 0.6)))

    res_mat = np.zeros_like(seq_corrupted)
    rank_rows = []
    for ch in range(n_ch):
        other = [j for j in range(n_ch) if j != ch]
        pred = models[ch].predict(seq_corrupted[:, other])
        r = seq_corrupted[:, ch] - pred
        early_bias = float(np.mean(r[:base_end]))
        r_c = r - early_bias
        res_mat[:, ch] = r_c

        late_shift = float(np.mean(r_c[int(n_s * 0.70):]))
        max_dev = float(np.max(np.abs(r_c)))
        z_late = abs(late_shift) / max(float(chan_std[ch]), 0.1)
        z_peak = max_dev / max(float(chan_std[ch]), 0.1)
        rank_rows.append({
            "Channel": feat_names[ch],
            "Late_Drift_Shift_C": round(late_shift, 2),
            "Peak_Residual_C": round(max_dev, 2),
            "Drift_Z_Score": round(z_late, 2),
            "Peak_Z_Score": round(z_peak, 2),
            "Status": "DRIFT / FAULT" if (z_late >= 2.2 or z_peak >= 3.8) else "NORMAL",
        })

    rank_df = pd.DataFrame(rank_rows).sort_values("Peak_Z_Score", ascending=False).reset_index(drop=True)
    detected_channel = str(rank_df.iloc[0]["Channel"])

    F_seq = _anomaly_summary_features(res_mat, chan_std)
    iso_preds = iso.predict(F_seq)
    anomaly_mask = iso_preds == -1
    anomaly_pct = float(anomaly_mask.mean() * 100.0)

    # Virtual sensor reconstruction for target channel (anchored to healthy early baseline)
    other_t = [j for j in range(n_ch) if j != target_ch]
    raw_virtual = models[target_ch].predict(seq_corrupted[:, other_t])
    anchor_offset = float(np.mean(seq_corrupted[:base_end, target_ch] - raw_virtual[:base_end]))
    virtual_recon = raw_virtual + anchor_offset

    t0 = int(n_s * start_frac)
    fault_mae_raw = float(mean_absolute_error(seq_clean[t0:, target_ch], seq_corrupted[t0:, target_ch]))
    fault_mae_recon = float(mean_absolute_error(seq_clean[t0:, target_ch], virtual_recon[t0:]))
    full_mae_recon = float(mean_absolute_error(seq_clean[:, target_ch], virtual_recon))

    return {
        "detected_channel": detected_channel,
        "rank_df": rank_df,
        "anomaly_mask": anomaly_mask,
        "anomaly_pct": anomaly_pct,
        "virtual_recon": virtual_recon,
        "target_residual": res_mat[:, target_ch],
        "fault_mae_raw": fault_mae_raw,
        "fault_mae_recon": fault_mae_recon,
        "full_mae_recon": full_mae_recon,
    }