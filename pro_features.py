import hashlib
import io
import json
import math
import zipfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd

PLOT_CONFIG = {
    "displaylogo": False,
    "toImageButtonOptions": {"format": "png", "filename": "pyroguard2750_chart", "scale": 2},
}

K_AL7075_W_MK = 130.0  # Al 7075 thermal conductivity (W / m*K)


def c_to_f(temp_c: float) -> float:
    return round(float(temp_c) * 9.0 / 5.0 + 32.0, 1)


def delta_c_to_f(delta_c: float) -> float:
    return round(float(delta_c) * 9.0 / 5.0, 1)


def compute_sha256_stamp(parts: list) -> str:
    """16-character uppercase SHA-256 tamper-evident integrity fingerprint."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", errors="replace"))
        h.update(b"|")
    return h.hexdigest()[:16].upper()


def check_fti_accuracy(inst_cert_val: float, test_temp_c: float) -> dict:
    """AMS 2750H Table 6 Field Test Instrument accuracy guard (+/-0.6 C or +/-0.1%)."""
    limit_c = round(max(0.6, abs(float(test_temp_c)) * 0.001), 2)
    err_c = abs(float(inst_cert_val))
    return {"fti_pass": err_c <= limit_c, "fti_limit_c": limit_c, "fti_err_c": round(err_c, 2)}


def check_type_k_green_rot(tc_label: str, temp_c: float, is_vacuum: bool = False) -> str | None:
    """Warn on Type K selective chromium oxidation ('green rot') in 815-1040 C or vacuum >700 C."""
    is_k = ("Type K" in tc_label) or ("K / E" in tc_label)
    if is_k and ((815.0 <= float(temp_c) <= 1040.0) or (is_vacuum and float(temp_c) >= 700.0)):
        return (
            "TYPE K 'GREEN ROT' ALERT: Selective Cr oxidation in Chromel at 815-1040 °C "
            "(or marginal vacuum >700 °C) causes severe negative EMF drift. Switch to Type N or Type S."
        )
    return None


def forecast_sat_spc(x_vals, y_vals, allowed_sat: float, horizon: int = 2) -> dict:
    """OLS drift forecast with 95% prediction interval ribbon & next-cycle breach probability."""
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    df = max(n - 2, 1)
    s_eff = max(float(np.sqrt(np.sum(resid ** 2) / df)), 0.08)
    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2)) + 1e-9

    t_crit_map = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
    t_crit = t_crit_map.get(df, 2.05)

    future_x = np.arange(x.min(), x.max() + horizon + 1, 1.0)
    pred_y = slope * future_x + intercept
    pred_se = s_eff * np.sqrt(1.0 + (1.0 / n) + ((future_x - x_mean) ** 2) / sxx)
    upper_95 = pred_y + t_crit * pred_se
    lower_95 = pred_y - t_crit * pred_se

    next_idx = int(np.argmin(np.abs(future_x - (x.max() + 1.0))))
    mu_next = float(pred_y[next_idx])
    sd_next = float(pred_se[next_idx])

    def _norm_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    p_in = _norm_cdf((allowed_sat - mu_next) / sd_next) - _norm_cdf((-allowed_sat - mu_next) / sd_next)
    breach_prob = round(max(0.0, min(100.0, (1.0 - p_in) * 100.0)), 1)

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "future_x": future_x,
        "pred_y": pred_y,
        "upper_95": upper_95,
        "lower_95": lower_95,
        "next_pred": round(mu_next, 2),
        "next_se": round(sd_next, 2),
        "breach_prob_pct": breach_prob,
    }


def clean_and_map_tus_csv(raw_bytes: bytes) -> tuple[pd.DataFrame | None, str | None]:
    """Bulletproof CSV auto-mapper & error shield for uploaded TUS logs."""
    try:
        df_in = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return None, f"Could not read CSV ({exc}). Verify it is comma-separated."

    if df_in is None or df_in.empty:
        return None, "Uploaded CSV is empty."

    df = df_in.copy()
    df.columns = [str(c).strip() for c in df.columns]
    time_candidates = ["Time_min", "time_min", "Time", "time", "Minutes", "minutes", "Min", "min", "Time_s", "time_s", "Seconds"]
    t_col = next((c for c in time_candidates if c in df.columns), None)
    if t_col is None:
        t_col = next((c for c in df.columns if "time" in c.lower() or "min" in c.lower()), None)
    if t_col is None:
        return None, "No time column detected. Rename your time column to 'Time_min', 'Time', or 'Minutes'."

    t_series = pd.to_numeric(df[t_col], errors="coerce")
    if t_series.isna().all():
        ts = pd.to_datetime(df[t_col], errors="coerce")
        if ts.notna().sum() >= 2:
            t_series = (ts - ts.dropna().iloc[0]).dt.total_seconds() / 60.0
        else:
            return None, f"Column '{t_col}' could not be parsed as numeric minutes or timestamps."
    elif "sec" in t_col.lower() or t_col.lower().endswith("_s"):
        t_series = t_series / 60.0

    out = pd.DataFrame({"Time_min": np.round(t_series.to_numpy(dtype=float), 2)})
    kept = 0
    for c in df.columns:
        if c == t_col:
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().sum() >= max(2, int(0.5 * len(df))):
            out[c] = num
            kept += 1

    if kept < 1:
        return None, "No numeric thermocouple columns found in CSV."
    return out.dropna(subset=["Time_min"]).reset_index(drop=True), None


def audit_csv_integrity(df: pd.DataFrame) -> dict:
    """Scan TUS log for dropped packets (NaNs), duplicate timestamps, or non-monotonic clock."""
    tc_cols = [c for c in df.columns if c != "Time_min"]
    t = df["Time_min"].to_numpy(dtype=float)
    nan_count = int(df[tc_cols].isna().sum().sum()) if tc_cols else 0
    non_mono = bool(len(t) > 1 and np.any(np.diff(t) <= 0))
    dup_ts = int(df["Time_min"].duplicated().sum())
    return {
        "nan_count": nan_count,
        "non_monotonic_time": non_mono,
        "duplicate_timestamps": dup_ts,
        "integrity_pass": (nan_count == 0) and (not non_mono) and (dup_ts == 0),
    }


def compute_cp_cpk(df: pd.DataFrame, active_cols: list[str], setpoint_c: float, tol_c: float) -> dict:
    """Compute steady-state thermal process capability Cp and Cpk (AS9100D target >= 1.33)."""
    if not active_cols or df.empty:
        return {"cp": 0.0, "cpk": 0.0, "sigma_c": 0.0, "grade": "N/A"}
    steady = df[df["Time_min"] >= df["Time_min"].max() - 30.0]
    vals = steady[active_cols].to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    if len(vals) < 4:
        return {"cp": 0.0, "cpk": 0.0, "sigma_c": 0.0, "grade": "INSUFFICIENT"}
    mu = float(np.mean(vals))
    sigma = float(np.std(vals, ddof=1))
    usl, lsl = setpoint_c + tol_c, setpoint_c - tol_c
    if sigma < 1e-4:
        cp, cpk = 9.99, 9.99
    else:
        cp = (usl - lsl) / (6.0 * sigma)
        cpk = min((usl - mu) / (3.0 * sigma), (mu - lsl) / (3.0 * sigma))
    grade = "CAPABLE (>=1.33)" if cpk >= 1.33 else ("MARGINAL (1.0-1.33)" if cpk >= 1.0 else "LOW (<1.00)")
    return {"cp": round(cp, 2), "cpk": round(cpk, 2), "sigma_c": round(sigma, 2), "grade": grade}


def compute_3d_gradients(tc_means: pd.Series) -> dict:
    """Compute directional chamber gradients (Left->Right X, Front->Rear Y, Bot->Top Z)."""
    front = [v for k, v in tc_means.items() if "Front" in k]
    rear = [v for k, v in tc_means.items() if "Rear" in k]
    top = [v for k, v in tc_means.items() if "Top" in k]
    bot = [v for k, v in tc_means.items() if "Bot" in k]
    left = [v for k, v in tc_means.items() if "Left" in k]
    right = [v for k, v in tc_means.items() if "Right" in k]
    dx = round(float(np.mean(right) - np.mean(left)), 2) if (left and right) else 0.0
    dy = round(float(np.mean(rear) - np.mean(front)), 2) if (front and rear) else 0.0
    dz = round(float(np.mean(top) - np.mean(bot)), 2) if (top and bot) else 0.0
    axes = {"Left->Right (X)": abs(dx), "Front->Rear (Y)": abs(dy), "Bot->Top (Z)": abs(dz)}
    dom = max(axes, key=axes.get)
    return {"dx": dx, "dy": dy, "dz": dz, "dominant_axis": dom, "dominant_mag": round(axes[dom], 2)}


def compute_biot_number(thickness_mm: float, quenchant_type: str, bath_final_c: float, htc_map: dict) -> dict:
    """Biot Number Bi = h*Lc/k physics guard for lumped-capacitance validity (Bi <= 0.1)."""
    lc = max(float(thickness_mm), 0.25) * 1e-3 / 2.0
    h_base = float(htc_map.get(quenchant_type, 5500.0))
    h_eff = h_base * max(0.45, 1.0 - 0.012 * max(0.0, float(bath_final_c) - 25.0))
    bi = (h_eff * lc) / K_AL7075_W_MK
    return {
        "biot": round(bi, 4),
        "lumped_valid": bi <= 0.10,
        "note": (
            f"Bi = {bi:.3f} <= 0.10 (lumped-capacitance uniform-section assumption valid)."
            if bi <= 0.10
            else f"Bi = {bi:.3f} > 0.10: Thick-section core cools slower than surface — actual core Q will exceed lumped estimate."
        ),
    }


def solve_max_safe_quench_delay(qfa_mod, alloy_key: str, thickness_mm: float, quenchant_type: str, bath_init_c: float, bath_final_c: float) -> dict:
    """Back-solve maximum air-transfer delay before breaching MIL-HDBK-5J Fty or IGC Q=12."""
    t_start = qfa_mod.QFA_ALLOYS[alloy_key]["t_start_c"]

    def _eval(d_s: float):
        t_a, T_a, _ = qfa_mod.simulate_lumped_quench(thickness_mm, d_s, quenchant_type, bath_init_c, bath_final_c, t_start_c=t_start)
        return qfa_mod.integrate_quench_factor(t_a, T_a, alloy_key)

    def _bisect(pred_fn):
        if not pred_fn(_eval(0.5)):
            return 0.0
        if pred_fn(_eval(45.0)):
            return 45.0
        lo, hi = 0.5, 45.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if pred_fn(_eval(mid)):
                lo = mid
            else:
                hi = mid
        return round(lo, 1)

    return {
        "mil_max_delay_s": _bisect(lambda r: r["meets_mil_hdbk_5j"]),
        "igc_max_delay_s": _bisect(lambda r: r["Q"] <= 12.0),
    }


def parse_quench_csv(raw_bytes: bytes) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Bulletproof parser for uploaded quench curves (Time_s, Temp_C)."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return None, None, f"Could not parse quench CSV ({exc})."
    if df.empty or len(df.columns) < 2:
        return None, None, "Quench CSV needs at least 2 numeric columns: Time_s and Temp_C."
    df.columns = [str(c).strip() for c in df.columns]
    t_col = next((c for c in df.columns if "time" in c.lower() or "sec" in c.lower()), df.columns[0])
    temp_col = next((c for c in df.columns if c != t_col and ("temp" in c.lower() or "c" in c.lower())), df.columns[1])
    t_arr = pd.to_numeric(df[t_col], errors="coerce")
    T_arr = pd.to_numeric(df[temp_col], errors="coerce")
    valid = t_arr.notna() & T_arr.notna()
    if valid.sum() < 3:
        return None, None, "Need at least 3 valid numeric rows in quench CSV."
    return t_arr[valid].to_numpy(dtype=float), T_arr[valid].to_numpy(dtype=float), None


def build_audit_manifest_json(payload: dict) -> str:
    """Serialize MES/QMS-ready JSON audit manifest."""
    out = {"schema": "PyroGuard2750.MES.AuditManifest.v1", "generated_utc": datetime.now(timezone.utc).isoformat()}
    out.update(payload)
    return json.dumps(out, indent=2)


def build_nadcap_zip_pack(audit_pdf: bytes, ncr_pdf: bytes, corr_tus_csv: str, fleet_csv: str, manifest_json: str) -> bytes:
    """Bundle complete Nadcap Audit Pack into a single downloadable .zip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("01_PyroGuard_AMS2750H_Audit_Certificate.pdf", audit_pdf)
        zf.writestr("02_PyroGuard_8D_NCR_Report.pdf", ncr_pdf)
        zf.writestr("03_Corrected_TUS_DataLog.csv", corr_tus_csv)
        zf.writestr("04_Fleet_Compliance_Schedule.csv", fleet_csv)
        zf.writestr("05_MES_Audit_Manifest.json", manifest_json)
    return buf.getvalue()


def run_vv_checks(nist_mod, eng_mod, qfa_mod) -> tuple[bool, pd.DataFrame]:
    """Automated Aerospace Physics Verification & Validation (V&V) self-check suite."""
    k_key = next(k for k in nist_mod.TC_SPECS if "Type K" in k)
    s_key = next(k for k in nist_mod.TC_SPECS if "Type S" in k)
    q_key = next(k for k in qfa_mod.QFA_ALLOYS if "7075-T6" in k)
    cw_key = next(k for k in qfa_mod.QUENCH_HTC_W_M2K if "Cold Water" in k)

    k_500 = nist_mod.temp_to_emf_mv(500.0, k_key)
    s_1000 = nist_mod.temp_to_emf_mv(1000.0, s_key)
    iso = qfa_mod.compute_iso_strength_curves(q_key)
    _, extrap, _, _ = eng_mod.interpolate_cf(950.0, [(350.0, 0.0), (475.0, 0.0), (600.0, 0.0)])
    bi_test = compute_biot_number(1.6, cw_key, 28.5, qfa_mod.QUENCH_HTC_W_M2K)

    checks = [
        ("NIST Monograph 175 Type K @ 500 °C", "20.644 mV", f"{k_500:.3f} mV", abs(k_500 - 20.644) < 0.005),
        ("NIST Monograph 175 Type S @ 1000 °C", "9.587 mV", f"{s_1000:.3f} mV", abs(s_1000 - 9.587) < 0.005),
        ("Evancho–Staley Al 7075-T6 Nose", "337.8 °C", f"{iso['nose_temp_c']:.1f} °C", abs(iso["nose_temp_c"] - 337.8) <= 1.0),
        ("AMS 2750H Extrapolation Lockout", "Blocked=True", f"Blocked={extrap}", bool(extrap) is True),
        ("Al 7075 (1.6 mm Cold Water) Biot", "Bi <= 0.10", f"Bi = {bi_test['biot']:.4f}", bi_test["lumped_valid"] is True),
    ]
    df = pd.DataFrame([{"Check": c[0], "Reference": c[1], "Measured": c[2], "Status": "PASS" if c[3] else "FAIL"} for c in checks])
    return all(c[3] for c in checks), df


if __name__ == "__main__":
    import ams2750_engine as _eng
    import nist_its90 as _nist
    import metallurgy_qfa as _qfa

    ok, table = run_vv_checks(_nist, _eng, _qfa)
    print(table.to_string(index=False))
    print("\nOVERALL V&V STATUS:", "PASS" if ok else "FAIL")