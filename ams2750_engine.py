from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd
from fpdf import FPDF

# --- SAE AMS 2750H REFERENCE TABLES (METRIC / °C) ---
FURNACE_CLASSES = {
    "Class 1": {
        "tus_tol_c": 3.0, "sat_abs_c": 1.1, "sat_pct": 0.002,
        "typical_use": "Tight-tolerance Al aging / critical alloys",
    },
    "Class 2": {
        "tus_tol_c": 6.0, "sat_abs_c": 1.7, "sat_pct": 0.003,
        "typical_use": "Al 7075/2024 solution treat, Ni superalloy aging",
    },
    "Class 3": {
        "tus_tol_c": 8.0, "sat_abs_c": 2.2, "sat_pct": 0.004,
        "typical_use": "Ti-6Al-4V anneal, Inconel 718 solution treat",
    },
    "Class 4": {
        "tus_tol_c": 10.0, "sat_abs_c": 2.2, "sat_pct": 0.004,
        "typical_use": "Steel tempering / stress relief",
    },
    "Class 5": {
        "tus_tol_c": 14.0, "sat_abs_c": 2.8, "sat_pct": 0.005,
        "typical_use": "Steel austenitizing / annealing",
    },
    "Class 6": {
        "tus_tol_c": 28.0, "sat_abs_c": None, "sat_pct": None,
        "typical_use": "Non-critical preheat / forging (SAT N/A)",
    },
}

INSTRUMENTATION_TYPES = {
    "Type A": "Control TC + Recording + Hot & Cold Recording TCs + Load TC + Over-Temp Protection",
    "Type B": "Control TC + Recording + Load TC + Over-Temp Protection",
    "Type C": "Control TC + Recording + Hot & Cold Recording TCs + Over-Temp Protection",
    "Type D+": "Control TC + Recording + 1 Additional TC (>=76 mm away, different type) + Over-Temp",
    "Type D": "Control TC + Recording + Over-Temp Protection",
    "Type E": "Control TC only (display, no recording required)",
}

# --- AMS 2750H TABLE 15 (TUS) & TABLE 11 (SAT) PARTS HEAT-TREAT INTERVALS (DAYS) ---
TUS_INTERVALS = {
    "Class 1": {
        "Type A": ("Monthly", 30, "Quarterly", 90),
        "Type B": ("Monthly", 30, "Quarterly", 90),
        "Type C": ("Monthly", 30, "Quarterly", 90),
        "Type D+": ("Monthly", 30, "Quarterly", 90),
        "Type D": ("Monthly", 30, "Quarterly", 90),
        "Type E": ("Monthly", 30, "Quarterly", 90),
    },
    "Class 2": {
        "Type A": ("Quarterly", 90, "Semi-Annual", 180),
        "Type B": ("Monthly", 30, "Quarterly", 90),
        "Type C": ("Monthly", 30, "Quarterly", 90),
        "Type D+": ("Monthly", 30, "Quarterly", 90),
        "Type D": ("Monthly", 30, "Quarterly", 90),
        "Type E": ("Monthly", 30, "Quarterly", 90),
    },
    "Class 3": {
        "Type A": ("Quarterly", 90, "Semi-Annual", 180),
        "Type B": ("Quarterly", 90, "Semi-Annual", 180),
        "Type C": ("Quarterly", 90, "Semi-Annual", 180),
        "Type D+": ("Monthly", 30, "Quarterly", 90),
        "Type D": ("Monthly", 30, "Quarterly", 90),
        "Type E": ("Monthly", 30, "Quarterly", 90),
    },
    "Class 4": {
        "Type A": ("Quarterly", 90, "Semi-Annual", 180),
        "Type B": ("Quarterly", 90, "Semi-Annual", 180),
        "Type C": ("Quarterly", 90, "Semi-Annual", 180),
        "Type D+": ("Quarterly", 90, "Semi-Annual", 180),
        "Type D": ("Quarterly", 90, "Semi-Annual", 180),
        "Type E": ("Quarterly", 90, "Semi-Annual", 180),
    },
    "Class 5": {
        "Type A": ("Semi-Annual", 180, "Annual", 365),
        "Type B": ("Semi-Annual", 180, "Annual", 365),
        "Type C": ("Semi-Annual", 180, "Annual", 365),
        "Type D+": ("Semi-Annual", 180, "Annual", 365),
        "Type D": ("Semi-Annual", 180, "Annual", 365),
        "Type E": ("Semi-Annual", 180, "Annual", 365),
    },
    "Class 6": {
        "Type A": ("Semi-Annual", 180, "Annual", 365),
        "Type B": ("Semi-Annual", 180, "Annual", 365),
        "Type C": ("Semi-Annual", 180, "Annual", 365),
        "Type D+": ("Semi-Annual", 180, "Annual", 365),
        "Type D": ("Semi-Annual", 180, "Annual", 365),
        "Type E": ("Semi-Annual", 180, "Annual", 365),
    },
}

SAT_INTERVALS = {
    "Class 1": {
        "Type A": ("Bi-Weekly", 14, "Monthly", 30),
        "Type B": ("Weekly", 7, "Bi-Weekly", 14),
        "Type C": ("Weekly", 7, "Bi-Weekly", 14),
        "Type D+": ("Weekly", 7, "Bi-Weekly", 14),
        "Type D": ("Weekly", 7, "Bi-Weekly", 14),
        "Type E": ("Weekly", 7, "Bi-Weekly", 14),
    },
    "Class 2": {
        "Type A": ("Monthly", 30, "Quarterly", 90),
        "Type B": ("Bi-Weekly", 14, "Monthly", 30),
        "Type C": ("Bi-Weekly", 14, "Monthly", 30),
        "Type D+": ("Weekly", 7, "Bi-Weekly", 14),
        "Type D": ("Weekly", 7, "Bi-Weekly", 14),
        "Type E": ("Weekly", 7, "Bi-Weekly", 14),
    },
    "Class 3": {
        "Type A": ("Monthly", 30, "Quarterly", 90),
        "Type B": ("Monthly", 30, "Quarterly", 90),
        "Type C": ("Monthly", 30, "Quarterly", 90),
        "Type D+": ("Bi-Weekly", 14, "Monthly", 30),
        "Type D": ("Bi-Weekly", 14, "Monthly", 30),
        "Type E": ("Bi-Weekly", 14, "Monthly", 30),
    },
    "Class 4": {
        "Type A": ("Monthly", 30, "Quarterly", 90),
        "Type B": ("Monthly", 30, "Quarterly", 90),
        "Type C": ("Monthly", 30, "Quarterly", 90),
        "Type D+": ("Bi-Weekly", 14, "Monthly", 30),
        "Type D": ("Bi-Weekly", 14, "Monthly", 30),
        "Type E": ("Bi-Weekly", 14, "Monthly", 30),
    },
    "Class 5": {
        "Type A": ("Quarterly", 90, "Semi-Annual", 180),
        "Type B": ("Quarterly", 90, "Semi-Annual", 180),
        "Type C": ("Quarterly", 90, "Semi-Annual", 180),
        "Type D+": ("Quarterly", 90, "Semi-Annual", 180),
        "Type D": ("Quarterly", 90, "Semi-Annual", 180),
        "Type E": ("Quarterly", 90, "Semi-Annual", 180),
    },
    "Class 6": {
        "Type A": ("N/A", None, "N/A", None),
        "Type B": ("N/A", None, "N/A", None),
        "Type C": ("N/A", None, "N/A", None),
        "Type D+": ("N/A", None, "N/A", None),
        "Type D": ("N/A", None, "N/A", None),
        "Type E": ("N/A", None, "N/A", None),
    },
}

# --- AEROSPACE ALLOY HEAT-TREAT PRESETS (3-Point Cal Certs spaced <=140 °C) ---
ALLOY_PRESETS = {
    "Al 7075-T6 — Solution Heat Treat (AMS 2770)": {
        "spec": "SAE AMS 2770",
        "f_class": "Class 2",
        "inst_type": "Type A",
        "setpoint_c": 475.0,
        "cal_pts": (350.0, 475.0, 600.0),
        "co2_per_kg": 12.0,
        "target_microstructure": "Supersaturated solid solution (α-Al) ready for rapid quench prior to T6 aging.",
        "over_temp_risk": "Eutectic incipient melting of MgZn2/S-phase at grain boundaries (>482 °C) — irreversible ductility & fatigue loss (mandatory scrap).",
        "under_temp_risk": "Incomplete dissolution of η (MgZn2) precipitates — leaves alloy soft with low yield strength after aging.",
    },
    "Al 7075-T6 — Precipitation Aging (AMS 2770)": {
        "spec": "SAE AMS 2770",
        "f_class": "Class 2",
        "inst_type": "Type A",
        "setpoint_c": 121.0,
        "cal_pts": (50.0, 125.0, 200.0),
        "co2_per_kg": 12.0,
        "target_microstructure": "Fine, coherent GP zones & metastable η' precipitates for peak T6 strength.",
        "over_temp_risk": "Over-aging (η' coarsening into incoherent equilibrium η) — drops tensile and yield strength below T6 minimums.",
        "under_temp_risk": "Under-aging — fails minimum hardness/strength specs and raises stress-corrosion cracking (SCC) susceptibility.",
    },
    "Inconel 718 — Double Aging Stage 1 (AMS 2774)": {
        "spec": "SAE AMS 2774",
        "f_class": "Class 2",
        "inst_type": "Type A",
        "setpoint_c": 718.0,
        "cal_pts": (600.0, 725.0, 850.0),
        "co2_per_kg": 18.0,
        "target_microstructure": "Uniform precipitation of strengthening γ'' (Ni3Nb) and γ' phases in austenitic Ni-Cr matrix.",
        "over_temp_risk": "Coarsening of γ'' and unwanted needle-like δ-phase precipitation — depletes Nb and degrades yield strength & fatigue life.",
        "under_temp_risk": "Sluggish γ'' precipitation kinetics — causes failure in room-temp tensile and 650 °C stress-rupture qualification.",
    },
    "Ni-Superalloy — High-Temp Solution Treat (AMS 2774, >1093 °C)": {
        "spec": "SAE AMS 2774",
        "f_class": "Class 4",
        "inst_type": "Type B",
        "setpoint_c": 1120.0,
        "cal_pts": (1000.0, 1120.0, 1240.0),
        "co2_per_kg": 24.0,
        "target_microstructure": "Homogenized γ-matrix with dissolved Laves/δ phases ready for controlled cooling and precipitation hardening.",
        "over_temp_risk": "Abnormal grain growth and localized incipient melting of interdendritic carbides — severely degrades LCF life.",
        "under_temp_risk": "Incomplete dissolution of brittle Laves and δ phases — compromises creep-rupture ductility.",
    },
    "Ti-6Al-4V — Mill Anneal (AMS 2801)": {
        "spec": "SAE AMS 2801",
        "f_class": "Class 3",
        "inst_type": "Type B",
        "setpoint_c": 730.0,
        "cal_pts": (600.0, 725.0, 850.0),
        "co2_per_kg": 35.0,
        "target_microstructure": "Equiaxed primary α + transformed β with relieved forming/machining stresses.",
        "over_temp_risk": "Excessive α-grain coarsening and accelerated surface oxygen pickup (brittle alpha-case layer if vacuum degrades).",
        "under_temp_risk": "Incomplete residual stress relief — leads to warping and dimensional distortion during precision CNC machining.",
    },
    "AISI 4340 Steel — High-Strength Temper (AMS 2759)": {
        "spec": "SAE AMS 2759",
        "f_class": "Class 3",
        "inst_type": "Type C",
        "setpoint_c": 230.0,
        "cal_pts": (100.0, 225.0, 350.0),
        "co2_per_kg": 3.0,
        "target_microstructure": "Tough tempered martensite balancing ultra-high tensile strength (260–280 ksi) with fracture toughness.",
        "over_temp_risk": "Excessive softening and encroachment into the Tempered Martensite Embrittlement (TME) zone (260–370 °C).",
        "under_temp_risk": "Untempered brittle martensite remaining — severe risk of delayed fracture and hydrogen embrittlement cracking.",
    },
    "Custom / Manual Setup": {
        "spec": "SAE AMS 2750H (General)",
        "f_class": "Class 2",
        "inst_type": "Type A",
        "setpoint_c": 500.0,
        "cal_pts": (375.0, 500.0, 625.0),
        "co2_per_kg": 15.0,
        "target_microstructure": "User-defined thermal cycle per customer process specification.",
        "over_temp_risk": "Exceeding upper tolerance risks grain coarsening, phase instability, or incipient melting depending on alloy.",
        "under_temp_risk": "Falling below lower tolerance risks incomplete phase transformation or insufficient stress relief.",
    },
}

# 9-Sensor Standard Batch Furnace Coordinates (Normalized 0 to 1 box)
TC_LOCATIONS = {
    "TC1 (Front-Bot-Left)": (0.1, 0.1, 0.1),
    "TC2 (Front-Bot-Right)": (0.9, 0.1, 0.1),
    "TC3 (Front-Top-Left)": (0.1, 0.1, 0.9),
    "TC4 (Front-Top-Right)": (0.9, 0.1, 0.9),
    "TC5 (Center)": (0.5, 0.5, 0.5),
    "TC6 (Rear-Bot-Left)": (0.1, 0.9, 0.1),
    "TC7 (Rear-Bot-Right)": (0.9, 0.9, 0.1),
    "TC8 (Rear-Top-Left)": (0.1, 0.9, 0.9),
    "TC9 (Rear-Top-Right)": (0.9, 0.9, 0.9),
}

CORNER_TCS = {
    "TC1 (Front-Bot-Left)",
    "TC2 (Front-Bot-Right)",
    "TC3 (Front-Top-Left)",
    "TC4 (Front-Top-Right)",
    "TC6 (Rear-Bot-Left)",
    "TC7 (Rear-Bot-Right)",
    "TC8 (Rear-Top-Left)",
    "TC9 (Rear-Top-Right)",
}

TC_ADJACENCY = {
    "TC1 (Front-Bot-Left)": {"TC2 (Front-Bot-Right)", "TC3 (Front-Top-Left)", "TC6 (Rear-Bot-Left)", "TC5 (Center)"},
    "TC2 (Front-Bot-Right)": {"TC1 (Front-Bot-Left)", "TC4 (Front-Top-Right)", "TC7 (Rear-Bot-Right)", "TC5 (Center)"},
    "TC3 (Front-Top-Left)": {"TC1 (Front-Bot-Left)", "TC4 (Front-Top-Right)", "TC8 (Rear-Top-Left)", "TC5 (Center)"},
    "TC4 (Front-Top-Right)": {"TC2 (Front-Bot-Right)", "TC3 (Front-Top-Left)", "TC9 (Rear-Top-Right)", "TC5 (Center)"},
    "TC5 (Center)": set(CORNER_TCS),
    "TC6 (Rear-Bot-Left)": {"TC1 (Front-Bot-Left)", "TC7 (Rear-Bot-Right)", "TC8 (Rear-Top-Left)", "TC5 (Center)"},
    "TC7 (Rear-Bot-Right)": {"TC2 (Front-Bot-Right)", "TC6 (Rear-Bot-Left)", "TC9 (Rear-Top-Right)", "TC5 (Center)"},
    "TC8 (Rear-Top-Left)": {"TC3 (Front-Top-Left)", "TC6 (Rear-Bot-Left)", "TC9 (Rear-Top-Right)", "TC5 (Center)"},
    "TC9 (Rear-Top-Right)": {"TC4 (Front-Top-Right)", "TC7 (Rear-Bot-Right)", "TC8 (Rear-Top-Left)", "TC5 (Center)"},
}

# --- UPGRADE 9: AMS 2769 VACUUM FURNACE SPECIFICATION PROFILES ---
AMS2769_VACUUM_SPECS = {
    "Titanium Alloys (Ti-6Al-4V — AMS 2801 / AMS 2769)": {
        "max_lur_um_hr": 5.0,
        "max_op_vac_torr": 5e-4,
        "min_hold_min": 30,
        "max_dew_point_c": -51.0,
        "risk_note": "Oxygen/Nitrogen pickup at >550 °C forms a brittle, oxygen-enriched surface alpha-case that triggers premature fatigue cracking (requires chemical milling or scrap).",
    },
    "Ni / Co Superalloys (Inconel 718, CM247LC — AMS 2774 / AMS 2769)": {
        "max_lur_um_hr": 10.0,
        "max_op_vac_torr": 1e-3,
        "min_hold_min": 30,
        "max_dew_point_c": -51.0,
        "risk_note": "Residual O2 causes Intergranular Oxidation (IGO) and depletes near-surface Al/Ti/Nb, eliminating gamma'/gamma'' strengthening at the blade/disk surface.",
    },
    "Aerospace High-Strength Steels (4340, 17-4PH — AMS 2759 / AMS 2769)": {
        "max_lur_um_hr": 15.0,
        "max_op_vac_torr": 5e-2,
        "min_hold_min": 15,
        "max_dew_point_c": -45.0,
        "risk_note": "Air ingress causes surface decarburization (soft skin, reduced fatigue strength) and oxide scale formation requiring post-HT rework.",
    },
}


def pdf_safe(text: object) -> str:
    """Convert Unicode metallurgy symbols into clean Latin-1 text for FPDF core fonts."""
    s = str(text)
    replacements = {
        "—": "-",
        "–": "-",
        "±": "+/-",
        "°": " deg ",
        "α": "alpha",
        "β": "beta",
        "γ''": "gamma''",
        "γ'": "gamma'",
        "γ": "gamma",
        "η'": "eta'",
        "η": "eta",
        "δ": "delta",
        "Δ": "Delta ",
        "μ": "u",
        "₂": "2",
        "³": "3",
        "≤": "<=",
        "≥": ">=",
        "₹": "INR ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def cert_value_to_cf(value: float, cert_mode: str) -> float:
    """Convert certificate reading to additive Correction Factor (CF = -Deviation)."""
    return -float(value) if "Deviation" in cert_mode else float(value)


def compute_roll_avg_cf(end_a_val: float, end_b_val: float, cert_mode: str) -> float:
    """AMS 2750 dual-end wire roll calibration: average CF across Lead & Trail ends."""
    cf_a = cert_value_to_cf(end_a_val, cert_mode)
    cf_b = cert_value_to_cf(end_b_val, cert_mode)
    return round((cf_a + cf_b) / 2.0, 3)


def interpolate_cf(
    temp_c: float,
    cal_points: list[tuple[float, float]],
    cert_mode: str = "Correction Factor (Add)",
    max_spacing_c: float = 140.0,
):
    """Linearly interpolate TC correction factor; check extrapolation and <=140 °C spacing."""
    cal_points = sorted(cal_points, key=lambda x: x[0])
    temps = [p[0] for p in cal_points]
    cfs = [cert_value_to_cf(p[1], cert_mode) for p in cal_points]

    max_gap = max(np.diff(temps)) if len(temps) > 1 else 0.0
    spacing_err = max_gap > max_spacing_c

    if temp_c < temps[0] or temp_c > temps[-1]:
        return None, True, spacing_err, float(max_gap)
    return float(np.interp(temp_c, temps, cfs)), False, spacing_err, float(max_gap)


def evaluate_tc_reuse(tc_family: str, peak_temp_c: float, uses_logged: int, days_since_first: int):
    """Evaluate expendable SAT/TUS thermocouple reuse limits per AMS 2750 rules."""
    if "Noble Metal" in tc_family:
        max_uses = None
        max_days = 180
        recal_note = "Noble metal (Type R/S/B) sensors may be recalibrated per AMS 2750 Table 5."
    else:
        recal_note = "PROHIBITED: Expendable base-metal SAT/TUS thermocouples must NEVER be recalibrated."
        if peak_temp_c < 260.0:
            max_uses = None
            max_days = 90
        elif peak_temp_c <= 649.0:
            max_uses = 5 if "K / E" in tc_family else 10
            max_days = 90
        else:
            max_uses = 1
            max_days = 90

    uses_exceeded = (max_uses is not None) and (uses_logged >= max_uses)
    days_exceeded = days_since_first >= max_days

    if uses_exceeded or days_exceeded:
        status = "RETIRE / LOCKOUT"
    elif (max_uses is not None and uses_logged == max_uses - 1) or (days_since_first >= max_days - 14):
        status = "REPLACE SOON"
    else:
        status = "COMPLIANT"

    return {
        "status": status,
        "max_uses": max_uses,
        "max_days": max_days,
        "uses_left": None if max_uses is None else max(0, max_uses - uses_logged),
        "days_left": max(0, max_days - days_since_first),
        "recal_note": recal_note,
    }


def max_allowed_failed_tcs(total_sensors: int, setpoint_c: float) -> int:
    """AMS 2750H maximum permitted failed TUS sensors by survey count and temperature."""
    if setpoint_c >= 1093.0:
        if total_sensors <= 5:
            return 0
        if total_sensors <= 9:
            return 1
        if total_sensors <= 16:
            return 2
        if total_sensors <= 23:
            return 3
        if total_sensors <= 39:
            return 4
        return int(0.10 * total_sensors)
    else:
        if total_sensors <= 9:
            return 0
        if total_sensors <= 16:
            return 1
        if total_sensors <= 23:
            return 2
        if total_sensors <= 39:
            return 3
        return int(0.05 * total_sensors)


def detect_failed_sensors(df: pd.DataFrame, setpoint_c: float) -> list[str]:
    """Auto-detect catastrophic/erratic TC failures (open-circuit spikes or sudden dropouts)."""
    tc_cols = [c for c in df.columns if c != "Time_min"]
    late_df = df[df["Time_min"] >= df["Time_min"].max() * 0.5]
    detected = []

    for col in tc_cols:
        series = df[col].to_numpy(dtype=float)
        late_vals = late_df[col].to_numpy(dtype=float)
        has_nan = np.isnan(series).any()
        extreme_spike = np.nanmax(series) > (setpoint_c + 120.0)
        mid_dropout = len(late_vals) > 0 and (np.nanmin(late_vals) < max(60.0, setpoint_c - 150.0))
        erratic_jump = len(late_vals) > 1 and (np.nanmax(np.abs(np.diff(late_vals))) > 50.0)

        if has_nan or extreme_spike or mid_dropout or erratic_jump:
            detected.append(col)

    return detected


def audit_failed_sensors(
    failed_tcs: list[str],
    total_sensors: int,
    setpoint_c: float,
    assignable_cause: str = "",
):
    """Validate failed TUS sensors against AMS 2750H count, corner, adjacency & cause rules."""
    max_allowed = max_allowed_failed_tcs(total_sensors, setpoint_c)
    failed_set = set(failed_tcs)
    n_failed = len(failed_set)

    count_pass = n_failed <= max_allowed
    corner_failures = sorted([tc for tc in failed_set if tc in CORNER_TCS])
    corner_pass = len(corner_failures) == 0

    adjacent_pairs = []
    failed_list = sorted(list(failed_set))
    for i in range(len(failed_list)):
        for j in range(i + 1, len(failed_list)):
            a, b = failed_list[i], failed_list[j]
            if b in TC_ADJACENCY.get(a, set()):
                adjacent_pairs.append((a.split(" ")[0], b.split(" ")[0]))
    adjacency_pass = len(adjacent_pairs) == 0

    cause_required = n_failed > 0
    cause_pass = (not cause_required) or (len(assignable_cause.strip()) >= 5)

    overall_sensor_pass = count_pass and corner_pass and adjacency_pass and cause_pass

    reasons = []
    if not count_pass:
        regime = ">= 1093 °C" if setpoint_c >= 1093.0 else "< 1093 °C"
        reasons.append(f"{n_failed} failed TC(s) exceeds max {max_allowed} allowed for {total_sensors} sensors ({regime}).")
    if not corner_pass:
        short_c = ", ".join(c.split(" ")[0] for c in corner_failures)
        reasons.append(f"Corner TC failure prohibited by AMS 2750H ({short_c}).")
    if not adjacency_pass:
        pair_txt = ", ".join(f"{a}-{b}" for a, b in adjacent_pairs)
        reasons.append(f"Two adjacent TUS sensors failed ({pair_txt}) — automatic survey failure.")
    if not cause_pass:
        reasons.append("Assignable cause must be documented for every failed TUS sensor.")

    return {
        "n_failed": n_failed,
        "max_allowed": max_allowed,
        "count_pass": count_pass,
        "corner_failures": corner_failures,
        "corner_pass": corner_pass,
        "adjacent_pairs": adjacent_pairs,
        "adjacency_pass": adjacency_pass,
        "cause_pass": cause_pass,
        "sensor_audit_pass": overall_sensor_pass,
        "reasons": reasons,
    }


def optimize_tus_offset(
    df_corr: pd.DataFrame,
    setpoint_c: float,
    tol_c: float,
    existing_offset_c: float,
    inst_type: str,
    failed_tcs: list[str] | None = None,
):
    """Calculate optimal TUS modification offset under AMS 2750H §3.2.6.1.2 & §3.5.15.2.1."""
    failed_set = set(failed_tcs or [])
    tc_cols = [c for c in df_corr.columns if c != "Time_min" and c not in failed_set]
    if not tc_cols:
        return {"valid": False, "status": "NO ACTIVE SENSORS"}

    steady_df = df_corr[df_corr["Time_min"] >= df_corr["Time_min"].max() - 30.0]
    steady_max = float(steady_df[tc_cols].max().max())
    steady_min = float(steady_df[tc_cols].min().min())
    spread = round(steady_max - steady_min, 2)
    midpoint = (steady_max + steady_min) / 2.0

    ideal_offset = round(setpoint_c - midpoint, 2)
    ideal_cum_offset = round(existing_offset_c + ideal_offset, 2)

    min_legal_delta = round(-tol_c - existing_offset_c, 2)
    max_legal_delta = round(tol_c - existing_offset_c, 2)
    legal_clamped_offset = round(float(np.clip(ideal_offset, min_legal_delta, max_legal_delta)), 2)
    legal_cum_offset = round(existing_offset_c + legal_clamped_offset, 2)

    proj_max = round(steady_max + legal_clamped_offset, 2)
    proj_min = round(steady_min + legal_clamped_offset, 2)
    proj_max_dev = round(max(abs(proj_max - setpoint_c), abs(proj_min - setpoint_c)), 2)

    spread_ok = spread <= (2.0 * tol_c)
    ideal_within_cap = abs(ideal_cum_offset) <= tol_c
    legal_fixes_tus = spread_ok and (proj_max <= setpoint_c + tol_c) and (proj_min >= setpoint_c - tol_c)

    half_tol = tol_c / 2.0
    relocation_exempt = (inst_type in ("Type A", "Type C")) and (proj_max_dev <= half_tol)

    if not spread_ok:
        verdict = "HARDWARE REPAIR REQUIRED (SPREAD TOO WIDE)"
    elif not legal_fixes_tus:
        verdict = "OFFSET CAP EXCEEDED (§3.2.6.1.2) — REPAIR REQUIRED"
    elif abs(ideal_offset) < 0.3:
        verdict = "ALREADY CENTERED (NO OFFSET NEEDED)"
    elif ideal_within_cap:
        verdict = "CENTERABLE VIA LEGAL TUS OFFSET"
    else:
        verdict = "PASSABLE WITH CLAMPED LEGAL OFFSET"

    return {
        "valid": True,
        "verdict": verdict,
        "steady_max": steady_max,
        "steady_min": steady_min,
        "spread": spread,
        "max_band": round(2.0 * tol_c, 2),
        "ideal_offset": ideal_offset,
        "ideal_cum_offset": ideal_cum_offset,
        "recommended_offset": legal_clamped_offset,
        "recommended_cum_offset": legal_cum_offset,
        "proj_max": proj_max,
        "proj_min": proj_min,
        "proj_max_dev": proj_max_dev,
        "spread_ok": spread_ok,
        "ideal_within_cap": ideal_within_cap,
        "legal_fixes_tus": legal_fixes_tus,
        "half_tol": half_tol,
        "relocation_exempt": relocation_exempt,
    }


def simulate_tus_run(setpoint_c: float, tol_c: float, fault_mode: str, seed: int = 42) -> pd.DataFrame:
    """Generate realistic 9-TC raw TUS time-temperature curves (2-min intervals, 100 min)."""
    rng = np.random.default_rng(seed)
    step = 4 if fault_mode == "Sampling Interval Violation (4-min Log)" else 2
    time_min = np.arange(0, 102, step)
    data = {"Time_min": time_min}

    for idx, name in enumerate(TC_LOCATIONS.keys()):
        tau = 11.0 + rng.uniform(-1.0, 1.2)
        if fault_mode == "Borderline Cal-Flip (Raw PASS -> Corrected FAIL)":
            steady_bias = 0.87 * tol_c + rng.uniform(-0.04 * tol_c, 0.04 * tol_c)
            noise = rng.normal(0, 0.06, size=len(time_min))
        elif fault_mode == "Asymmetric Warm Furnace (Fixable via TUS Offset)":
            steady_bias = 0.72 * tol_c + rng.uniform(-0.35 * tol_c, 0.35 * tol_c)
            noise = rng.normal(0, 0.15, size=len(time_min))
        else:
            steady_bias = rng.uniform(-0.32 * tol_c, 0.32 * tol_c)
            noise = rng.normal(0, 0.22, size=len(time_min))

        curve = 25.0 + (setpoint_c - 25.0 + steady_bias) * (1 - np.exp(-time_min / tau)) + noise

        if fault_mode == "Door-Seal Cold Leak (Front Zone)" and "Front" in name:
            curve -= tol_c * 1.15 * (1 - np.exp(-time_min / 15.0))
        elif fault_mode == "Ramp Overshoot Violation" and idx in [2, 3, 4]:
            overshoot = (tol_c * 1.55) * np.exp(-((time_min - 34.0) ** 2) / (2 * 5.0 ** 2))
            curve += overshoot
        elif fault_mode == "Thermocouple #4 Drift" and name.startswith("TC4"):
            drift = np.where(time_min > 36, (time_min - 36) * (tol_c * 0.045), 0.0)
            curve -= drift
        elif fault_mode == "Broken Center TC5 (Open-Circuit Failure)" and name.startswith("TC5"):
            curve = np.where(time_min >= 56, setpoint_c + 240.0 + rng.normal(0, 25, len(time_min)), curve)
        elif fault_mode == "Two Adjacent Failed Sensors (TC1 & TC2)" and (name.startswith("TC1") or name.startswith("TC2")):
            curve = np.where(time_min >= 52, 28.0 + rng.normal(0, 3, len(time_min)), curve)

        data[name] = np.round(curve, 1)

    df = pd.DataFrame(data)
    if fault_mode == "Late Start Log Violation (<55°C Below SP)":
        tc_cols = [c for c in df.columns if c != "Time_min"]
        late_mask = df[tc_cols].min(axis=1) >= (setpoint_c - 22.0)
        if late_mask.any():
            df = df[late_mask].reset_index(drop=True)
    return df


def apply_tus_corrections(df_raw: pd.DataFrame, tc_cf_map: dict[str, float], logger_cf: float) -> pd.DataFrame:
    """Apply individual TC calibration CFs plus TUS field instrument (data logger) CF."""
    df_corr = df_raw.copy()
    for col in df_corr.columns:
        if col != "Time_min":
            cf = tc_cf_map.get(col, 0.0)
            df_corr[col] = np.round(df_corr[col] + cf + logger_cf, 2)
    return df_corr


def apply_preview_offset(df_corr: pd.DataFrame, offset_c: float, failed_tcs: list[str] | None = None) -> pd.DataFrame:
    """Shift active TCs by a simulated TUS modification offset for tuning preview."""
    failed_set = set(failed_tcs or [])
    df_shifted = df_corr.copy()
    for col in df_shifted.columns:
        if col != "Time_min" and col not in failed_set:
            df_shifted[col] = np.round(df_shifted[col] + offset_c, 2)
    return df_shifted


def audit_tus_datalog(df: pd.DataFrame, setpoint_c: float, min_tcs: int = 9):
    """Audit AMS 2750H data-collection procedure: start <= SP-55°C, interval <=2 min, min sensors."""
    tc_cols = [c for c in df.columns if c != "Time_min"]
    start_max_temp = float(df[tc_cols].iloc[0].max())
    start_limit_c = setpoint_c - 55.0
    start_temp_pass = start_max_temp <= start_limit_c

    if len(df) > 1:
        diffs = np.diff(df["Time_min"].to_numpy(dtype=float))
        max_dt = float(np.max(diffs))
    else:
        max_dt = 999.0
    interval_pass = max_dt <= 2.0

    sensor_count = len(tc_cols)
    sensor_count_pass = sensor_count >= min_tcs

    return {
        "start_max_temp": start_max_temp,
        "start_limit_c": start_limit_c,
        "start_temp_pass": start_temp_pass,
        "max_dt": max_dt,
        "interval_pass": interval_pass,
        "sensor_count": sensor_count,
        "min_tcs": min_tcs,
        "sensor_count_pass": sensor_count_pass,
        "datalog_pass": start_temp_pass and interval_pass and sensor_count_pass,
    }


def analyze_tus(
    df: pd.DataFrame,
    setpoint_c: float,
    tol_c: float,
    min_tcs: int = 9,
    failed_tcs: list[str] | None = None,
    sensor_audit: dict | None = None,
):
    """Evaluate thermal soak, overshoot, hot/cold spots, data-log, and failed-sensor compliance."""
    failed_set = set(failed_tcs or [])
    all_tc_cols = [c for c in df.columns if c != "Time_min"]
    active_cols = [c for c in all_tc_cols if c not in failed_set]
    if not active_cols:
        active_cols = all_tc_cols

    upper = setpoint_c + tol_c
    lower = setpoint_c - tol_c

    datalog = audit_tus_datalog(df, setpoint_c, min_tcs=min_tcs)

    max_temp_overall = float(df[active_cols].max().max())
    overshoot_viol = max_temp_overall > upper

    in_band = (df[active_cols] >= lower).all(axis=1) & (df[active_cols] <= upper).all(axis=1)
    max_streak, curr_streak = 0, 0
    soak_indices, best_soak_indices = [], []

    for i, ok in enumerate(in_band):
        if ok:
            curr_streak += 1
            soak_indices.append(i)
            if curr_streak > max_streak:
                max_streak = curr_streak
                best_soak_indices = soak_indices.copy()
        else:
            curr_streak = 0
            soak_indices = []

    if len(best_soak_indices) >= 2:
        soak_duration_min = float(
            df["Time_min"].iloc[best_soak_indices[-1]] - df["Time_min"].iloc[best_soak_indices[0]]
        )
    else:
        soak_duration_min = 0.0
    soak_pass = soak_duration_min >= 30.0

    if best_soak_indices:
        eval_df = df.iloc[best_soak_indices]
    else:
        eval_df = df[df["Time_min"] >= df["Time_min"].max() - 30]

    tc_means = eval_df[active_cols].mean()
    hot_tc = tc_means.idxmax()
    cold_tc = tc_means.idxmin()
    min_temp_eval = float(eval_df[active_cols].min().min())
    undertemp_viol = min_temp_eval < lower
    max_dev = float((eval_df[active_cols] - setpoint_c).abs().max().max())

    sensor_ok = True if sensor_audit is None else bool(sensor_audit["sensor_audit_pass"])
    thermal_pass = (not overshoot_viol) and soak_pass
    overall_pass = thermal_pass and datalog["datalog_pass"] and sensor_ok

    return {
        "overall_pass": overall_pass,
        "thermal_pass": thermal_pass,
        "sensor_ok": sensor_ok,
        "overshoot_viol": overshoot_viol,
        "undertemp_viol": undertemp_viol,
        "max_temp": max_temp_overall,
        "min_temp_eval": min_temp_eval,
        "soak_duration_min": soak_duration_min,
        "soak_pass": soak_pass,
        "hot_tc": hot_tc,
        "hot_val": float(tc_means[hot_tc]),
        "cold_tc": cold_tc,
        "cold_val": float(tc_means[cold_tc]),
        "max_dev": max_dev,
        "tc_means": tc_means,
        "failed_tcs": sorted(list(failed_set)),
        "datalog": datalog,
    }


# ==============================================================================
# UPGRADE 8: 3D FURNACE WIREFRAME, LOAD RACK & IDW THERMAL SLICE GEOMETRY
# ==============================================================================
def box_wireframe_coords(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Return x, y, z coordinate lists (with None breaks) for a 3D rectangular prism wireframe."""
    edges = [
        # Bottom face
        ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x0, y1, z0)), ((x0, y1, z0), (x0, y0, z0)),
        # Top face
        ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)),
        # Vertical pillars
        ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)),
        ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1)),
    ]
    xs, ys, zs = [], [], []
    for p1, p2 in edges:
        xs.extend([p1[0], p2[0], None])
        ys.extend([p1[1], p2[1], None])
        zs.extend([p1[2], p2[2], None])
    return xs, ys, zs


def compute_idw_thermal_slice(
    tc_means: pd.Series,
    setpoint_c: float,
    L: float,
    W: float,
    H: float,
    axis: str,
    frac: float,
    grid_n: int = 20,
    power: float = 2.0,
):
    """Interpolate 3D thermal deviation field onto a cross-sectional slice plane via pure-NumPy IDW."""
    pts = []
    vals = []
    for name, (nx, ny, nz) in TC_LOCATIONS.items():
        if name in tc_means:
            pts.append([nx * L, ny * W, nz * H])
            vals.append(float(tc_means[name]) - setpoint_c)

    if not pts:
        return None, None, None, None

    pts_arr = np.asarray(pts, dtype=float)
    vals_arr = np.asarray(vals, dtype=float)

    u = np.linspace(0.0, 1.0, grid_n)
    v = np.linspace(0.0, 1.0, grid_n)
    UU, VV = np.meshgrid(u, v)

    if axis == "Horizontal (Z-Height)":
        X = UU * L
        Y = VV * W
        Z = np.full_like(X, frac * H)
    elif axis == "Front-to-Rear (Y-Depth)":
        X = UU * L
        Y = np.full_like(X, frac * W)
        Z = VV * H
    else:  # Left-to-Right (X-Width)
        X = np.full_like(UU, frac * L)
        Y = UU * W
        Z = VV * H

    # Vectorized IDW over all grid_n x grid_n query points
    q = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)  # (M, 3)
    diff = q[:, None, :] - pts_arr[None, :, :]  # (M, N, 3)
    dist2 = np.sum(diff ** 2, axis=2) + 1e-6
    weights = 1.0 / (dist2 ** (power / 2.0))
    interp_flat = (weights @ vals_arr) / np.sum(weights, axis=1)
    T_dev = interp_flat.reshape(X.shape)

    return X, Y, Z, np.round(T_dev, 2)


# ==============================================================================
# UPGRADE 6: MULTI-FURNACE FLEET SCHEDULER (AMS 2750H TABLE 11 & TABLE 15)
# ==============================================================================
def default_fleet_df(ref_date: date | None = None) -> pd.DataFrame:
    """Create a realistic 5-furnace aerospace heat-treat shop floor for scheduling."""
    today = ref_date or date.today()
    return pd.DataFrame([
        {
            "Furnace_ID": "HTF-01 (Al 7075 Drop-Bottom)",
            "Class": "Class 2",
            "Inst_Type": "Type A",
            "Last_TUS_Date": today - timedelta(days=52),
            "Consec_TUS_Passes": 4,
            "Last_TUS_Result": "PASS",
            "Last_SAT_Date": today - timedelta(days=20),
            "Consec_SAT_Passes": 6,
            "Last_SAT_Result": "PASS",
            "Major_Repair": False,
        },
        {
            "Furnace_ID": "HTF-02 (Al Aging Air Oven)",
            "Class": "Class 1",
            "Inst_Type": "Type A",
            "Last_TUS_Date": today - timedelta(days=84),
            "Consec_TUS_Passes": 3,
            "Last_TUS_Result": "PASS",
            "Last_SAT_Date": today - timedelta(days=26),
            "Consec_SAT_Passes": 5,
            "Last_SAT_Result": "PASS",
            "Major_Repair": False,
        },
        {
            "Furnace_ID": "HTF-03 (Ti-6Al-4V Vacuum)",
            "Class": "Class 3",
            "Inst_Type": "Type B",
            "Last_TUS_Date": today - timedelta(days=40),
            "Consec_TUS_Passes": 1,
            "Last_TUS_Result": "PASS",
            "Last_SAT_Date": today - timedelta(days=34),
            "Consec_SAT_Passes": 1,
            "Last_SAT_Result": "PASS",
            "Major_Repair": False,
        },
        {
            "Furnace_ID": "HTF-04 (Inconel 718 Vacuum)",
            "Class": "Class 2",
            "Inst_Type": "Type B",
            "Last_TUS_Date": today - timedelta(days=12),
            "Consec_TUS_Passes": 0,
            "Last_TUS_Result": "FAIL",
            "Last_SAT_Date": today - timedelta(days=8),
            "Consec_SAT_Passes": 3,
            "Last_SAT_Result": "PASS",
            "Major_Repair": False,
        },
        {
            "Furnace_ID": "HTF-05 (4340 Steel Temper)",
            "Class": "Class 4",
            "Inst_Type": "Type C",
            "Last_TUS_Date": today - timedelta(days=25),
            "Consec_TUS_Passes": 5,
            "Last_TUS_Result": "PASS",
            "Last_SAT_Date": today - timedelta(days=15),
            "Consec_SAT_Passes": 8,
            "Last_SAT_Result": "PASS",
            "Major_Repair": True,
        },
    ])


def evaluate_fleet(df_fleet: pd.DataFrame, ref_date: date | None = None) -> pd.DataFrame:
    """Evaluate AMS 2750H Table 11/15 intervals, extended eligibility, and failure/repair resets."""
    today = ref_date or date.today()
    rows = []

    for _, r in df_fleet.iterrows():
        f_id = str(r.get("Furnace_ID", "Unnamed"))
        f_cls = str(r.get("Class", "Class 2"))
        i_typ = str(r.get("Inst_Type", "Type A"))
        if f_cls not in TUS_INTERVALS:
            f_cls = "Class 2"
        if i_typ not in TUS_INTERVALS[f_cls]:
            i_typ = "Type A"

        last_tus_ts = pd.to_datetime(r.get("Last_TUS_Date"), errors="coerce")
        last_tus = last_tus_ts.date() if pd.notna(last_tus_ts) else today
        last_sat_ts = pd.to_datetime(r.get("Last_SAT_Date"), errors="coerce")
        last_sat = last_sat_ts.date() if pd.notna(last_sat_ts) else today

        tus_passes = int(r.get("Consec_TUS_Passes", 0) or 0)
        sat_passes = int(r.get("Consec_SAT_Passes", 0) or 0)
        tus_res = str(r.get("Last_TUS_Result", "PASS")).upper()
        sat_res = str(r.get("Last_SAT_Result", "PASS")).upper()
        major_repair = bool(r.get("Major_Repair", False))

        t_init_lbl, t_init_d, t_ext_lbl, t_ext_d = TUS_INTERVALS[f_cls][i_typ]
        s_init_lbl, s_init_d, s_ext_lbl, s_ext_d = SAT_INTERVALS[f_cls][i_typ]

        tus_reset_reasons = []
        if major_repair:
            tus_reset_reasons.append("Major Repair (Re-qualify & Initial Interval)")
        if tus_res == "FAIL":
            tus_reset_reasons.append("Failed TUS -> Reset to Initial")

        tus_extended = (tus_passes >= 2) and (not tus_reset_reasons)
        tus_days = t_ext_d if tus_extended else t_init_d
        tus_mode = f"Extended ({t_ext_lbl})" if tus_extended else f"Initial ({t_init_lbl})"
        next_tus = last_tus + timedelta(days=tus_days)
        tus_days_left = (next_tus - today).days

        if tus_days_left < 0 and tus_extended:
            tus_extended = False
            tus_mode = f"RESET Initial ({t_init_lbl})"
            tus_reset_reasons.append("Overdue TUS -> Extended Interval Voided")

        sat_reset_reasons = []
        if s_init_d is None:
            sat_mode = "N/A (Class 6)"
            next_sat_str = "N/A"
            sat_days_left = 999
        else:
            if major_repair:
                sat_reset_reasons.append("Major Repair -> Pre-Use SAT Required")
            if sat_res == "FAIL":
                sat_reset_reasons.append("Failed SAT -> Reset to Initial")

            sat_extended = (sat_passes >= 2) and (not sat_reset_reasons)
            sat_days = s_ext_d if sat_extended else s_init_d
            sat_mode = f"Extended ({s_ext_lbl})" if sat_extended else f"Initial ({s_init_lbl})"
            next_sat = last_sat + timedelta(days=sat_days)
            sat_days_left = (next_sat - today).days
            next_sat_str = next_sat.isoformat()

            if sat_days_left < 0 and sat_extended:
                sat_mode = f"RESET Initial ({s_init_lbl})"
                sat_reset_reasons.append("Overdue SAT -> Pre-Use SAT + Reset")

        all_reasons = tus_reset_reasons + sat_reset_reasons
        if tus_res == "FAIL" or sat_res == "FAIL":
            asset_status = "QUARANTINE (FAILED TEST)"
        elif major_repair:
            asset_status = "LOCKOUT (REPAIR RE-QUAL)"
        elif tus_days_left < 0 or sat_days_left < 0:
            asset_status = "OVERDUE LOCKOUT"
        elif tus_days_left <= 7 or sat_days_left <= 7:
            asset_status = "DUE SOON (<=7d)"
        else:
            asset_status = "PRODUCTION READY"

        rows.append({
            "Furnace_ID": f_id,
            "Class": f_cls,
            "Inst_Type": i_typ,
            "Status": asset_status,
            "TUS_Interval": tus_mode,
            "Next_TUS_Due": next_tus.isoformat(),
            "TUS_Days_Left": int(tus_days_left),
            "SAT_Interval": sat_mode,
            "Next_SAT_Due": next_sat_str,
            "SAT_Days_Left": None if s_init_d is None else int(sat_days_left),
            "Audit_Trigger": " | ".join(dict.fromkeys(all_reasons)) if all_reasons else "Compliant Schedule",
        })

    return pd.DataFrame(rows)


# ==============================================================================
# UPGRADE 7: FAILED-TEST BACK-DATE LOT IMPACT & 8D NCR BUILDER
# ==============================================================================
def default_suspect_lots_df(preset_name: str, setpoint_c: float, tol_c: float, ref_date: date | None = None) -> pd.DataFrame:
    """Create realistic aerospace production work orders run since the last passing test."""
    today = ref_date or date.today()
    short_alloy = preset_name.split("—")[0].strip()
    return pd.DataFrame([
        {
            "Work_Order": "WO-2026-4410",
            "Part_Description": "Turbine Shroud Segment (Flight-Critical)",
            "Alloy": short_alloy,
            "Run_Date": today - timedelta(days=11),
            "Batch_SP_C": float(setpoint_c),
            "Spec_Tol_C": float(tol_c),
            "Mass_kg": 42.0,
            "Lot_Value_USD": 68500.0,
            "Flight_Critical": True,
        },
        {
            "Work_Order": "WO-2026-4418",
            "Part_Description": "Actuator Clevis Bracket",
            "Alloy": short_alloy,
            "Run_Date": today - timedelta(days=7),
            "Batch_SP_C": float(setpoint_c),
            "Spec_Tol_C": round(float(tol_c) * 1.25, 1),
            "Mass_kg": 28.0,
            "Lot_Value_USD": 24000.0,
            "Flight_Critical": True,
        },
        {
            "Work_Order": "WO-2026-4425",
            "Part_Description": "Structural Rib Fitting",
            "Alloy": short_alloy,
            "Run_Date": today - timedelta(days=4),
            "Batch_SP_C": float(setpoint_c),
            "Spec_Tol_C": float(tol_c),
            "Mass_kg": 55.0,
            "Lot_Value_USD": 41200.0,
            "Flight_Critical": True,
        },
        {
            "Work_Order": "WO-2026-4431",
            "Part_Description": "Non-Flight Tooling Fixture Plate",
            "Alloy": "AISI 4340 / Tooling",
            "Run_Date": today - timedelta(days=2),
            "Batch_SP_C": float(setpoint_c),
            "Spec_Tol_C": max(14.0, round(float(tol_c) * 2.2, 1)),
            "Mass_kg": 65.0,
            "Lot_Value_USD": 6500.0,
            "Flight_Critical": False,
        },
    ])


def evaluate_backdate_lots(
    df_lots: pd.DataFrame,
    measured_error_c: float,
    co2_per_kg: float,
    last_pass_date: date,
) -> tuple[pd.DataFrame, dict]:
    """Assess every production lot processed since the last valid SAT/TUS."""
    assessed = []
    quarantined_value = 0.0
    quarantined_co2 = 0.0
    critical_count = 0
    reheat_count = 0
    mrb_count = 0
    release_count = 0

    for _, r in df_lots.iterrows():
        wo = str(r.get("Work_Order", "WO-N/A"))
        part = str(r.get("Part_Description", "Aerospace Part"))
        alloy = str(r.get("Alloy", "Alloy"))
        run_ts = pd.to_datetime(r.get("Run_Date"), errors="coerce")
        run_dt = run_ts.date() if pd.notna(run_ts) else date.today()
        sp = float(r.get("Batch_SP_C", 500.0) or 500.0)
        tol = float(r.get("Spec_Tol_C", 6.0) or 6.0)
        mass = float(r.get("Mass_kg", 0.0) or 0.0)
        val = float(r.get("Lot_Value_USD", 0.0) or 0.0)
        critical = bool(r.get("Flight_Critical", True))

        in_suspect_window = run_dt >= last_pass_date
        worst_temp = round(sp + measured_error_c, 1)
        abs_err = abs(measured_error_c)
        margin_pct = round((abs_err / max(tol, 0.1)) * 100.0, 1)

        if not in_suspect_window:
            tier = "EXEMPT (PRE-LAST PASS)"
            action = "Processed prior to last compliant test — no impact."
            release_count += 1
        elif abs_err > tol and measured_error_c > 0:
            tier = "CRITICAL — QUARANTINE / SCRAP REVIEW"
            action = "Hold lot immediately; over-temp breach risks irreversible metallurgical damage (MRB + Metallography)."
            quarantined_value += val
            quarantined_co2 += mass * co2_per_kg
            critical_count += 1
        elif abs_err > tol and measured_error_c < 0:
            tier = "HIGH — HOLD FOR RE-HEAT TREAT"
            action = "Quarantine lot; under-temp breach — evaluate re-solution/re-aging per alloy spec & hardness test."
            quarantined_value += val
            quarantined_co2 += mass * co2_per_kg
            reheat_count += 1
        elif margin_pct >= 75.0 or (critical and abs_err > 0.5 * tol):
            tier = "MODERATE — MRB CONCESSION"
            action = "Within spec tolerance but reduced safety margin; verify load-TC trace & hardness/conductivity."
            mrb_count += 1
        else:
            tier = "LOW — RELEASE AFTER QA REVIEW"
            action = "Worst-case thermal shift stayed safely inside alloy spec; log traceability & release."
            release_count += 1

        assessed.append({
            "Work_Order": wo,
            "Part_Description": part,
            "Alloy": alloy,
            "Run_Date": run_dt.isoformat(),
            "Worst_Case_Temp_C": worst_temp,
            "Spec_Window_C": f"{sp - tol:.1f}–{sp + tol:.1f}",
            "Tol_Used_Pct": margin_pct,
            "Lot_Value_USD": val,
            "CO2e_kg": round(mass * co2_per_kg, 1),
            "MRB_Disposition": tier,
            "Required_Action": action,
        })

    summary = {
        "total_lots": len(assessed),
        "critical_count": critical_count,
        "reheat_count": reheat_count,
        "mrb_count": mrb_count,
        "release_count": release_count,
        "quarantined_value_usd": quarantined_value,
        "quarantined_co2_kg": quarantined_co2,
    }
    return pd.DataFrame(assessed), summary


# ==============================================================================
# UPGRADE 9: AMS 2770 AL QUENCH DELAY & AMS 2769 VACUUM FURNACE AUDITORS
# ==============================================================================
def evaluate_ams2770_quench(
    thickness_mm: float,
    measured_delay_s: float,
    quenchant_type: str,
    bath_init_c: float,
    bath_final_c: float,
):
    """Audit wrought aluminum solution-HT quench delay & bath temp per SAE AMS 2770."""
    if thickness_mm <= 0.41:
        max_delay_s = 5.0
        gauge_band = "<= 0.41 mm (<= 0.016 in)"
    elif thickness_mm <= 0.81:
        max_delay_s = 7.0
        gauge_band = "0.42–0.81 mm (0.017–0.031 in)"
    elif thickness_mm <= 2.29:
        max_delay_s = 10.0
        gauge_band = "0.82–2.29 mm (0.032–0.090 in)"
    else:
        max_delay_s = 15.0
        gauge_band = "> 2.29 mm (> 0.090 in)"

    if "Cold Water" in quenchant_type:
        max_init_c, max_final_c, max_rise_c = 32.0, 38.0, 6.0
    elif "Polymer" in quenchant_type:
        max_init_c, max_final_c, max_rise_c = 32.0, 43.0, 11.0
    else:  # Hot Water (thick forgings)
        max_init_c, max_final_c, max_rise_c = 71.0, 82.0, 11.0

    bath_rise_c = round(bath_final_c - bath_init_c, 1)
    delay_pass = measured_delay_s <= max_delay_s
    init_pass = bath_init_c <= max_init_c
    final_pass = bath_final_c <= max_final_c
    rise_pass = bath_rise_c <= max_rise_c
    overall_pass = delay_pass and init_pass and final_pass and rise_pass

    reasons = []
    if not delay_pass:
        reasons.append(f"Quench delay ({measured_delay_s:.1f} s) exceeds AMS 2770 max ({max_delay_s:.0f} s for {gauge_band}).")
    if not init_pass:
        reasons.append(f"Initial bath temp ({bath_init_c:.1f} °C) exceeds {max_init_c:.0f} °C limit.")
    if not final_pass:
        reasons.append(f"Final bath temp ({bath_final_c:.1f} °C) exceeds {max_final_c:.0f} °C limit.")
    if not rise_pass:
        reasons.append(f"Bath temp rise ({bath_rise_c:.1f} °C) exceeds {max_rise_c:.0f} °C max rise (insufficient agitation/volume).")

    return {
        "overall_pass": overall_pass,
        "max_delay_s": max_delay_s,
        "gauge_band": gauge_band,
        "bath_rise_c": bath_rise_c,
        "max_init_c": max_init_c,
        "max_final_c": max_final_c,
        "max_rise_c": max_rise_c,
        "delay_pass": delay_pass,
        "bath_pass": init_pass and final_pass and rise_pass,
        "reasons": reasons,
    }


def evaluate_ams2769_vacuum(
    alloy_profile: str,
    p_start_um: float,
    p_end_um: float,
    hold_min: float,
    op_vac_torr: float,
    backfill_dew_c: float,
):
    """Audit vacuum furnace leak-up rate, operating vacuum & backfill dew point per AMS 2769."""
    spec = AMS2769_VACUUM_SPECS[alloy_profile]
    hold_hr = max(hold_min / 60.0, 1e-4)
    lur_um_hr = round((p_end_um - p_start_um) / hold_hr, 2)

    lur_pass = (lur_um_hr >= 0.0) and (lur_um_hr <= spec["max_lur_um_hr"])
    hold_pass = hold_min >= spec["min_hold_min"]
    vac_pass = op_vac_torr <= spec["max_op_vac_torr"]
    dew_pass = backfill_dew_c <= spec["max_dew_point_c"]
    overall_pass = lur_pass and hold_pass and vac_pass and dew_pass

    reasons = []
    if lur_um_hr < 0.0:
        reasons.append("Final pressure cannot be lower than initial pressure during an isolated leak-up test.")
    elif not lur_pass:
        reasons.append(f"Leak-Up Rate ({lur_um_hr:.2f} um Hg/hr) exceeds max {spec['max_lur_um_hr']:.1f} um Hg/hr.")
    if not hold_pass:
        reasons.append(f"Isolation hold ({hold_min:.0f} min) is shorter than {spec['min_hold_min']} min minimum.")
    if not vac_pass:
        reasons.append(f"Operating vacuum ({op_vac_torr:.1e} Torr) exceeds max {spec['max_op_vac_torr']:.1e} Torr.")
    if not dew_pass:
        reasons.append(f"Inert backfill dew point ({backfill_dew_c:.1f} °C) is wetter than {spec['max_dew_point_c']:.0f} °C max.")

    return {
        "overall_pass": overall_pass,
        "lur_um_hr": lur_um_hr,
        "max_lur_um_hr": spec["max_lur_um_hr"],
        "max_op_vac_torr": spec["max_op_vac_torr"],
        "min_hold_min": spec["min_hold_min"],
        "max_dew_point_c": spec["max_dew_point_c"],
        "lur_pass": lur_pass,
        "hold_pass": hold_pass,
        "vac_pass": vac_pass,
        "dew_pass": dew_pass,
        "risk_note": spec["risk_note"],
        "reasons": reasons,
    }


def generate_8d_ncr_pdf(
    ncr_id: str,
    furnace_id: str,
    f_class: str,
    inst_type: str,
    preset_name: str,
    preset: dict,
    trigger_event: str,
    ams_clause: str,
    measured_error_c: float,
    last_pass_date: date,
    d1_team: str,
    d4_root_cause: str,
    d5_pca: str,
    d7_preventive: str,
    assessed_df: pd.DataFrame,
    lot_summary: dict,
) -> bytes:
    """Generate a structured Aerospace 8D Non-Conformance & Lot Disposition Report PDF."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_page()

    pdf.set_fill_color(140, 28, 28)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.cell(0, 9.5, pdf_safe(f"AEROSPACE 8D NON-CONFORMANCE REPORT (NCR: {ncr_id})"), fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.2)
    pdf.cell(0, 5.2, pdf_safe(f"AS9100D / Nadcap AC7004 / SAE AMS 2750H  |  Issued: {datetime.now().strftime('%Y-%m-%d %H:%M')}"), fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_text_color(20, 20, 20)

    def sec(title: str):
        pdf.set_fill_color(238, 241, 246)
        pdf.set_font("Helvetica", "B", 9.0)
        pdf.cell(0, 6.0, pdf_safe(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.0)

    def kv(k: str, v: str):
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.cell(52, 4.7, pdf_safe(k), border=0)
        pdf.set_font("Helvetica", "", 8.2)
        pdf.cell(0, 4.7, pdf_safe(v), border=0, new_x="LMARGIN", new_y="NEXT")

    sec("D1. CROSS-FUNCTIONAL TEAM  &  D2. PROBLEM STATEMENT")
    kv("MRB / 8D Team (D1):", d1_team)
    kv("Furnace Asset / Class:", f"{furnace_id}  |  {f_class} / {inst_type}")
    kv("Active Process / Spec:", f"{preset_name}  ({preset['spec']})")
    kv("Non-Conformance Trigger:", f"{trigger_event}  ({ams_clause})")
    kv("Measured Deviation / Back-Date:", f"{measured_error_c:+.2f} C  |  Suspect Window Since Last Pass: {last_pass_date.isoformat()}")
    pdf.ln(2)

    sec("D3. INTERIM CONTAINMENT & BACK-DATED LOT IMPACT MATRIX")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.2)
    pdf.multi_cell(
        0, 4.4,
        pdf_safe(
            f"Immediate Lockout applied to {furnace_id}. All {lot_summary['total_lots']} work order(s) processed since "
            f"{last_pass_date.isoformat()} audited: {lot_summary['critical_count']} Critical Scrap Review, "
            f"{lot_summary['reheat_count']} Re-Heat Treat Hold, {lot_summary['mrb_count']} MRB Concession, "
            f"{lot_summary['release_count']} Release. Total Quarantined Value: ${lot_summary['quarantined_value_usd']:,.0f} "
            f"({lot_summary['quarantined_co2_kg']:,.0f} kg CO2e)."
        ),
    )
    pdf.ln(1.5)

    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_fill_color(245, 247, 250)
    pdf.cell(28, 5.2, "Work Order", border=1, fill=True)
    pdf.cell(48, 5.2, "Part Description", border=1, fill=True)
    pdf.cell(20, 5.2, "Run Date", border=1, fill=True, align="C")
    pdf.cell(24, 5.2, "Worst T (C)", border=1, fill=True, align="C")
    pdf.cell(22, 5.2, "Value ($)", border=1, fill=True, align="C")
    pdf.cell(48, 5.2, "MRB Disposition", border=1, fill=True, align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 7.5)
    for _, row in assessed_df.iterrows():
        pdf.cell(28, 4.8, pdf_safe(str(row["Work_Order"])[:15]), border=1)
        pdf.cell(48, 4.8, pdf_safe(str(row["Part_Description"])[:28]), border=1)
        pdf.cell(20, 4.8, pdf_safe(str(row["Run_Date"])), border=1, align="C")
        pdf.cell(24, 4.8, f"{row['Worst_Case_Temp_C']:.1f}", border=1, align="C")
        pdf.cell(22, 4.8, f"${row['Lot_Value_USD']:,.0f}", border=1, align="C")
        pdf.cell(48, 4.8, pdf_safe(str(row["MRB_Disposition"])[:28]), border=1, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2.5)

    sec("D4. ROOT CAUSE ANALYSIS (5-WHY) & METALLURGICAL EXPOSURE")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.2)
    risk_txt = preset["over_temp_risk"] if measured_error_c >= 0 else preset["under_temp_risk"]
    pdf.multi_cell(0, 4.4, pdf_safe(f"Root Cause: {d4_root_cause}"))
    pdf.ln(1.0)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 4.4, pdf_safe(f"Metallurgical Exposure: {risk_txt}"))
    pdf.ln(2.0)

    sec("D5. PERMANENT CORRECTIVE ACTION  &  D6. VERIFICATION (AMS 2750H RESET)")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.2)
    pdf.multi_cell(0, 4.4, pdf_safe(f"PCA (D5): {d5_pca}"))
    pdf.ln(1.0)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        0, 4.4,
        pdf_safe(
            f"Verification (D6): Complete full qualifying SAT and TUS on {furnace_id} prior to release. "
            "Per SAE AMS 2750H, furnace schedule is RESET to INITIAL INTERVALS until 2 consecutive passing surveys are achieved."
        ),
    )
    pdf.ln(2.0)

    sec("D7. PREVENTIVE ACTIONS  &  D8. MRB CLOSURE SIGN-OFF")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.2)
    pdf.multi_cell(0, 4.4, pdf_safe(f"Systemic Prevention (D7): {d7_preventive}"))
    pdf.ln(5.0)

    pdf.set_font("Helvetica", "", 8.2)
    pdf.cell(63, 5.0, "Special Process Eng: _________________", border=0)
    pdf.cell(63, 5.0, "MRB / Chief Met: ___________________", border=0)
    pdf.cell(64, 5.0, "QA Director: _________________", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)
    pdf.set_font("Helvetica", "I", 7.2)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 3.8, "Generated by PyroGuard 2750 (SAE AMS 2750H & Nadcap 8D RCCA Engine).", align="C")

    return bytes(pdf.output())


def generate_audit_pdf(
    furnace_id: str,
    engineer_name: str,
    preset_name: str,
    preset: dict,
    f_class: str,
    inst_type: str,
    setpoint_c: float,
    spec: dict,
    vol_m3: float,
    min_tcs: int,
    sat_status_label: str,
    sat_diff_str: str,
    tc_family: str,
    tc_res: dict,
    res_raw: dict,
    res_corr: dict,
    sensor_audit: dict,
    offset_opt: dict,
    roll_cf_summary: str,
    batch_kg: int,
    co2_saved: float,
    quench_summary: str = "Not Evaluated",
    vacuum_summary: str = "Not Evaluated",
) -> bytes:
    """Build a Nadcap-style SAE AMS 2750H Pyrometry Compliance Certificate PDF."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_page()

    pdf.set_fill_color(18, 38, 63)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.cell(0, 9.5, pdf_safe("PYROGUARD 2750 - SAE AMS 2750H COMPLIANCE CERTIFICATE"), fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.2)
    pdf.cell(0, 5.2, pdf_safe(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Standard: {preset['spec']} + SAE AMS 2750H"), fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    all_compliant = (
        res_corr["overall_pass"]
        and ("FAIL" not in sat_status_label)
        and (tc_res["status"] != "RETIRE / LOCKOUT")
    )
    if all_compliant:
        pdf.set_fill_color(22, 130, 68)
        verdict_txt = "OVERALL AUDIT DISPOSITION: COMPLIANT - APPROVED FOR AEROSPACE PRODUCTION"
    else:
        pdf.set_fill_color(185, 35, 35)
        verdict_txt = "OVERALL AUDIT DISPOSITION: NON-CONFORMANCE DETECTED - QUARANTINE / ACTION REQUIRED"

    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 7.0, pdf_safe(verdict_txt), fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_text_color(20, 20, 20)

    def section_title(title: str):
        pdf.set_fill_color(235, 240, 246)
        pdf.set_font("Helvetica", "B", 9.2)
        pdf.cell(0, 6.0, pdf_safe(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.0)

    def kv_row(label: str, val: str):
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.cell(62, 4.5, pdf_safe(label), border=0)
        pdf.set_font("Helvetica", "", 8.2)
        pdf.cell(0, 4.5, pdf_safe(val), border=0, new_x="LMARGIN", new_y="NEXT")

    section_title("1. FURNACE CLASSIFICATION & PROCESS ENVELOPE")
    kv_row("Furnace Asset ID:", furnace_id)
    kv_row("Special Process Engineer:", engineer_name)
    kv_row("Alloy Heat-Treat Cycle:", preset_name)
    kv_row("Furnace Class / Inst. Type:", f"{f_class} (+/-{spec['tus_tol_c']:.1f} C)  |  {inst_type}")
    kv_row("Qualified Setpoint / Band:", f"{setpoint_c:.1f} C  ({setpoint_c - spec['tus_tol_c']:.1f} C to {setpoint_c + spec['tus_tol_c']:.1f} C)")
    kv_row("Work-Zone Volume / Min TCs:", f"{vol_m3:.2f} m3  |  Minimum {min_tcs} TUS Sensors")
    pdf.ln(1.8)

    section_title("2. SYSTEM ACCURACY TEST (SAT) & THERMOCOUPLE LIFECYCLE")
    kv_row("SAT Compliance Result:", f"{sat_status_label}  (Measured SAT Diff: {sat_diff_str})")
    kv_row("Test TC Family / Status:", f"{tc_family}  |  {tc_res['status']}")
    kv_row("Remaining Sensor Life:", f"Days left: {tc_res['days_left']}/{tc_res['max_days']}  |  Uses left: {'Unlimited' if tc_res['uses_left'] is None else tc_res['uses_left']}")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "I", 7.8)
    pdf.multi_cell(0, 4.0, pdf_safe(f"Calibration Rule: {tc_res['recal_note']}"))
    pdf.ln(1.8)

    dl = res_corr["datalog"]
    section_title("3. TUS CALIBRATION, FAILED-SENSOR AUDIT & OFFSET OPTIMIZER")
    kv_row("Applied Calibration CFs:", roll_cf_summary)
    kv_row("Raw vs. Corrected Verdict:", f"Raw: {'PASS' if res_raw['thermal_pass'] else 'FAIL'}  |  Corrected (Governing): {'PASS' if res_corr['overall_pass'] else 'FAIL'}")
    kv_row("Data-Log Start / Interval:", f"Start: {'PASS' if dl['start_temp_pass'] else 'FAIL'} ({dl['start_max_temp']:.1f} C)  |  Interval: {'PASS' if dl['interval_pass'] else 'FAIL'} ({dl['max_dt']:.1f} min)")
    kv_row("Failed TUS Sensor Audit:", f"{'PASS' if sensor_audit['sensor_audit_pass'] else 'FAIL'} ({sensor_audit['n_failed']} failed / max {sensor_audit['max_allowed']} allowed)")
    kv_row("Continuous Soak / Overshoot:", f"{res_corr['soak_duration_min']:.0f} min (min 30)  |  Overshoot: {'PASS' if not res_corr['overshoot_viol'] else 'FAIL'} (Peak {res_corr['max_temp']:.1f} C)")
    if offset_opt.get("valid"):
        reloc_txt = "Exempt (<=1/2 Tol)" if offset_opt["relocation_exempt"] else "Relocate Hot/Cold TCs if changed"
        kv_row("TUS Offset Tuning (§3.2.6):", f"{offset_opt['verdict']} | Rec. Shift: {offset_opt['recommended_offset']:+.2f} C (Cum: {offset_opt['recommended_cum_offset']:+.2f} C)")
        if inst_type in ("Type A", "Type C"):
            kv_row("Type A/C Relocation (§3.5.15):", reloc_txt)
    pdf.ln(1.4)

    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_fill_color(245, 247, 250)
    pdf.cell(60, 5.0, "Thermocouple Position", border=1, fill=True)
    pdf.cell(32, 5.0, "Raw Mean (C)", border=1, fill=True, align="C")
    pdf.cell(35, 5.0, "Corrected Mean (C)", border=1, fill=True, align="C")
    pdf.cell(33, 5.0, "Corr. Dev (C)", border=1, fill=True, align="C")
    pdf.cell(30, 5.0, "Status", border=1, fill=True, align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 7.8)
    failed_set = set(res_corr.get("failed_tcs", []))
    for tc_name in TC_LOCATIONS.keys():
        if tc_name in failed_set:
            pdf.cell(60, 4.5, pdf_safe(tc_name), border=1)
            pdf.cell(32, 4.5, "FAILED", border=1, align="C")
            pdf.cell(35, 4.5, "EXCLUDED", border=1, align="C")
            pdf.cell(33, 4.5, "N/A", border=1, align="C")
            pdf.cell(30, 4.5, "SENSOR FAIL", border=1, align="C", new_x="LMARGIN", new_y="NEXT")
        elif tc_name in res_corr["tc_means"]:
            corr_val = float(res_corr["tc_means"][tc_name])
            raw_val = float(res_raw["tc_means"].get(tc_name, corr_val))
            dev = corr_val - setpoint_c
            zone_ok = "IN SPEC" if abs(dev) <= spec["tus_tol_c"] else "OUT OF SPEC"
            pdf.cell(60, 4.5, pdf_safe(tc_name), border=1)
            pdf.cell(32, 4.5, f"{raw_val:.1f}", border=1, align="C")
            pdf.cell(35, 4.5, f"{corr_val:.1f}", border=1, align="C")
            pdf.cell(33, 4.5, f"{dev:+.1f}", border=1, align="C")
            pdf.cell(30, 4.5, zone_ok, border=1, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.8)

    section_title("4. PROCESS CHECKS (AMS 2770 / 2769), METALLURGY & CARBON")
    kv_row("AMS 2770 Quench Delay Audit:", quench_summary)
    kv_row("AMS 2769 Vacuum Leak-Up Audit:", vacuum_summary)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.0)
    if res_corr["overall_pass"]:
        met_msg = f"Microstructure Protected: {preset['target_microstructure']}"
    else:
        reasons = []
        if not sensor_audit["sensor_audit_pass"]:
            reasons.extend([f"SENSOR FAILURE RULE: {r}" for r in sensor_audit["reasons"]])
        if not dl["start_temp_pass"]:
            reasons.append(f"PROCEDURAL: Late log start ({dl['start_max_temp']:.1f} C > {dl['start_limit_c']:.1f} C).")
        if not dl["interval_pass"]:
            reasons.append(f"PROCEDURAL: Sampling interval ({dl['max_dt']:.1f} min) exceeds 2.0 min max.")
        if res_corr["overshoot_viol"]:
            reasons.append(f"OVER-TEMP ({res_corr['hot_tc']}): {preset['over_temp_risk']}")
        if res_corr["undertemp_viol"]:
            reasons.append(f"UNDER-TEMP ({res_corr['cold_tc']}): {preset['under_temp_risk']}")
        if not reasons:
            reasons.append("Continuous 30-minute stabilization requirement not achieved.")
        met_msg = " | ".join(reasons)
    pdf.multi_cell(0, 4.2, pdf_safe(met_msg))
    pdf.ln(0.8)
    kv_row("Batch Mass / Carbon Protected:", f"{batch_kg} kg  |  {co2_saved:,.0f} kg CO2e prevented scrap impact")
    pdf.ln(4.0)

    pdf.set_font("Helvetica", "", 8.0)
    pdf.cell(63, 4.8, "Prepared By: _____________________", border=0)
    pdf.cell(63, 4.8, "QA Review: _____________________", border=0)
    pdf.cell(64, 4.8, "Date: _______________", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.2)
    pdf.set_font("Helvetica", "I", 7.0)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 3.6, "Generated by PyroGuard 2750 (SAE AMS 2750H / 2770 / 2769 Aerospace Thermal Compliance Suite).", align="C")

    return bytes(pdf.output())