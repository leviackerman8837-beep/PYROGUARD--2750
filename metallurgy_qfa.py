import numpy as np
import pandas as pd

# ==============================================================================
# EVANCHO-STALEY QUENCH FACTOR ANALYSIS (QFA) & MIL-HDBK-5J BASELINES
# ==============================================================================
R_GAS = 8.3143   # J/(mol*K)
RHO_AL = 2810.0  # kg/m^3 (Al 7075)
CP_AL = 960.0    # J/(kg*K) (Al 7075 average 100-475 C)

# Published Evancho-Staley C-curve constants (ASM Handbook Vol. 4 / Staley 1987)
QFA_ALLOYS = {
    "Al 7075-T6 (Sheet/Plate — AMS 4045 / MIL-HDBK-5J)": {
        "k1": -0.00501,
        "k2": 4.1e-13,
        "k3": 1050.0,
        "k4": 780.0,
        "k5": 1.40e5,
        "sigma_max_mpa": 545.0,
        "mil_fty_min_mpa": 462.0,   # 67 ksi (MIL-HDBK-5J Ch. 3.7 conservative A/S-basis min)
        "mil_fty_min_ksi": 67.0,
        "mil_ftu_min_mpa": 524.0,   # 76 ksi
        "mil_ftu_min_ksi": 76.0,
        "t_start_c": 475.0,
        "valid_min_c": 150.0,
        "valid_max_c": 425.0,
        "citation": "Evancho & Staley (1974), Met. Trans. 5 / ASM Handbook Vol. 4 / MIL-HDBK-5J Ch. 3.7",
    },
    "Al 7075-T73 (Over-Aged SCC-Resistant — AMS 4078)": {
        "k1": -0.00501,
        "k2": 1.37e-13,
        "k3": 1069.0,
        "k4": 737.0,
        "k5": 1.37e5,
        "sigma_max_mpa": 475.0,
        "mil_fty_min_mpa": 386.0,   # 56 ksi
        "mil_fty_min_ksi": 56.0,
        "mil_ftu_min_mpa": 462.0,   # 67 ksi
        "mil_ftu_min_ksi": 67.0,
        "t_start_c": 475.0,
        "valid_min_c": 150.0,
        "valid_max_c": 425.0,
        "citation": "Staley (1987), Mater. Sci. Technol. 3 / ASM Handbook Vol. 4 / MIL-HDBK-5J Ch. 3.7",
    },
}

QUENCH_HTC_W_M2K = {
    "Cold Water (AMS 2770 Standard — Max 32 °C)": 5500.0,
    "Polymer / PAG Glycol Solution (10–25%)": 2600.0,
    "Hot Water (Thick Forgings Only — 60–71 °C)": 1100.0,
}

# MIL-HDBK-5J Room-Temperature Structural Design Allowables (Reference Baselines)
MIL_HDBK_5J_TABLE = pd.DataFrame([
    {
        "Alloy & Temper": "Al 7075-T6 (Sheet/Plate)",
        "Material Spec": "AMS 4045 / QQ-A-250/12",
        "Ftu Min (ksi / MPa)": "76–78 / 524–538",
        "Fty Min (ksi / MPa)": "67–70 / 462–483",
        "Pyrometry Risk": "Quench Q > 33 or SHT > 482 °C drops Fty below 67 ksi & causes IGC.",
    },
    {
        "Alloy & Temper": "Al 7075-T73 (Plate/Forging)",
        "Material Spec": "AMS 4078",
        "Ftu Min (ksi / MPa)": "67 / 462",
        "Fty Min (ksi / MPa)": "56 / 386",
        "Pyrometry Risk": "Under-aging loses SCC immunity; slow quench drops Fty below 56 ksi.",
    },
    {
        "Alloy & Temper": "Inconel 718 (STA Sheet/Bar)",
        "Material Spec": "AMS 5596 / AMS 5662",
        "Ftu Min (ksi / MPa)": "180–185 / 1241–1276",
        "Fty Min (ksi / MPa)": "150 / 1034",
        "Pyrometry Risk": "Over-aging (>724 °C) coarsens gamma'' and precipitates Nb-depleting delta.",
    },
    {
        "Alloy & Temper": "Ti-6Al-4V (Annealed Sheet)",
        "Material Spec": "AMS 4911",
        "Ftu Min (ksi / MPa)": "134 / 924",
        "Fty Min (ksi / MPa)": "126 / 869",
        "Pyrometry Risk": "Vacuum LUR > 5 um/hr forms brittle alpha-case & slashes LCF life.",
    },
    {
        "Alloy & Temper": "AISI 4340 (260 ksi HT)",
        "Material Spec": "AMS 6414 / AMS 6415",
        "Ftu Min (ksi / MPa)": "260 / 1793",
        "Fty Min (ksi / MPa)": "217 / 1496",
        "Pyrometry Risk": "Temper > 260 °C enters Tempered Martensite Embrittlement (TME) zone.",
    },
])


def evancho_staley_ct(temp_c: np.ndarray | float, alloy_key: str) -> np.ndarray:
    """Evaluate Evancho-Staley critical time C_T(T) in seconds for 99.5% sigma_max."""
    p = QFA_ALLOYS[alloy_key]
    t_arr = np.asarray(temp_c, dtype=float)
    t_k = t_arr + 273.15
    ct = np.full_like(t_k, np.inf, dtype=float)
    valid = (t_arr >= p["valid_min_c"]) & (t_arr <= p["valid_max_c"]) & (t_k < p["k4"] - 5.0)
    tk = t_k[valid]
    exponent = (p["k3"] * (p["k4"] ** 2)) / (R_GAS * tk * ((p["k4"] - tk) ** 2)) + (p["k5"] / (R_GAS * tk))
    ct[valid] = (-p["k1"]) * p["k2"] * np.exp(np.clip(exponent, -50.0, 200.0))
    return ct


def compute_iso_strength_curves(alloy_key: str) -> dict:
    """Compute physical 99.5%, 95%, and 90% iso-yield-strength C-curves + exact nose coordinates."""
    p = QFA_ALLOYS[alloy_key]
    t_grid = np.linspace(p["valid_min_c"] + 20.0, p["valid_max_c"] - 5.0, 220)
    ct_995 = evancho_staley_ct(t_grid, alloy_key)
    ct_95 = ct_995 * (np.log(0.95) / p["k1"])
    ct_90 = ct_995 * (np.log(0.90) / p["k1"])

    nose_idx = int(np.argmin(ct_995))
    return {
        "temp_c": t_grid,
        "ct_995_s": ct_995,
        "ct_95_s": ct_95,
        "ct_90_s": ct_90,
        "nose_temp_c": round(float(t_grid[nose_idx]), 1),
        "nose_time_995_s": round(float(ct_995[nose_idx]), 4),
        "nose_time_95_s": round(float(ct_95[nose_idx]), 3),
    }


def simulate_lumped_quench(
    thickness_mm: float,
    delay_s: float,
    quenchant_type: str,
    bath_init_c: float,
    bath_final_c: float,
    t_start_c: float = 475.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lumped-capacitance two-sided cooling: air transfer delay + liquid immersion."""
    lc = max(float(thickness_mm), 0.25) * 1e-3 / 2.0
    h_air = 45.0  # W/(m^2*K) natural convection + radiation in shop air near 400-475 C
    h_base = QUENCH_HTC_W_M2K.get(quenchant_type, 5500.0)
    h_quench = h_base * max(0.45, 1.0 - 0.012 * max(0.0, float(bath_final_c) - 25.0))

    tau_air = (RHO_AL * CP_AL * lc) / h_air
    tau_quench = (RHO_AL * CP_AL * lc) / h_quench

    dt = 0.05
    t_air = np.arange(0.0, float(delay_s) + dt * 0.5, dt)
    t_amb = 25.0
    temp_air = t_amb + (t_start_c - t_amb) * np.exp(-t_air / tau_air)

    temp_entry = float(temp_air[-1])
    quench_dur = max(15.0, min(90.0, 5.0 * tau_quench))
    t_q_rel = np.arange(dt, quench_dur + dt * 0.5, dt)
    t_bath_eff = 0.5 * (float(bath_init_c) + float(bath_final_c))
    temp_q = t_bath_eff + (temp_entry - t_bath_eff) * np.exp(-t_q_rel / tau_quench)

    t_all = np.concatenate([t_air, float(delay_s) + t_q_rel])
    temp_all = np.concatenate([temp_air, temp_q])
    return t_all, temp_all, round(temp_entry, 1)


def integrate_quench_factor(t_s: np.ndarray, temp_c: np.ndarray, alloy_key: str) -> dict:
    """Integrate Evancho-Staley Quench Factor Q = integral(dt / C_T(T)) and predict yield strength."""
    p = QFA_ALLOYS[alloy_key]
    t_arr = np.asarray(t_s, dtype=float)
    T_arr = np.asarray(temp_c, dtype=float)

    order = np.argsort(t_arr)
    t_arr, T_arr = t_arr[order], T_arr[order]

    dt_arr = np.diff(t_arr)
    T_mid = 0.5 * (T_arr[:-1] + T_arr[1:])
    cts = evancho_staley_ct(T_mid, alloy_key)

    dQ = np.where(np.isfinite(cts) & (cts > 0.0) & (dt_arr > 0.0), dt_arr / cts, 0.0)
    Q_cum = np.concatenate([[0.0], np.cumsum(dQ)])
    Q_total = float(Q_cum[-1])

    sigma_pred_mpa = float(p["sigma_max_mpa"] * np.exp(p["k1"] * Q_total))
    sigma_pred_ksi = sigma_pred_mpa / 6.89476
    pct_retained = float(100.0 * np.exp(p["k1"] * Q_total))
    margin_mpa = sigma_pred_mpa - p["mil_fty_min_mpa"]

    idx_400 = np.where(T_arr <= 400.0)[0]
    idx_290 = np.where(T_arr <= 290.0)[0]
    if len(idx_400) > 0 and len(idx_290) > 0 and idx_290[0] > idx_400[0]:
        avg_rate = (T_arr[idx_400[0]] - T_arr[idx_290[0]]) / max(t_arr[idx_290[0]] - t_arr[idx_400[0]], 1e-4)
    else:
        avg_rate = 0.0

    if Q_total <= 12.0:
        igc_risk = "LOW (Pitting Only — Optimal T6)"
    elif Q_total <= 25.0:
        igc_risk = "MODERATE (Slight IGC Susceptibility)"
    else:
        igc_risk = "HIGH (Severe Grain-Boundary IGC / Exfoliation)"

    return {
        "Q": round(Q_total, 2),
        "Q_cum": Q_cum,
        "sigma_pred_mpa": round(sigma_pred_mpa, 1),
        "sigma_pred_ksi": round(sigma_pred_ksi, 1),
        "sigma_max_mpa": p["sigma_max_mpa"],
        "pct_retained": round(pct_retained, 1),
        "mil_fty_min_mpa": p["mil_fty_min_mpa"],
        "mil_fty_min_ksi": p["mil_fty_min_ksi"],
        "margin_mpa": round(margin_mpa, 1),
        "meets_mil_hdbk_5j": sigma_pred_mpa >= p["mil_fty_min_mpa"],
        "avg_rate_400_290": round(float(avg_rate), 1),
        "igc_risk": igc_risk,
        "citation": p["citation"],
    }