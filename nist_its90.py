import numpy as np
import pandas as pd

# ==============================================================================
# OFFICIAL NIST MONOGRAPH 175 (ITS-90) THERMOCOUPLE REFERENCE FUNCTIONS
# Reference Junction = 0.0 °C | EMF in millivolts (mV) | Temp in °C (ITS-90)
# ==============================================================================

# Type K (Ni-Cr vs. Ni-Al): 0 °C to 1372 °C (NIST Monograph 175 direct poly + magnetic ordering term)
_TYPE_K_C = [
    -0.176004136860e-01,
     0.389212049750e-01,
     0.185587700320e-04,
    -0.994575928740e-07,
     0.318409457190e-09,
    -0.560728448890e-12,
     0.560750590590e-15,
    -0.320207200030e-18,
     0.971511471520e-22,
    -0.121047212750e-25,
]
_TYPE_K_EXP = (0.118597600000, -0.118343200000e-03, 126.9686)

# Type S (Pt-10%Rh vs. Pt): 0 °C to 1064.18 °C (NIST Monograph 175 direct 8th-order poly)
_TYPE_S_C = [
     0.0,
     0.540313308631e-02,
     0.125934289740e-04,
    -0.232477968689e-07,
     0.322028823036e-10,
    -0.331465196389e-13,
     0.255744251786e-16,
    -0.125068871393e-19,
     0.271443176145e-23,
]

# Type N (Nicrosil vs. Nisil): NIST ITS-90 Rational Polynomials (0–600 °C & 600–1300 °C)
_TYPE_N_RAT_LOW = {
    "T0": 3.1534505e02, "V0": 9.8870997e00,
    "p": (2.7988676e01, 1.5417343e00, -1.4689457e-01, -6.8322712e-03),
    "q": (6.2600036e-02, -5.1489572e-03, -2.8835863e-04),
}
_TYPE_N_RAT_HIGH = {
    "T0": 1.0340172e03, "V0": 3.7565475e01,
    "p": (2.6029492e01, -6.0783095e-01, -9.7742562e-03, -3.3148813e-06),
    "q": (-2.5351881e-02, -3.8746827e-04, 1.7088177e-06),
}

TC_SPECS = {
    "Type K (Chromel–Alumel)": {
        "code": "K",
        "t_min": 0.0,
        "t_max": 1372.0,
        "v_min": 0.0,
        "v_max": 54.886,
        "astm_e230_std": "±2.2 °C or ±0.75%",
        "astm_e230_spl": "±1.1 °C or ±0.40%",
        "note": "Most common aerospace base-metal TUS/SAT wire; susceptible to green-rot oxidation in marginal vacuum.",
    },
    "Type N (Nicrosil–Nisil)": {
        "code": "N",
        "t_min": 0.0,
        "t_max": 1300.0,
        "v_min": 0.0,
        "v_max": 47.513,
        "astm_e230_std": "±2.2 °C or ±0.75%",
        "astm_e230_spl": "±1.1 °C or ±0.40%",
        "note": "Superior high-temp drift resistance vs. Type K (10 uses vs. 5 uses at 260–649 °C under AMS 2750).",
    },
    "Type S (Pt-10%Rh vs. Pt)": {
        "code": "S",
        "t_min": 0.0,
        "t_max": 1064.18,
        "v_min": 0.0,
        "v_max": 10.334,
        "astm_e230_std": "±1.5 °C or ±0.25%",
        "astm_e230_spl": "±0.6 °C or ±0.10%",
        "note": "Noble-metal primary/secondary standard; low Seebeck output (~10 uV/°C) demands shielded leads & clean junctions.",
    },
}


def _eval_poly(x: float, coeffs: list[float]) -> float:
    """Horner's method polynomial evaluation for numerical stability."""
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _type_n_mv_to_temp(emf_mv: float) -> float:
    """Evaluate NIST ITS-90 Type N rational inverse polynomial (mV -> °C)."""
    cfg = _TYPE_N_RAT_LOW if emf_mv <= 20.613 else _TYPE_N_RAT_HIGH
    dv = emf_mv - cfg["V0"]
    p1, p2, p3, p4 = cfg["p"]
    q1, q2, q3 = cfg["q"]
    num = dv * (p1 + dv * (p2 + dv * (p3 + p4 * dv)))
    den = 1.0 + dv * (q1 + dv * (q2 + q3 * dv))
    return cfg["T0"] + (num / den)


def temp_to_emf_mv(temp_c: float, tc_label: str) -> float:
    """Convert ITS-90 temperature (°C, ref 0 °C) to thermoelectric EMF (mV)."""
    spec = TC_SPECS[tc_label]
    t = float(np.clip(temp_c, spec["t_min"], spec["t_max"]))
    code = spec["code"]

    if code == "K":
        a0, a1, a2 = _TYPE_K_EXP
        return _eval_poly(t, _TYPE_K_C) + a0 * float(np.exp(a1 * ((t - a2) ** 2)))
    if code == "S":
        return _eval_poly(t, _TYPE_S_C)
    # Type N: invert monotonic rational function via bisection to <1e-9 mV
    lo, hi = spec["v_min"], spec["v_max"]
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _type_n_mv_to_temp(mid) < t:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def emf_mv_to_temp_c(emf_mv: float, tc_label: str) -> float:
    """Convert thermoelectric EMF (mV, ref 0 °C) to ITS-90 temperature (°C)."""
    spec = TC_SPECS[tc_label]
    v = float(np.clip(emf_mv, spec["v_min"], spec["v_max"]))
    code = spec["code"]

    if code == "N":
        return _type_n_mv_to_temp(v)
    # Type K & Type S: invert exact direct NIST polynomial via bisection to <1e-7 °C
    lo, hi = spec["t_min"], spec["t_max"]
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if temp_to_emf_mv(mid, tc_label) < v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cjc_mv_to_temp_c(measured_mv: float, cjc_temp_c: float, tc_label: str) -> tuple[float, float, float]:
    """Apply Cold-Junction Compensation: E_total = E_measured + E(T_cjc), then invert to °C."""
    e_cjc = temp_to_emf_mv(cjc_temp_c, tc_label)
    e_total = float(measured_mv) + e_cjc
    t_hot = emf_mv_to_temp_c(e_total, tc_label)
    return t_hot, e_cjc, e_total


def seebeck_uv_per_c(temp_c: float, tc_label: str) -> float:
    """Compute local Seebeck sensitivity dE/dT in microvolts per °C."""
    spec = TC_SPECS[tc_label]
    t = float(np.clip(temp_c, spec["t_min"] + 0.5, spec["t_max"] - 0.5))
    dt = 0.5
    de_mv = temp_to_emf_mv(t + dt, tc_label) - temp_to_emf_mv(t - dt, tc_label)
    return round((de_mv / (2.0 * dt)) * 1000.0, 2)


def convert_temp_df_to_mv(df_temp: pd.DataFrame, tc_label: str, cjc_temp_c: float = 25.0) -> pd.DataFrame:
    """Convert a °C TUS DataFrame into raw instrument-terminal millivolt (mV) readings."""
    e_cjc = temp_to_emf_mv(cjc_temp_c, tc_label)
    df_mv = df_temp.copy()
    for col in df_mv.columns:
        if col != "Time_min":
            df_mv[col] = [round(temp_to_emf_mv(float(val), tc_label) - e_cjc, 4) for val in df_mv[col]]
    return df_mv


def convert_mv_df_to_temp(df_mv: pd.DataFrame, tc_label: str, cjc_temp_c: float = 25.0) -> pd.DataFrame:
    """Convert a raw millivolt (mV) TUS CSV log into ITS-90 °C using Cold-Junction Compensation."""
    e_cjc = temp_to_emf_mv(cjc_temp_c, tc_label)
    df_temp = df_mv.copy()
    for col in df_temp.columns:
        if col != "Time_min":
            df_temp[col] = [round(emf_mv_to_temp_c(float(val) + e_cjc, tc_label), 2) for val in df_temp[col]]
    return df_temp