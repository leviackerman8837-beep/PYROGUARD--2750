from datetime import date, timedelta
import importlib
import io
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import ams2750_engine as eng
import nist_its90 as nist
import ml_diagnostics as mld
import metallurgy_qfa as qfa
import pro_features as pro

importlib.reload(eng)
importlib.reload(nist)
importlib.reload(mld)
importlib.reload(qfa)
importlib.reload(pro)

st.set_page_config(
    page_title="PyroGuard 2750 — Aerospace Pyrometry & ML Suite",
    page_icon="🔥",
    layout="wide",
)


@st.cache_resource(show_spinner="Training TUS Random Forest Fault Classifier...")
def get_tus_rf_bundle():
    return mld.train_tus_fault_classifier(list(eng.TC_LOCATIONS.keys()))


@st.cache_resource(show_spinner="Training 12-TC Virtual Sensor Reconstructors & IsolationForest...")
def get_tu_berlin_ml_cached(npz_bytes: bytes):
    ds = mld.load_tu_berlin_npz(io.BytesIO(npz_bytes))
    suite = mld.train_tu_berlin_ml_suite(ds)
    return ds, suite


# --- SIDEBAR: ALLOY CYCLE, 60-SECOND GUIDED TOUR & LIVE PHYSICS V&V BADGE ---
with st.sidebar:
    st.header("1. Select Alloy Cycle")
    preset_name = st.selectbox(
        "Production Heat-Treat Preset",
        list(eng.ALLOY_PRESETS.keys()),
        index=0,
        help="Auto-configures Furnace Class, Instrumentation Type, Setpoint, Calibration Points, and Metallurgical Risk Envelope.",
    )
    preset = eng.ALLOY_PRESETS[preset_name]
    st.caption(f"**Spec:** {preset['spec']}  |  **Target:** {preset['target_microstructure']}")
    with st.expander("Metallurgical Risk Envelope"):
        st.markdown(f"**Over-Temp:** {preset['over_temp_risk']}")
        st.markdown(f"**Under-Temp:** {preset['under_temp_risk']}")

    st.divider()
    with st.expander("60-Second Guided Tour (Start Here)", expanded=False):
        st.markdown(
            "1. **Tab 2 (SAT & NIST mV):** Toggle *Raw EMF (mV)* for live NIST ITS-90 CJC & check the **95% Drift Forecast**.\n"
            "2. **Tab 3 (TUS & 3D Map):** Pick *GRAPHTEC GL840* (real 14-CH CSV) or *Door-Seal Cold Leak*, slide the **3D Thermal Slice** & open **Step D (ML Diagnosis)**.\n"
            "3. **Tab 7 (Quench QFA):** Set thickness `0.80 mm` & delay `12.0 s` to see **Evancho–Staley Q** breach **MIL-HDBK-5J**.\n"
            "4. **Tab 8 (Real 12-TC ML):** Inspect silent-drift localization on the **TU Berlin** dataset.\n"
            "5. **Tab 9 (Audit Pack):** Download the **1-Click Nadcap .ZIP Pack** with SHA-256 stamped PDFs."
        )

    vv_ok, vv_df = pro.run_vv_checks(nist, eng, qfa)
    if vv_ok:
        st.success(f"Physics V&V Self-Check: {len(vv_df)}/{len(vv_df)} PASSED")
    else:
        st.error("Physics V&V Self-Check: ATTENTION REQUIRED")
    with st.expander("View V&V Benchmark Proof"):
        st.dataframe(vv_df, width="stretch", hide_index=True)

# --- HEADER & LIVE 5-GATE PLANT COMPLIANCE STRIP ---
st.title("PyroGuard 2750 — SAE AMS 2750H Pyrometry & ML Diagnostics Suite")
st.caption(
    f"Active Cycle: **{preset_name}**  |  Standards: {preset['spec']} · SAE AMS 2750H / 2770 / 2769 · NIST ITS-90 · MIL-HDBK-5J"
)
top_status_strip = st.empty()

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "1. Furnace Setup",
    "2. SAT, NIST mV & SPC",
    "3. TUS, GL840 & 3D ML",
    "4. TC Reuse",
    "5. Fleet Scheduler",
    "6. Lot Impact & 8D NCR",
    "7. Quench QFA & Vacuum",
    "8. ML Drift Lab (12-TC)",
    "9. Audit Pack (.ZIP/PDF)",
])

# --- TAB 1: FURNACE CLASSIFIER ---
with tab1:
    st.caption("Configure furnace uniformity class, instrumentation type, operating setpoint, and work-zone dimensions.")
    c1, c2 = st.columns(2)
    class_keys = list(eng.FURNACE_CLASSES.keys())
    inst_keys = list(eng.INSTRUMENTATION_TYPES.keys())

    with c1:
        f_class = st.selectbox("Furnace Class (AMS 2750H Table 8)", class_keys, index=class_keys.index(preset["f_class"]), key=f"f_class_{preset_name}")
        inst_type = st.selectbox("Instrumentation Type", inst_keys, index=inst_keys.index(preset["inst_type"]), key=f"inst_{preset_name}")
        setpoint_c = st.number_input("Qualified Operating Setpoint (°C)", 80.0, 1300.0, float(preset["setpoint_c"]), 5.0, key=f"sp_{preset_name}")
    with c2:
        L = st.number_input("Work Zone Length (m)", 0.2, 5.0, 1.2, 0.1)
        W = st.number_input("Work Zone Width (m)", 0.2, 5.0, 0.9, 0.1)
        H = st.number_input("Work Zone Height (m)", 0.2, 5.0, 0.9, 0.1)
        vol_m3 = L * W * H
        vol_ft3 = vol_m3 * 35.3147

    spec = eng.FURNACE_CLASSES[f_class]
    min_tcs = 5 if vol_ft3 <= 3.0 else (9 if vol_ft3 <= 225.0 else 14)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("TUS Tolerance", f"±{spec['tus_tol_c']:.1f} °C", delta=f"±{pro.delta_c_to_f(spec['tus_tol_c']):.1f} °F")
    sat_str = f"±{spec['sat_abs_c']} °C / ±{spec['sat_pct']*100:.1f}%" if spec["sat_abs_c"] else "N/A (Class 6)"
    m2.metric("Max SAT Difference", sat_str, delta=f"SP: {pro.c_to_f(setpoint_c):.0f} °F")
    m3.metric("Work Zone Volume", f"{vol_m3:.2f} m³", delta=f"{vol_ft3:.1f} ft³")
    m4.metric("Min TUS Sensors", f"{min_tcs} TCs", delta="AMS 2750H Table 14")

    low_win, high_win = setpoint_c - spec["tus_tol_c"], setpoint_c + spec["tus_tol_c"]
    t_init_l, _, t_ext_l, _ = eng.TUS_INTERVALS[f_class][inst_type]
    s_init_l, _, s_ext_l, _ = eng.SAT_INTERVALS[f_class][inst_type]
    st.info(
        f"**{inst_type}:** {eng.INSTRUMENTATION_TYPES[inst_type]}\n\n"
        f"**Safe Window:** `{low_win:.1f}–{high_win:.1f} °C` (`{pro.c_to_f(low_win):.0f}–{pro.c_to_f(high_win):.0f} °F`)  |  "
        f"**Intervals:** TUS `{t_init_l} -> {t_ext_l}` · SAT `{s_init_l} -> {s_ext_l}`"
    )

# --- TAB 2: SAT CALCULATOR, NIST ITS-90 mV, FTI GUARD & 95% PI SPC ---
with tab2:
    st.caption("Validate furnace control accuracy using direct °C or raw NIST ITS-90 millivolts, verify field calibrator accuracy, and forecast drift risk.")
    mode_c1, mode_c2 = st.columns(2)
    with mode_c1:
        sat_input_mode = st.radio("Field Test Instrument Input Mode", ["Direct Temperature (°C)", "Raw Thermocouple EMF (mV) + NIST ITS-90 CJC"], horizontal=True, key="sat_input_mode")
    with mode_c2:
        sat_cert_mode = st.radio("Certificate Sign Convention", ["Correction Factor (Add to Reading)", "Deviation / Error (Subtract from Reading)"], horizontal=True, key="sat_cert_mode")

    s1, s2 = st.columns(2)
    sat_tc_type = list(nist.TC_SPECS.keys())[0]
    with s1:
        ctrl_reading = st.number_input("Furnace Control Instrument Reading (°C)", value=round(setpoint_c + 1.2, 1), step=0.1, key=f"ctrl_{preset_name}")
        if "Raw Thermocouple EMF" in sat_input_mode:
            sat_tc_type = st.selectbox("SAT Test Thermocouple (NIST ITS-90)", list(nist.TC_SPECS.keys()), index=0)
            tc_meta = nist.TC_SPECS[sat_tc_type]
            cjc_temp_c = st.number_input("Cold-Junction / Terminal Temp (°C)", 0.0, 60.0, 25.0, 0.5)
            if setpoint_c > tc_meta["t_max"]:
                st.warning(f"{sat_tc_type} covers 0–{tc_meta['t_max']:.2f} °C. Use Type K or N above 1064 °C.")
            target_t_clamped = min(setpoint_c - 0.3, tc_meta["t_max"] - 1.0)
            default_mv = round(nist.temp_to_emf_mv(target_t_clamped, sat_tc_type) - nist.temp_to_emf_mv(cjc_temp_c, sat_tc_type), 3)
            measured_mv = st.number_input(
                f"Measured TC Voltage (mV, CJC {cjc_temp_c:.1f} °C)", -2.0, 60.0, float(default_mv), 0.050, format="%.3f",
                key=f"mv_{preset_name}_{sat_tc_type}_{cjc_temp_c}",
            )
            test_reading, e_cjc, e_total = nist.cjc_mv_to_temp_c(measured_mv, cjc_temp_c, sat_tc_type)
            seebeck = nist.seebeck_uv_per_c(test_reading, sat_tc_type)
            st.info(
                f"**NIST ITS-90 ({sat_tc_type}):** `{measured_mv:.3f} mV` + CJC `{e_cjc:.3f} mV` = **`{e_total:.3f} mV`** -> **`{test_reading:.2f} °C`** (`{pro.c_to_f(test_reading):.1f} °F`)  |  "
                f"**Seebeck:** `{seebeck:.2f} μV/°C` (`50 μV` drift = `±{50.0/max(seebeck,0.1):.2f} °C`)"
            )
        else:
            test_reading = st.number_input("Field Test Instrument Raw Reading (°C)", value=round(setpoint_c - 0.3, 1), step=0.1, key=f"test_{preset_name}")

        inst_cert_val = st.number_input("Field Test Instrument (FTI) Cert Value (°C)", value=0.2, step=0.1, help="AMS 2750H Table 6 requires FTI accuracy within ±0.6 °C or ±0.1%.")
        inst_cf = eng.cert_value_to_cf(inst_cert_val, sat_cert_mode)
        fti_chk = pro.check_fti_accuracy(inst_cert_val, test_reading)
        if not fti_chk["fti_pass"]:
            st.error(f"**FTI ACCURACY VIOLATION (AMS 2750H Table 6):** Field calibrator error (±{fti_chk['fti_err_c']:.2f} °C) exceeds ±{fti_chk['fti_limit_c']:.2f} °C limit.")

    with s2:
        st.markdown("**Test TC 3-Point Calibration Certificate (Max Gap <= 140 °C)**")
        cp1, cp2, cp3 = preset["cal_pts"]
        cc1, cc2 = st.columns(2)
        with cc1:
            p1_t = st.number_input("Cal Pt 1 Temp (°C)", value=float(cp1), step=10.0, key=f"p1t_{preset_name}")
            p2_t = st.number_input("Cal Pt 2 Temp (°C)", value=float(cp2), step=10.0, key=f"p2t_{preset_name}")
            p3_t = st.number_input("Cal Pt 3 Temp (°C)", value=float(cp3), step=10.0, key=f"p3t_{preset_name}")
        with cc2:
            p1_val = st.number_input("Cal Pt 1 Val (°C)", value=-0.3, step=0.1)
            p2_val = st.number_input("Cal Pt 2 Val (°C)", value=0.1, step=0.1)
            p3_val = st.number_input("Cal Pt 3 Val (°C)", value=0.4, step=0.1)

    green_rot_sat = pro.check_type_k_green_rot(sat_tc_type, setpoint_c, is_vacuum=("Ti-" in preset_name or "Ni-" in preset_name))
    if green_rot_sat:
        st.warning(green_rot_sat)

    tc_cf, extrap_err, spacing_err, max_gap = eng.interpolate_cf(test_reading, [(p1_t, p1_val), (p2_t, p2_val), (p3_t, p3_val)], cert_mode=sat_cert_mode)
    sat_status_label, sat_diff_str, sat_diff_val, allowed_sat = "N/A", "N/A", 0.0, 2.0

    if spacing_err:
        st.warning(f"**AMS 2750H CAL GAP ALERT:** Max gap is **{max_gap:.0f} °C** (exceeds **140 °C / 250 °F** limit).")

    if extrap_err:
        sat_status_label, sat_diff_str = "FAIL (Extrapolation)", "Blocked"
        st.error("AUDIT VIOLATION: Test temperature lies outside the TC calibration range! Extrapolation is prohibited.")
    else:
        corr_test_temp = test_reading + tc_cf + inst_cf
        sat_diff_val = ctrl_reading - corr_test_temp
        sat_diff_str = f"{sat_diff_val:+.2f} C"
        if spec["sat_abs_c"] is None:
            sat_status_label = "N/A (Class 6)"
            st.warning("Class 6 furnace selected — SAT is not required under AMS 2750H.")
        else:
            allowed_sat = max(spec["sat_abs_c"], abs(corr_test_temp) * spec["sat_pct"])
            passed = (abs(sat_diff_val) <= allowed_sat) and (not spacing_err) and fti_chk["fti_pass"]
            sat_status_label = "PASS" if passed else ("FAIL (FTI)" if not fti_chk["fti_pass"] else ("FAIL (Cal Gap)" if spacing_err else "FAIL"))
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Applied TC CF", f"{tc_cf:+.2f} °C", delta=f"Inst CF: {inst_cf:+.2f} °C")
            r2.metric("Corrected Test Temp", f"{corr_test_temp:.2f} °C", delta=f"{pro.c_to_f(corr_test_temp):.1f} °F")
            r3.metric("SAT Difference", f"{sat_diff_val:+.2f} °C", delta=f"Limit: ±{allowed_sat:.2f} °C")
            r4.metric("FTI Table 6 Check", "PASS" if fti_chk["fti_pass"] else "FAIL", delta=f"<= ±{fti_chk['fti_limit_c']:.2f} °C")
            if passed:
                st.success(f"SAT PASSED for {f_class} (|{sat_diff_val:.2f}| <= {allowed_sat:.2f} °C).")
            else:
                st.error(f"SAT FAILED ({sat_status_label}). Quarantine affected work orders in Tab 6.")

    with st.expander("NIST ITS-90 Reference Explorer — Type K vs. N vs. S Curves"):
        t_grid = np.linspace(0.0, 1050.0, 106)
        fig_nist = go.Figure()
        for label in nist.TC_SPECS.keys():
            fig_nist.add_trace(go.Scatter(x=t_grid, y=[nist.temp_to_emf_mv(t, label) for t in t_grid], mode="lines", name=label))
        if setpoint_c <= 1050.0:
            fig_nist.add_vline(x=setpoint_c, line_dash="dot", line_color="orange", annotation_text=f"SP ({setpoint_c:.0f}°C)")
        fig_nist.update_layout(title="NIST Monograph 175 (ITS-90) EMF Curves", xaxis_title="Temp (°C)", yaxis_title="EMF (mV)", height=310)
        st.plotly_chart(fig_nist, width="stretch", config=pro.PLOT_CONFIG)

    st.divider()
    st.subheader("Probabilistic SAT Drift Monitor (95% Prediction Band & Breach Risk)")
    if spec["sat_abs_c"] is None:
        st.info("Select Furnace Class 1–5 to run SAT SPC forecasting.")
    else:
        spc_mode = st.radio("Historical SAT Log", ["Gradual Drift Warning (Predictive Catch)", "Stable Control Sensor"], horizontal=True)
        default_diffs = [0.1, -0.2, 0.3, 0.0, 0.2, -0.1] if spc_mode == "Stable Control Sensor" else [round(allowed_sat * f, 2) for f in (0.12, 0.25, 0.38, 0.55, 0.68, 0.84)]
        edited_spc = st.data_editor(pd.DataFrame({"Test_No": [1, 2, 3, 4, 5, 6], "SAT_Diff_C": default_diffs}), num_rows="dynamic", width="stretch", key=f"spc_{spc_mode}_{f_class}")
        clean_spc = edited_spc.dropna()
        if len(clean_spc) >= 3:
            x_vals = clean_spc["Test_No"].to_numpy(dtype=float)
            y_vals = clean_spc["SAT_Diff_C"].to_numpy(dtype=float)
            fc = pro.forecast_sat_spc(x_vals, y_vals, allowed_sat, horizon=2)
            warn_lim = 0.75 * allowed_sat

            sp1, sp2, sp3 = st.columns(3)
            sp1.metric("Drift Slope", f"{fc['slope']:+.2f} °C / test")
            sp2.metric("Next-Cycle Forecast", f"{fc['next_pred']:+.2f} °C", delta=f"±{fc['next_se']:.2f} °C (1σ)")
            sp3.metric("Next-Cycle Breach Risk", f"{fc['breach_prob_pct']:.1f}%", delta="Prob. of exceeding AMS limit")

            fig_spc = go.Figure()
            fig_spc.add_trace(go.Scatter(x=fc["future_x"], y=fc["upper_95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig_spc.add_trace(go.Scatter(x=fc["future_x"], y=fc["lower_95"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(255, 165, 0, 0.18)", name="95% Prediction Band"))
            fig_spc.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="lines+markers", name="Measured SAT Diff (°C)", marker=dict(size=9)))
            fig_spc.add_trace(go.Scatter(x=fc["future_x"], y=fc["pred_y"], mode="lines", name="OLS Drift Forecast", line=dict(dash="dot", color="orange", width=2.5)))
            fig_spc.add_hline(y=allowed_sat, line_color="red", line_dash="dash", annotation_text="Upper Limit")
            fig_spc.add_hline(y=-allowed_sat, line_color="red", line_dash="dash", annotation_text="Lower Limit")
            fig_spc.add_hline(y=warn_lim, line_color="gold", line_dash="dot", annotation_text="75% Warning")
            fig_spc.add_hline(y=-warn_lim, line_color="gold", line_dash="dot")
            fig_spc.update_layout(title=f"Control TC Drift Forecast with 95% Prediction Interval ({f_class})", xaxis_title="SAT #", yaxis_title="SAT Diff (°C)", height=340)
            st.plotly_chart(fig_spc, width="stretch", config=pro.PLOT_CONFIG)

            if fc["breach_prob_pct"] >= 25.0 or abs(float(y_vals[-1])) >= warn_lim:
                st.warning(f"**PROACTIVE REPLACEMENT ADVISED:** **{fc['breach_prob_pct']:.1f}%** probability of breaching ±{allowed_sat:.2f} °C on the next SAT cycle.")
            else:
                st.success(f"**STATISTICALLY STABLE:** Next-cycle breach probability is only **{fc['breach_prob_pct']:.1f}%**.")

# --- TAB 3: TUS, GRAPHTEC GL840, INTEGRITY SCAN, CP/CPK, ML FAULTS & 3D SLICES ---
with tab3:
    st.caption("Audit multi-channel TUS logs (simulated, raw mV, or GRAPHTEC GL840), compute Cp/Cpk capability, optimize offsets, and slice the 3D thermal field.")
    local_gl840 = mld.find_local_data_file("220104-140954_Converted.csv")
    col_ctrl, col_upload = st.columns([2, 1])
    with col_ctrl:
        scenario_options = [
            "Healthy Aerospace Run",
            "Door-Seal Cold Leak (Front Zone)",
            "Asymmetric Warm Furnace (Fixable via TUS Offset)",
            "Broken Center TC5 (Open-Circuit Failure)",
            "Two Adjacent Failed Sensors (TC1 & TC2)",
            "Borderline Cal-Flip (Raw PASS -> Corrected FAIL)",
            "Late Start Log Violation (<55°C Below SP)",
            "Sampling Interval Violation (4-min Log)",
            "Ramp Overshoot Violation",
            "Thermocouple #4 Drift",
        ]
        if local_gl840 is not None:
            scenario_options.insert(1, "Real Hardware Log: GRAPHTEC GL840 (14-CH Local CSV)")
        fault_mode = st.selectbox("Choose Shop-Floor Scenario or Local Hardware Log", scenario_options)
    with col_upload:
        uploaded = st.file_uploader("Or Upload Any TUS CSV (°C, Raw mV, or GRAPHTEC GL840)", type=["csv"])
        csv_is_mv = st.checkbox("Convert uploaded CSV from raw mV (NIST ITS-90)", value=False)

    tus_mv_tc, tus_mv_cjc = list(nist.TC_SPECS.keys())[0], 25.0
    if csv_is_mv:
        mv_c1, mv_c2 = st.columns(2)
        with mv_c1:
            tus_mv_tc = st.selectbox("TUS Spool TC Type", list(nist.TC_SPECS.keys()), index=0, key="tus_mv_tc")
        with mv_c2:
            tus_mv_cjc = st.number_input("Logger CJC Temp (°C)", 0.0, 60.0, 25.0, 0.5, key="tus_mv_cjc")

    gl_meta = None
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if mld.is_graphtec_gl840(raw_bytes):
            df_raw, gl_meta = mld.parse_graphtec_gl840(raw_bytes)
            if df_raw is None:
                st.error("**GRAPHTEC Parser Shield:** Could not locate channel data block. Falling back to selected scenario.")
                gl_meta = None
                df_raw = eng.simulate_tus_run(setpoint_c, spec["tus_tol_c"], fault_mode)
        else:
            df_mapped, upload_err = pro.clean_and_map_tus_csv(raw_bytes)
            if upload_err:
                st.error(f"**CSV Upload Shield:** {upload_err} Falling back to selected scenario.")
                df_raw = eng.simulate_tus_run(setpoint_c, spec["tus_tol_c"], fault_mode)
            elif csv_is_mv:
                df_raw = nist.convert_mv_df_to_temp(df_mapped, tus_mv_tc, cjc_temp_c=tus_mv_cjc)
                st.success(f"Converted raw mV CSV to ITS-90 °C ({tus_mv_tc}, CJC {tus_mv_cjc:.1f} °C).")
            else:
                df_raw = df_mapped
    elif fault_mode.startswith("Real Hardware Log: GRAPHTEC GL840") and local_gl840 is not None:
        df_raw, gl_meta = mld.parse_graphtec_gl840(local_gl840.read_bytes())
    else:
        df_raw = eng.simulate_tus_run(setpoint_c, spec["tus_tol_c"], fault_mode)

    if gl_meta is not None:
        st.info(
            f"**GRAPHTEC Auto-Parser:** `{gl_meta['vendor']} {gl_meta['model']}` · `{gl_meta['tc_type']}` · "
            f"`{gl_meta['channels']} CH` · Sampling `{gl_meta['sampling']}` (`{gl_meta['dt_min']:.1f} min`) · "
            f"Range `{gl_meta['temp_min_c']:.2f}–{gl_meta['temp_max_c']:.2f} °C`."
        )

    csv_integ = pro.audit_csv_integrity(df_raw)
    if not csv_integ["integrity_pass"]:
        st.warning(
            f"**DATA-LOG INTEGRITY ALERT:** Found {csv_integ['nan_count']} NaN packet(s), "
            f"{csv_integ['duplicate_timestamps']} duplicate timestamp(s), monotonic={not csv_integ['non_monotonic_time']}."
        )

    with st.expander("Step A: Calibration Pipeline (Dual-End Wire Roll & Data Logger)", expanded=False):
        cal_c1, cal_c2, cal_c3, cal_c4 = st.columns(4)
        with cal_c1:
            tus_cert_mode = st.selectbox("Wire Cert Format", ["Correction Factor (Add)", "Deviation / Error (Subtract)"], index=0)
        with cal_c2:
            lead_end_val = st.number_input("Roll Lead-End Val (°C)", value=0.9, step=0.1)
        with cal_c3:
            trail_end_val = st.number_input("Roll Trail-End Val (°C)", value=0.7, step=0.1)
        with cal_c4:
            logger_raw_val = st.number_input("TUS Data-Logger Val (°C)", value=0.3, step=0.1)

        roll_avg_cf = eng.compute_roll_avg_cf(lead_end_val, trail_end_val, tus_cert_mode)
        logger_cf = eng.cert_value_to_cf(logger_raw_val, tus_cert_mode)
        total_default_cf = round(roll_avg_cf + logger_cf, 3)
        st.caption(f"**Roll Avg CF:** `{roll_avg_cf:+.2f} °C` + **Logger CF:** `{logger_cf:+.2f} °C` = **Net Shift:** `{total_default_cf:+.2f} °C`")

        use_individual_cfs = st.checkbox("Override per-TC wire correction factors")
        current_tc_cols = [c for c in df_raw.columns if c != "Time_min"]
        if use_individual_cfs:
            edited_cf_df = st.data_editor(pd.DataFrame({"Thermocouple": current_tc_cols, "Wire_CF_C": [roll_avg_cf] * len(current_tc_cols)}), width="stretch", hide_index=True)
            tc_cf_map = dict(zip(edited_cf_df["Thermocouple"], edited_cf_df["Wire_CF_C"]))
            roll_cf_summary = f"Custom Per-TC Wire CFs + Logger {logger_cf:+.2f} C"
        else:
            tc_cf_map = {name: roll_avg_cf for name in current_tc_cols}
            roll_cf_summary = f"Roll Avg {roll_avg_cf:+.2f} C + Logger {logger_cf:+.2f} C (Net {total_default_cf:+.2f} C)"

    df_corr = eng.apply_tus_corrections(df_raw, tc_cf_map, logger_cf)
    auto_failed = eng.detect_failed_sensors(df_corr, setpoint_c) if gl_meta is None else []
    all_tc_cols = [c for c in df_corr.columns if c != "Time_min"]

    with st.expander("Step B: Failed TUS Sensor Detector & 3D Adjacency Validator (AMS 2750H)", expanded=(len(auto_failed) > 0)):
        fs1, fs2 = st.columns([2, 1])
        with fs1:
            failed_tcs = st.multiselect("Detected / Declared Failed TUS Sensors", options=all_tc_cols, default=auto_failed, key=f"failed_tcs_{fault_mode}_{preset_name}_{len(all_tc_cols)}")
        with fs2:
            survey_total_tcs = st.number_input("Total Survey Sensors Installed", 3, 50, len(all_tc_cols), 1)
        assignable_cause = st.text_input(
            "Assignable Cause (Required for any failed TC)",
            value="Open-circuit weld bead failure at hot junction due to high-temp thermal shock" if len(failed_tcs) > 0 else "",
            key=f"cause_{fault_mode}_{preset_name}_{len(all_tc_cols)}",
        )
        sensor_audit = eng.audit_failed_sensors(failed_tcs, int(survey_total_tcs), setpoint_c, assignable_cause)
        if sensor_audit["n_failed"] == 0:
            st.success(f"**ALL {survey_total_tcs} SENSORS HEALTHY** (Max allowed at {setpoint_c:.0f} °C / {pro.c_to_f(setpoint_c):.0f} °F: **{sensor_audit['max_allowed']}**).")
        elif sensor_audit["sensor_audit_pass"]:
            st.warning(f"**FAILED SENSOR ACCEPTED:** {sensor_audit['n_failed']} non-corner TC excluded.")
        else:
            st.error("**FAILED SENSOR VIOLATION:**\n- " + "\n- ".join(sensor_audit["reasons"]))

    res_raw = eng.analyze_tus(df_raw, setpoint_c, spec["tus_tol_c"], min_tcs=min_tcs, failed_tcs=failed_tcs, sensor_audit=sensor_audit)
    res = eng.analyze_tus(df_corr, setpoint_c, spec["tus_tol_c"], min_tcs=min_tcs, failed_tcs=failed_tcs, sensor_audit=sensor_audit)
    dl = res["datalog"]
    active_cols_now = [c for c in all_tc_cols if c not in set(failed_tcs)]
    cap = pro.compute_cp_cpk(df_corr, active_cols_now, setpoint_c, spec["tus_tol_c"])

    with st.expander("Step C: TUS Modification Offset Optimizer (§3.2.6.1.2 & §3.5.15.2.1)", expanded=(not res["thermal_pass"] and gl_meta is None)):
        of1, of2 = st.columns([1, 2])
        with of1:
            existing_offset = st.number_input("Existing Control/SAT Offset (°C)", -20.0, 20.0, 0.0, 0.5)
        offset_opt = eng.optimize_tus_offset(df_corr, setpoint_c, spec["tus_tol_c"], existing_offset, inst_type, failed_tcs)
        if offset_opt.get("valid"):
            with of2:
                preview_offset = st.checkbox(f"Preview Re-Centering ({offset_opt['recommended_offset']:+.2f} °C) on Charts", value=False)
            oc1, oc2, oc3, oc4 = st.columns(4)
            oc1.metric("Steady Spread", f"{offset_opt['spread']:.1f} °C", delta=f"Max Band: {offset_opt['max_band']:.1f} °C")
            oc2.metric("Rec. Offset", f"{offset_opt['recommended_offset']:+.2f} °C", delta=f"Ideal: {offset_opt['ideal_offset']:+.2f} °C")
            oc3.metric("Cumulative Offset", f"{offset_opt['recommended_cum_offset']:+.2f} °C", delta=f"Cap: ±{spec['tus_tol_c']:.1f} °C")
            oc4.metric("Proj. Max Dev", f"±{offset_opt['proj_max_dev']:.2f} °C", delta=f"½-Tol: ±{offset_opt['half_tol']:.1f} °C")
            if not offset_opt["spread_ok"] or not offset_opt["legal_fixes_tus"]:
                st.error(f"**{offset_opt['verdict']}** — mechanical/thermal repair required.")
            else:
                st.success(f"**{offset_opt['verdict']}:** Centers zone to **{offset_opt['proj_min']:.1f}–{offset_opt['proj_max']:.1f} °C**.")
        else:
            preview_offset = False

    with st.expander("Step D: Explainable ML Root-Cause Fault Diagnosis (RandomForest — Advisory Only)", expanded=(not res["thermal_pass"] and gl_meta is None)):
        if not mld.SKLEARN_AVAILABLE:
            st.info("Install `scikit-learn` to enable ML fault diagnosis.")
        else:
            rf_bundle = get_tus_rf_bundle()
            diag = mld.diagnose_tus_fault(rf_bundle, df_corr, setpoint_c, spec["tus_tol_c"])
            mc1, mc2, mc3 = st.columns([2, 1, 1])
            mc1.metric("ML Predicted Root Cause", diag["predicted_fault"])
            mc2.metric("Confidence", f"{diag['confidence_pct']:.1f}%")
            mc3.metric("RF Holdout Acc.", f"{rf_bundle['holdout_acc']*100:.1f}%")
            st.info(f"**Action:** {diag['recommended_action']}")
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.dataframe(diag["prob_df"], width="stretch", hide_index=True)
            with pcol2:
                st.dataframe(diag["feat_df"], width="stretch", hide_index=True)

    if res_raw["thermal_pass"] != res["thermal_pass"]:
        st.error(f"**CALIBRATION FLIP DETECTED!** Raw={'PASS' if res_raw['thermal_pass'] else 'FAIL'} -> Corrected={'PASS' if res['thermal_pass'] else 'FAIL'}.")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("TUS Verdict", "PASS" if res["overall_pass"] else "FAIL", delta=f"Sensors: {'OK' if res['sensor_ok'] else 'FAIL'}")
    k2.metric("Thermal Cpk", f"{cap['cpk']:.2f}", delta=f"Cp={cap['cp']:.2f} ({cap['grade'].split(' ')[0]})")
    k3.metric("Continuous Soak", f"{res['soak_duration_min']:.0f} min", delta="Min 30 min")
    k4.metric("Overshoot", "PASS" if not res["overshoot_viol"] else "FAIL", delta=f"Peak {res['max_temp']:.1f}°C")
    k5.metric("Log Start", "PASS" if dl["start_temp_pass"] else "FAIL", delta=f"{dl['start_max_temp']:.0f}<={dl['start_limit_c']:.0f}°C")
    k6.metric("Log Interval", "PASS" if dl["interval_pass"] else "FAIL", delta=f"dt={dl['max_dt']:.1f}m (<=2)")

    hot_spot, cold_spot = res["hot_tc"], res["cold_tc"]
    if not dl["start_temp_pass"]:
        st.error(f"**LATE LOG START:** Started at **{dl['start_max_temp']:.1f} °C** (must be <= **{dl['start_limit_c']:.1f} °C**).")
    if not dl["interval_pass"]:
        st.error(f"**SLOW SAMPLING:** Max step **{dl['max_dt']:.1f} min** exceeds **2.0 min** max.")
    if res["overall_pass"]:
        st.success(f"**COMPLIANT ({preset_name}):** Held `{low_win:.1f}–{high_win:.1f} °C` for `{res['soak_duration_min']:.0f} min` · Thermal Capability `Cpk = {cap['cpk']:.2f}`.")
    else:
        if res["overshoot_viol"]:
            st.error(f"**OVER-TEMP RISK (Peak {res['max_temp']:.1f} °C > {high_win:.1f} °C):** {preset['over_temp_risk']}")
        if res["undertemp_viol"]:
            st.warning(f"**UNDER-TEMP RISK (Min {res['min_temp_eval']:.1f} °C < {low_win:.1f} °C):** {preset['under_temp_risk']}")

    view_mode = st.radio("Plot Dataset", ["Corrected Temperatures (AMS 2750H Governing)", "Raw Uncorrected Readings"], horizontal=True)
    if preview_offset and offset_opt.get("valid"):
        df_plot = eng.apply_preview_offset(df_corr, offset_opt["recommended_offset"], failed_tcs=failed_tcs)
        plot_title = f"OFFSET PREVIEW ({offset_opt['recommended_offset']:+.2f} °C Shift — Re-TUS Required)"
    else:
        df_plot = df_corr if "Corrected" in view_mode else df_raw
        plot_title = f"TUS Time-Temperature Profile ({view_mode} — {f_class})"

    fig_line = go.Figure()
    failed_set = set(failed_tcs)
    for col in [c for c in df_plot.columns if c != "Time_min"]:
        if col in failed_set:
            fig_line.add_trace(go.Scatter(x=df_plot["Time_min"], y=df_plot[col], mode="lines", name=f"{col} [FAILED]", line=dict(dash="dot", color="gray", width=1.5)))
        else:
            fig_line.add_trace(go.Scatter(x=df_plot["Time_min"], y=df_plot[col], mode="lines", name=col))
    if gl_meta is None:
        fig_line.add_hline(y=high_win, line_dash="dash", line_color="red", annotation_text="Upper Limit")
        fig_line.add_hline(y=low_win, line_dash="dash", line_color="blue", annotation_text="Lower Limit")
        fig_line.add_hline(y=dl["start_limit_c"], line_dash="dot", line_color="gray", annotation_text="Max Log Start")
    fig_line.update_layout(title=plot_title, xaxis_title="Time (min)", yaxis_title="Temperature (°C)", height=370)
    st.plotly_chart(fig_line, width="stretch", config=pro.PLOT_CONFIG)

    st.markdown("#### 3D Furnace Work-Zone Wireframe, Directional Gradients & Thermal Slices")
    sl1, sl2, sl3 = st.columns([2, 2, 1])
    with sl1:
        slice_axis = st.selectbox("Thermal Slice Plane", ["Horizontal (Z-Height)", "Front-to-Rear (Y-Depth)", "Left-to-Right (X-Width)", "Wireframe & Sensors Only"], index=0)
    with sl2:
        slice_frac = st.slider("Slice Position (0% -> 100%)", 0.05, 0.95, 0.50, 0.05)
    with sl3:
        show_load_rack = st.checkbox("Show Load Rack", value=True)

    active_means = eng.analyze_tus(df_plot, setpoint_c, spec["tus_tol_c"], min_tcs=min_tcs, failed_tcs=failed_tcs)["tc_means"] if preview_offset else res["tc_means"]
    if any(k in active_means for k in eng.TC_LOCATIONS):
        mapped_means, ref_center_t = active_means, setpoint_c
    else:
        std_keys = list(eng.TC_LOCATIONS.keys())
        mapped_means = pd.Series({std_keys[i]: val for i, (_, val) in enumerate(list(active_means.items())[:len(std_keys)])})
        ref_center_t = float(mapped_means.mean()) if len(mapped_means) > 0 else setpoint_c

    grads = pro.compute_3d_gradients(mapped_means)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("ΔT_X (Left -> Right)", f"{grads['dx']:+.2f} °C")
    g2.metric("ΔT_Y (Front -> Rear)", f"{grads['dy']:+.2f} °C", delta="Door Seal Indicator")
    g3.metric("ΔT_Z (Bottom -> Top)", f"{grads['dz']:+.2f} °C", delta="Stratification")
    g4.metric("Dominant Gradient Axis", grads["dominant_axis"], delta=f"|ΔT| = {grads['dominant_mag']:.2f} °C")

    xs, ys, zs, devs, labels, texts = [], [], [], [], [], []
    fxs, fys, fzs, flabels, ftexts = [], [], [], [], []
    for name, (x, y, z) in eng.TC_LOCATIONS.items():
        if name in failed_set:
            fxs.append(x * L); fys.append(y * W); fzs.append(z * H)
            flabels.append(f"{name}<br>FAILED"); ftexts.append(f"{name.split(' ')[0]} [X]")
        elif name in mapped_means:
            xs.append(x * L); ys.append(y * W); zs.append(z * H)
            dev = float(mapped_means[name]) - ref_center_t
            devs.append(dev)
            tag = " [HOT]" if name == hot_spot else (" [COLD]" if name == cold_spot else "")
            labels.append(f"{name}{tag}<br>Mean: {mapped_means[name]:.1f}°C ({dev:+.1f}°C)")
            texts.append(f"{name.split(' ')[0]}{tag}")

    fig_3d = go.Figure()
    wx, wy, wz = eng.box_wireframe_coords(0.0, L, 0.0, W, 0.0, H)
    fig_3d.add_trace(go.Scatter3d(x=wx, y=wy, z=wz, mode="lines", name="Work Zone", line=dict(color="rgba(220,220,235,0.65)", width=3), hoverinfo="skip"))
    fig_3d.add_trace(go.Scatter3d(x=[L * 0.5], y=[0.0], z=[H * 0.5], mode="text", text=["[ FRONT DOOR ]"], textfont=dict(color="orange", size=12), showlegend=False, hoverinfo="skip"))
    if show_load_rack:
        rx, ry, rz = eng.box_wireframe_coords(0.18 * L, 0.82 * L, 0.18 * W, 0.82 * W, 0.18 * H, 0.82 * H)
        fig_3d.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", name="Load Rack", line=dict(color="rgba(0,210,255,0.7)", width=2, dash="dash"), hoverinfo="skip"))
    if slice_axis != "Wireframe & Sensors Only" and len(mapped_means) > 0:
        SX, SY, SZ, SVAL = eng.compute_idw_thermal_slice(mapped_means, ref_center_t, L, W, H, slice_axis, slice_frac)
        if SX is not None:
            fig_3d.add_trace(go.Surface(x=SX, y=SY, z=SZ, surfacecolor=SVAL, colorscale="RdBu_r", cmin=-spec["tus_tol_c"], cmax=spec["tus_tol_c"], opacity=0.68, showscale=False, name="Thermal Slice"))
    fig_3d.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="markers+text", name="Active TCs",
        marker=dict(size=10, color=devs, colorscale="RdBu_r", cmin=-spec["tus_tol_c"], cmax=spec["tus_tol_c"], line=dict(color="white", width=1.5), colorbar=dict(title="ΔT (°C)", x=1.02)),
        text=texts, textposition="top center", hovertext=labels, hoverinfo="text",
    ))
    if fxs:
        fig_3d.add_trace(go.Scatter3d(x=fxs, y=fys, z=fzs, mode="markers+text", name="Failed TCs", marker=dict(size=12, color="black", symbol="x", line=dict(color="red", width=2)), text=ftexts, hovertext=flabels, hoverinfo="text"))
    fig_3d.update_layout(title="3D Furnace Thermal Map", scene=dict(xaxis=dict(title="X (m)"), yaxis=dict(title="Y: Front->Rear (m)"), zaxis=dict(title="Z (m)"), aspectmode="data"), height=480, margin=dict(l=0, r=0, b=0, t=38))
    st.plotly_chart(fig_3d, width="stretch", config=pro.PLOT_CONFIG)

    df_mv_export = nist.convert_temp_df_to_mv(df_raw.iloc[:150], tus_mv_tc, cjc_temp_c=tus_mv_cjc)
    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        st.download_button("Export Raw TUS (°C CSV)", df_raw.to_csv(index=False), file_name="raw_tus_log_C.csv", mime="text/csv", width="stretch")
    with exp2:
        st.download_button("Export Raw TUS (NIST mV CSV)", df_mv_export.to_csv(index=False), file_name="raw_tus_log_mV_NIST.csv", mime="text/csv", width="stretch")
    with exp3:
        st.download_button("Export Corrected TUS (°C CSV)", df_corr.to_csv(index=False), file_name="corrected_tus_log.csv", mime="text/csv", width="stretch")

# --- TAB 4: THERMOCOUPLE REUSE & LIFECYCLE AUDITOR ---
with tab4:
    st.caption("Enforce AMS 2750H base-metal vs. noble-metal expendable sensor cycle limits, calendar lockouts, and green-rot oxidation checks.")
    tc1, tc2 = st.columns(2)
    with tc1:
        tc_family = st.selectbox("Thermocouple Alloy Family", ["Base Metal — Type K / E / M / T", "Base Metal — Type N / J", "Noble Metal — Type R / S / B"])
        tc_peak_temp = st.number_input("Highest Exposure Temp Seen (°C)", 50.0, 1400.0, float(setpoint_c), 10.0, key=f"tc_temp_{preset_name}")
    with tc2:
        uses_logged = st.number_input("Heat Cycles / Uses Logged", 0, 50, 3, 1)
        days_since = st.number_input("Days Since First Use", 0, 365, 45, 5)

    tc_res = eng.evaluate_tc_reuse(tc_family, tc_peak_temp, int(uses_logged), int(days_since))
    green_rot_tc = pro.check_type_k_green_rot(tc_family, tc_peak_temp, is_vacuum=("Ti-" in preset_name or "Ni-" in preset_name))
    if green_rot_tc:
        st.warning(green_rot_tc)

    u1, u2, u3 = st.columns(3)
    u1.metric("Compliance Status", tc_res["status"])
    u2.metric("Remaining Uses", "Unlimited (Time-Bound)" if tc_res["max_uses"] is None else f"{tc_res['uses_left']} / {tc_res['max_uses']}")
    u3.metric("Remaining Calendar Life", f"{tc_res['days_left']} / {tc_res['max_days']} days")
    if tc_res["status"] == "RETIRE / LOCKOUT":
        st.error(f"**SENSOR LOCKOUT:** Exceeded AMS 2750 limit for {tc_peak_temp:.0f} °C ({pro.c_to_f(tc_peak_temp):.0f} °F). Scrap immediately!")
    elif tc_res["status"] == "REPLACE SOON":
        st.warning("**APPROACHING END OF LIFE:** Stage a calibrated replacement roll.")
    else:
        st.success(f"**APPROVED FOR USE:** Within AMS 2750 limits for {tc_peak_temp:.0f} °C.")
    st.info(f"**Calibration Rule:** {tc_res['recal_note']}")

# --- TAB 5: MULTI-FURNACE FLEET SCHEDULER ---
with tab5:
    st.caption("Track shop-floor SAT & TUS due dates across 5 furnaces; toggle Major_Repair or FAIL to test automatic AMS 2750H Initial Interval resets.")
    ref_today = st.date_input("Audit Reference Date", value=date.today(), key="fleet_ref_date")
    edited_fleet = st.data_editor(
        eng.default_fleet_df(ref_date=ref_today), num_rows="dynamic", width="stretch",
        column_config={
            "Class": st.column_config.SelectboxColumn("Class", options=list(eng.FURNACE_CLASSES.keys())),
            "Inst_Type": st.column_config.SelectboxColumn("Inst_Type", options=list(eng.INSTRUMENTATION_TYPES.keys())),
            "Last_TUS_Result": st.column_config.SelectboxColumn("Last_TUS_Result", options=["PASS", "FAIL"]),
            "Last_SAT_Result": st.column_config.SelectboxColumn("Last_SAT_Result", options=["PASS", "FAIL"]),
            "Last_TUS_Date": st.column_config.DateColumn("Last_TUS_Date"),
            "Last_SAT_Date": st.column_config.DateColumn("Last_SAT_Date"),
            "Major_Repair": st.column_config.CheckboxColumn("Major_Repair"),
        },
        key="fleet_editor",
    )
    fleet_eval = eng.evaluate_fleet(edited_fleet, ref_date=ref_today)
    fl1, fl2, fl3, fl4 = st.columns(4)
    fl1.metric("Production Ready", f"{int((fleet_eval['Status']=='PRODUCTION READY').sum())} / {len(fleet_eval)}")
    fl2.metric("Due <= 7 Days", f"{int((fleet_eval['Status']=='DUE SOON (<=7d)').sum())}")
    fl3.metric("Locked Out / Quarantine", f"{int(fleet_eval['Status'].str.contains('LOCKOUT|QUARANTINE').sum())}")
    fl4.metric("Extended Interval", f"{int(fleet_eval['TUS_Interval'].str.startswith('Extended').sum())}")
    st.dataframe(fleet_eval, width="stretch", hide_index=True)

    fig_fleet = go.Figure()
    tus_colors = ["#d62728" if d < 0 else ("#f0ad4e" if d <= 7 else "#2ca02c") for d in fleet_eval["TUS_Days_Left"]]
    fig_fleet.add_trace(go.Bar(y=fleet_eval["Furnace_ID"], x=fleet_eval["TUS_Days_Left"], name="Days to TUS", orientation="h", marker_color=tus_colors, text=[f"{d} d" for d in fleet_eval["TUS_Days_Left"]], textposition="outside"))
    fig_fleet.add_trace(go.Bar(y=fleet_eval["Furnace_ID"], x=[0 if pd.isna(v) else v for v in fleet_eval["SAT_Days_Left"]], name="Days to SAT", orientation="h", marker_color="#1f77b4", text=["N/A" if pd.isna(v) else f"{int(v)} d" for v in fleet_eval["SAT_Days_Left"]], textposition="outside"))
    fig_fleet.add_vline(x=0, line_color="red", line_dash="dash", annotation_text="Overdue")
    fig_fleet.add_vline(x=7, line_color="orange", line_dash="dot", annotation_text="7d Alert")
    fig_fleet.update_layout(title="Shop-Floor Compliance Runway", xaxis_title="Days Remaining", barmode="group", height=350)
    st.plotly_chart(fig_fleet, width="stretch", config=pro.PLOT_CONFIG)

# --- TAB 6: BACK-DATE LOT IMPACT & 8D NCR BUILDER ---
with tab6:
    st.caption("Quarantine and assign MRB dispositions to every batch processed since the last compliant test, then export a SHA-256 stamped 8D NCR PDF.")
    if res["overshoot_viol"]:
        default_err, default_trigger = round(res["max_temp"] - setpoint_c, 1), "TUS Over-Temperature Failure"
    elif res["undertemp_viol"]:
        default_err, default_trigger = round(res["min_temp_eval"] - setpoint_c, 1), "TUS Under-Temperature Failure"
    elif "FAIL" in sat_status_label:
        default_err, default_trigger = round(sat_diff_val, 1), "SAT Out-of-Tolerance Failure"
    else:
        default_err, default_trigger = round(spec["tus_tol_c"] + 2.4, 1), "Simulated TUS Over-Temperature Drift (+8.4 °C)"

    nc1, nc2, nc3, nc4 = st.columns(4)
    with nc1:
        ncr_id = st.text_input("NCR / QN Number", value="NCR-2026-084")
    with nc2:
        ncr_furnace = st.text_input("Affected Furnace Asset", value="HTF-04 (Inconel 718 Vacuum)")
    with nc3:
        last_pass_date = st.date_input("Last Passing SAT / TUS Date", value=date.today() - timedelta(days=14))
    with nc4:
        measured_err_c = st.number_input("Measured Error (°C)", -100.0, 100.0, float(default_err), 0.5, key=f"ncr_err_{preset_name}_{fault_mode}")

    tr1, tr2 = st.columns(2)
    with tr1:
        trigger_event = st.text_input("Non-Conformance Trigger", value=default_trigger, key=f"trig_{fault_mode}")
    with tr2:
        ams_clause = st.selectbox("Audit Clause", [
            "SAE AMS 2750H §3.5 (TUS Failure / Lot Impact)",
            "SAE AMS 2750H §3.4 (SAT Out-of-Tolerance)",
            "SAE AMS 2750H §3.2.6 (Offset Limit Exceeded)",
            "Nadcap AC7004 / AS9100D §8.7 (Nonconforming Output)",
        ])

    edited_lots = st.data_editor(
        eng.default_suspect_lots_df(preset_name, setpoint_c, spec["tus_tol_c"]),
        num_rows="dynamic", width="stretch",
        column_config={"Run_Date": st.column_config.DateColumn("Run_Date"), "Flight_Critical": st.column_config.CheckboxColumn("Flight_Critical")},
        key=f"lot_editor_{preset_name}",
    )
    assessed_df, lot_sum = eng.evaluate_backdate_lots(edited_lots, measured_err_c, preset["co2_per_kg"], last_pass_date)

    ls1, ls2, ls3, ls4 = st.columns(4)
    ls1.metric("Critical Scrap Review", f"{lot_sum['critical_count']} lot(s)")
    ls2.metric("Re-Heat Treat Holds", f"{lot_sum['reheat_count']} lot(s)")
    ls3.metric("Quarantined Value", f"${lot_sum['quarantined_value_usd']:,.0f}")
    ls4.metric("Carbon at Risk", f"{lot_sum['quarantined_co2_kg']:,.0f} kg CO₂e")
    st.dataframe(assessed_df, width="stretch", hide_index=True)

    rcca1, rcca2 = st.columns(2)
    with rcca1:
        d1_team = st.text_input("D1 — MRB / RCCA Team", value="Sri Vasista (Special Process Eng), Lead Metallurgist, QA Manager")
        d4_root_cause = st.text_area("D4 — 5-Why Root Cause", value="Control TC drifted beyond preventive threshold; front door seal wear increased zone gradient.", height=85)
    with rcca2:
        d5_pca = st.text_area("D5 — Permanent Corrective Action", value="Replace control TC & door gasket, re-tune PID ramp, and pass full qualifying SAT + 9-TC TUS.", height=65)
        d7_preventive = st.text_area("D7 — Systemic Prevention", value="Enforce SAT SPC 75% warning + ML virtual-sensor drift monitoring; reset asset to Initial Intervals.", height=65)

    ncr_sha = pro.compute_sha256_stamp([ncr_id, ncr_furnace, measured_err_c, assessed_df.to_csv(index=False)])
    ncr_pdf_bytes = eng.generate_8d_ncr_pdf(
        f"{ncr_id} [SHA256:{ncr_sha}]", ncr_furnace, f_class, inst_type, preset_name, preset,
        trigger_event, ams_clause, measured_err_c, last_pass_date,
        d1_team, d4_root_cause, d5_pca, d7_preventive, assessed_df, lot_sum,
    )
    nd1, nd2 = st.columns(2)
    with nd1:
        st.download_button(f"Download 8D NCR PDF (SHA256: {ncr_sha})", ncr_pdf_bytes, file_name=f"PyroGuard_8D_{ncr_id}.pdf", mime="application/pdf", type="primary", width="stretch")
    with nd2:
        st.download_button("Download Suspect Lots (CSV)", assessed_df.to_csv(index=False), file_name=f"suspect_lots_{ncr_id}.csv", mime="text/csv", width="stretch")

# --- TAB 7: EVANCHO-STALEY QFA, BIOT GUARD, BACK-SOLVER & AMS 2769 VACUUM ---
with tab7:
    st.caption("Evaluate wrought aluminum quench metallurgy via Evancho–Staley Quench Factor Q + MIL-HDBK-5J allowables, and audit vacuum furnaces per AMS 2769.")
    q_subtab, v_subtab = st.tabs(["AMS 2770 — Evancho–Staley QFA & MIL-HDBK-5J", "AMS 2769 — Vacuum Leak-Up & Dew Point"])

    with q_subtab:
        q_alloy_key = st.selectbox("Aluminum Kinetics Profile", list(qfa.QFA_ALLOYS.keys()), index=0)
        qc1, qc2, qc3 = st.columns([2, 2, 1.6])
        with qc1:
            part_thick_mm = st.number_input("Min Section Thickness (mm)", 0.25, 25.00, 1.60, 0.10)
            meas_delay_s = st.number_input("Measured Quench Delay (s)", 1.0, 40.0, 8.5, 0.5)
            quenchant_type = st.selectbox("Quench Media", list(qfa.QUENCH_HTC_W_M2K.keys()), index=0)
        with qc2:
            bath_init_c = st.number_input("Bath Initial Temp (°C)", 5.0, 90.0, 24.0, 1.0)
            bath_final_c = st.number_input("Bath Post-Quench Temp (°C)", 5.0, 95.0, 28.5, 1.0)
            st.caption("**AMS 2770 Delay Caps:** <=0.41 mm: 5s · <=0.81 mm: 7s · <=2.29 mm: 10s · >2.29 mm: 15s")
        with qc3:
            q_csv_up = st.file_uploader("Upload Quench CSV (Time_s, Temp_C)", type=["csv"], key="qfa_csv_up")

        q_res = eng.evaluate_ams2770_quench(part_thick_mm, meas_delay_s, quenchant_type, bath_init_c, bath_final_c)
        biot_res = pro.compute_biot_number(part_thick_mm, quenchant_type, bath_final_c, qfa.QUENCH_HTC_W_M2K)
        delay_sol = pro.solve_max_safe_quench_delay(qfa, q_alloy_key, part_thick_mm, quenchant_type, bath_init_c, bath_final_c)

        if q_csv_up is not None:
            t_q_arr, T_q_arr, q_err = pro.parse_quench_csv(q_csv_up.getvalue())
            if q_err:
                st.error(f"**Quench CSV Shield:** {q_err} Using lumped-capacitance simulation.")
                t_q_arr, T_q_arr, t_entry_c = qfa.simulate_lumped_quench(part_thick_mm, meas_delay_s, quenchant_type, bath_init_c, bath_final_c, t_start_c=qfa.QFA_ALLOYS[q_alloy_key]["t_start_c"])
            else:
                t_entry_c = float(T_q_arr[0])
        else:
            t_q_arr, T_q_arr, t_entry_c = qfa.simulate_lumped_quench(part_thick_mm, meas_delay_s, quenchant_type, bath_init_c, bath_final_c, t_start_c=qfa.QFA_ALLOYS[q_alloy_key]["t_start_c"])

        qfa_res = qfa.integrate_quench_factor(t_q_arr, T_q_arr, q_alloy_key)
        iso_curves = qfa.compute_iso_strength_curves(q_alloy_key)
        quench_both_pass = q_res["overall_pass"] and qfa_res["meets_mil_hdbk_5j"]
        quench_summary = f"{'PASS' if quench_both_pass else 'FAIL'} (Delay {meas_delay_s:.1f}s/{q_res['max_delay_s']:.0f}s, Q={qfa_res['Q']:.2f}, Fty={qfa_res['sigma_pred_mpa']:.0f} MPa)"

        qm1, qm2, qm3, qm4, qm5, qm6 = st.columns(6)
        qm1.metric("AMS 2770 / MIL", "PASS" if quench_both_pass else "FAIL", delta=f"Delay: {'OK' if q_res['overall_pass'] else 'FAIL'}")
        qm2.metric("Quench Factor Q", f"{qfa_res['Q']:.2f}", delta=f"{qfa_res['avg_rate_400_290']:.1f} °C/s")
        qm3.metric("Predicted Fty", f"{qfa_res['sigma_pred_mpa']:.1f} MPa", delta=f"{qfa_res['sigma_pred_ksi']:.1f} ksi")
        qm4.metric("MIL-5J Min Fty", f"{qfa_res['mil_fty_min_mpa']:.0f} MPa", delta=f"Margin {qfa_res['margin_mpa']:+.1f}")
        mil_cap_lbl = ">45 s" if delay_sol["mil_max_delay_s"] >= 45.0 else f"{delay_sol['mil_max_delay_s']:.1f} s"
        qm5.metric("Max Safe Delay", f"{min(q_res['max_delay_s'], delay_sol['mil_max_delay_s']):.1f} s", delta=f"MIL:{mil_cap_lbl} | AMS:{q_res['max_delay_s']:.0f}s")
        qm6.metric("Biot Number Bi", f"{biot_res['biot']:.3f}", delta="Valid <=0.1" if biot_res["lumped_valid"] else "Core Lag!")

        if not biot_res["lumped_valid"]:
            st.warning(f"**HEAT-TRANSFER PHYSICS GUARD:** {biot_res['note']}")
        if quench_both_pass:
            st.success(f"**STRUCTURAL INTEGRITY VERIFIED:** Q={qfa_res['Q']:.2f} -> **{qfa_res['sigma_pred_mpa']:.1f} MPa** (+{qfa_res['margin_mpa']:.1f} MPa over MIL-HDBK-5J) · IGC Risk: **{qfa_res['igc_risk']}**.")
        else:
            fail_msgs = list(q_res["reasons"])
            if not qfa_res["meets_mil_hdbk_5j"]:
                fail_msgs.append(f"Q={qfa_res['Q']:.2f} drops predicted Fty ({qfa_res['sigma_pred_mpa']:.1f} MPa) below MIL-HDBK-5J min ({qfa_res['mil_fty_min_mpa']:.0f} MPa).")
            st.error("**QUENCH / STRENGTH NON-CONFORMANCE:**\n- " + "\n- ".join(fail_msgs))

        ch_q1, ch_q2 = st.columns([1.35, 1])
        with ch_q1:
            fig_ttt = go.Figure()
            fig_ttt.add_trace(go.Scatter(x=iso_curves["ct_995_s"], y=iso_curves["temp_c"], mode="lines", name="99.5% σ_max (C_T)", line=dict(color="#ff4b4b", width=2.5, dash="dash")))
            fig_ttt.add_trace(go.Scatter(x=iso_curves["ct_95_s"], y=iso_curves["temp_c"], mode="lines", name="95% σ_max", line=dict(color="orange", width=2, dash="dot")))
            fig_ttt.add_trace(go.Scatter(x=iso_curves["ct_90_s"], y=iso_curves["temp_c"], mode="lines", name="90% σ_max", line=dict(color="#d62728", width=2)))
            pos_mask = t_q_arr >= 0.05
            fig_ttt.add_trace(go.Scatter(x=t_q_arr[pos_mask], y=T_q_arr[pos_mask], mode="lines", name=f"Cooling Path (Q={qfa_res['Q']:.2f})", line=dict(color="#00d2ff" if quench_both_pass else "#ff9900", width=3)))
            fig_ttt.update_layout(title="Evancho–Staley Iso-Strength C-Curves vs. Cooling Path", xaxis=dict(title="Time (s, log)", type="log", range=[-1.2, 2.3]), yaxis=dict(title="Temp (°C)", range=[140, 490]), height=370)
            st.plotly_chart(fig_ttt, width="stretch", config=pro.PLOT_CONFIG)
        with ch_q2:
            fig_qcum = go.Figure()
            fig_qcum.add_trace(go.Scatter(x=t_q_arr, y=qfa_res["Q_cum"], mode="lines", name="Q(t)", line=dict(color="#00d2ff", width=3), fill="tozeroy"))
            fig_qcum.add_hline(y=12.0, line_dash="dot", line_color="gold", annotation_text="IGC Caution (Q=12)")
            q_mil_limit = float(np.log(qfa_res["mil_fty_min_mpa"] / qfa_res["sigma_max_mpa"]) / qfa.QFA_ALLOYS[q_alloy_key]["k1"])
            fig_qcum.add_hline(y=q_mil_limit, line_dash="dash", line_color="red", annotation_text=f"MIL Limit (Q={q_mil_limit:.1f})")
            fig_qcum.update_layout(title="Cumulative Quench Factor Q(t)", xaxis_title="Time (s)", yaxis_title="Q", height=370)
            st.plotly_chart(fig_qcum, width="stretch", config=pro.PLOT_CONFIG)

        with st.expander("MIL-HDBK-5J Structural Allowables Reference (All Core Alloys)"):
            st.dataframe(qfa.MIL_HDBK_5J_TABLE, width="stretch", hide_index=True)

    with v_subtab:
        vac_profiles = list(eng.AMS2769_VACUUM_SPECS.keys())
        default_vac_idx = 0 if "Ti-6Al-4V" in preset_name else (1 if ("Inconel" in preset_name or "Ni-" in preset_name) else 2)
        vc1, vc2 = st.columns(2)
        with vc1:
            vac_profile = st.selectbox("Aerospace Alloy Vacuum Class", vac_profiles, index=default_vac_idx, key=f"vac_prof_{preset_name}")
            p_start_um = st.number_input("Start Pressure (μm Hg)", 0.1, 200.0, 2.0, 0.5)
            p_end_um = st.number_input("Final Pressure (μm Hg)", 0.1, 500.0, 4.2, 0.5)
        with vc2:
            hold_min = st.number_input("Isolation Hold (min)", 5.0, 120.0, 30.0, 5.0)
            op_vac_torr = float(st.selectbox("Operating Vacuum (Torr)", ["1.0e-5 Torr", "1.0e-4 Torr", "5.0e-4 Torr", "1.0e-3 Torr", "1.0e-2 Torr", "1.0e-1 Torr"], index=1).split(" ")[0])
            backfill_dew_c = st.number_input("Ar / N2 Backfill Dew Point (°C)", -80.0, 0.0, -58.0, 1.0)

        v_res = eng.evaluate_ams2769_vacuum(vac_profile, p_start_um, p_end_um, hold_min, op_vac_torr, backfill_dew_c)
        vacuum_summary = f"{'PASS' if v_res['overall_pass'] else 'FAIL'} (LUR {v_res['lur_um_hr']:.2f}/{v_res['max_lur_um_hr']:.1f} um/hr, Dew {backfill_dew_c:.0f} C)"

        vm1, vm2, vm3, vm4 = st.columns(4)
        vm1.metric("AMS 2769 Verdict", "PASS" if v_res["overall_pass"] else "FAIL")
        vm2.metric("Leak-Up Rate", f"{v_res['lur_um_hr']:.2f} μm/hr", delta=f"Limit <= {v_res['max_lur_um_hr']:.1f}")
        vm3.metric("Operating Vacuum", f"{op_vac_torr:.1e} Torr", delta=f"Max {v_res['max_op_vac_torr']:.1e}")
        vm4.metric("Backfill Dew Point", f"{backfill_dew_c:.1f} °C", delta=f"{pro.c_to_f(backfill_dew_c):.0f} °F")
        if v_res["overall_pass"]:
            st.success("**VACUUM CHAMBER QUALIFIED:** Meets SAE AMS 2769 aerospace limits.")
        else:
            st.error("**VACUUM NON-CONFORMANCE:**\n- " + "\n- ".join(v_res["reasons"]) + f"\n\n**Risk:** {v_res['risk_note']}")

        t_iso = np.linspace(0.0, hold_min, 30)
        fig_vac = go.Figure()
        fig_vac.add_trace(go.Scatter(x=t_iso, y=p_start_um + (v_res["max_lur_um_hr"] / 60.0) * t_iso, mode="lines", name=f"Max Slope ({v_res['max_lur_um_hr']:.1f} μm/hr)", line=dict(color="red", dash="dash", width=2.5)))
        fig_vac.add_trace(go.Scatter(x=t_iso, y=p_start_um + (p_end_um - p_start_um) * (t_iso / max(hold_min, 1.0)), mode="lines+markers", name=f"Measured ({v_res['lur_um_hr']:.2f} μm/hr)", line=dict(color="#2ca02c" if v_res["lur_pass"] else "#ff4b4b", width=3)))
        fig_vac.update_layout(title="Vacuum Furnace Isolated Leak-Up Test", xaxis_title="Hold Time (min)", yaxis_title="Pressure (μm Hg)", height=330)
        st.plotly_chart(fig_vac, width="stretch", config=pro.PLOT_CONFIG)

# --- TAB 8: REAL EXPERIMENTAL ML SILENT-DRIFT & VIRTUAL SENSOR LAB ---
with tab8:
    st.caption("Trained on the TU Berlin 12-Channel Experimental Dataset (DOI: 10.5281/zenodo.21043249) with stratified 80/20 sequence-level cross-validation.")
    if not mld.SKLEARN_AVAILABLE:
        st.error("`scikit-learn` is not installed.")
    else:
        local_npz = mld.find_local_data_file("experimental_pin_temperature_dataset.npz")
        npz_upload = st.file_uploader("Dataset Source (auto-loaded from data/ if present, or upload .npz)", type=["npz"])
        npz_bytes = npz_upload.getvalue() if npz_upload is not None else (local_npz.read_bytes() if local_npz is not None else None)
        if npz_bytes is None:
            st.warning("Place `experimental_pin_temperature_dataset.npz` inside `data/` or upload it above.")
        else:
            ds_tu, suite_tu = get_tu_berlin_ml_cached(npz_bytes)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Experimental Runs", f"{ds_tu['n_sequences']} seqs", delta=f"{len(suite_tu['test_indices'])} Held-Out")
            b2.metric("Virtual Sensor MAE", f"{suite_tu['mean_mae_c']:.2f} °C", delta="12-TC Ridge Avg")
            b3.metric("Holdout R²", f"{suite_tu['mean_r2']:.4f}", delta="Cross-TC Fit")
            b4.metric("Temp Coverage", f"{np.nanmin(ds_tu['data_c']):.0f}–{np.nanmax(ds_tu['data_c']):.0f} °C")

            test_choices = suite_tu["test_indices"]
            seq_labels = {i: f"Held-Out Seq #{i} (Peak {ds_tu['seq_peaks'][i]:.1f} °C)" for i in test_choices}
            ml1, ml2, ml3, ml4 = st.columns(4)
            with ml1:
                sel_seq_idx = st.selectbox("Held-Out Real Sequence", test_choices, index=len(test_choices) - 1, format_func=lambda i: seq_labels[i])
            with ml2:
                target_ch_name = st.selectbox("Target Channel to Fault", ds_tu["feature_names"], index=3)
                target_ch = ds_tu["feature_names"].index(target_ch_name)
            with ml3:
                inj_fault = st.selectbox("Inject Sensor Fault", ["Silent Gradual Ramp Drift", "Sudden Step / Calibration Bias", "Open-Circuit / Complete Dropout", "No Fault (Clean Experimental Run)"])
            with ml4:
                inj_mag = st.slider("Fault Magnitude (°C)", -15.0, 15.0, 6.0, 0.5)

            seq_clean = ds_tu["data_c"][sel_seq_idx][ds_tu["mask"][sel_seq_idx]].copy()
            seq_corrupted = mld.inject_sensor_fault(seq_clean, target_ch, inj_fault, inj_mag, start_frac=0.35)
            ml_res = mld.analyze_experimental_sequence(suite_tu, seq_clean, seq_corrupted, target_ch, start_frac=0.35)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("ML Top Suspect", ml_res["detected_channel"], delta=f"True: {target_ch_name}" if inj_fault != "No Fault (Clean Experimental Run)" else "Clean")
            r2.metric("IsolationForest Alerts", f"{ml_res['anomaly_pct']:.1f}%")
            r3.metric("Corrupted MAE", f"{ml_res['fault_mae_raw']:.2f} °C")
            r4.metric("Reconstructed MAE", f"{ml_res['fault_mae_recon']:.2f} °C", delta=f"Cut {max(0.0, ml_res['fault_mae_raw']-ml_res['fault_mae_recon']):.2f} °C")

            steps = np.arange(len(seq_clean))
            fig_recon = go.Figure()
            fig_recon.add_trace(go.Scatter(x=steps, y=seq_clean[:, target_ch], mode="lines", name=f"True Lab {target_ch_name}", line=dict(color="#2ca02c", width=3)))
            fig_recon.add_trace(go.Scatter(x=steps, y=seq_corrupted[:, target_ch], mode="lines", name=f"Faulted {target_ch_name}", line=dict(color="#ff4b4b", width=2, dash="dot")))
            fig_recon.add_trace(go.Scatter(x=steps, y=ml_res["virtual_recon"], mode="lines", name="ML Virtual Sensor", line=dict(color="#00d2ff", width=2.5)))
            anom_idx = steps[ml_res["anomaly_mask"]]
            if len(anom_idx) > 0:
                fig_recon.add_trace(go.Scatter(x=anom_idx, y=seq_corrupted[ml_res["anomaly_mask"], target_ch], mode="markers", name="Anomaly Alert", marker=dict(color="gold", size=6, symbol="diamond")))
            fig_recon.update_layout(title=f"Virtual Sensor Recovery vs. Real Experimental Ground Truth (Seq #{sel_seq_idx})", xaxis_title="Timestep", yaxis_title="Temp (°C)", height=400)
            st.plotly_chart(fig_recon, width="stretch", config=pro.PLOT_CONFIG)

            with st.expander("View 12-Channel Residual Drift Ranking & Holdout Metrics"):
                st.dataframe(ml_res["rank_df"], width="stretch", hide_index=True)
                st.dataframe(suite_tu["metrics_df"], width="stretch", hide_index=True)

# --- TAB 9: 1-CLICK NADCAP AUDIT PACK (.ZIP), SHA-256 PDF & MES JSON MANIFEST ---
with tab9:
    st.caption("Download tamper-evident SHA-256 stamped PDFs, a machine-readable MES JSON manifest, or the complete 1-click Nadcap Audit Pack (.zip).")
    meta1, meta2, meta3 = st.columns([1.4, 1.4, 1.2])
    with meta1:
        furnace_id = st.text_input("Furnace Asset ID", value="HTF-04 (Vacuum Batch Furnace)")
    with meta2:
        engineer_name = st.text_input("Special Process Engineer", value="Sri Vasista")
    with meta3:
        gate_special = st.checkbox("Gate PDF Release on AMS 2770 & 2769", value=True, help="When checked, a failed Quench or Vacuum audit blocks the green compliance banner.")

    batch_kg = st.slider("Furnace Batch Mass (kg)", 10, 500, 120)
    co2_saved = batch_kg * preset["co2_per_kg"]

    data_sha256 = pro.compute_sha256_stamp([
        furnace_id, preset_name, f_class, inst_type, setpoint_c,
        roll_cf_summary, df_raw.to_csv(index=False)[:2000], sat_status_label, quench_summary, vacuum_summary,
    ])

    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Embodied Carbon Protected", f"{co2_saved:,.0f} kg CO₂e", delta=f"{preset['co2_per_kg']:.1f} kg/kg")
    c_m2.metric("Thermal Capability (Cpk)", f"{cap['cpk']:.2f}", delta=cap["grade"])
    c_m3.metric("Data-Integrity SHA-256", data_sha256, delta="Tamper-Evident Stamp")

    pdf_sat_label = sat_status_label
    if gate_special and (not quench_both_pass or not v_res["overall_pass"]):
        pdf_sat_label = f"{sat_status_label} [FAIL: PROCESS GATE]"

    pdf_bytes = eng.generate_audit_pdf(
        furnace_id=f"{furnace_id} [SHA256:{data_sha256}]", engineer_name=engineer_name,
        preset_name=preset_name, preset=preset, f_class=f_class, inst_type=inst_type,
        setpoint_c=setpoint_c, spec=spec, vol_m3=vol_m3, min_tcs=min_tcs,
        sat_status_label=pdf_sat_label, sat_diff_str=sat_diff_str, tc_family=tc_family, tc_res=tc_res,
        res_raw=res_raw, res_corr=res, sensor_audit=sensor_audit, offset_opt=offset_opt,
        roll_cf_summary=roll_cf_summary, batch_kg=batch_kg, co2_saved=co2_saved,
        quench_summary=quench_summary, vacuum_summary=vacuum_summary,
    )

    manifest_json = pro.build_audit_manifest_json({
        "sha256_stamp": data_sha256,
        "furnace_id": furnace_id,
        "engineer": engineer_name,
        "alloy_cycle": preset_name,
        "furnace_class": f_class,
        "inst_type": inst_type,
        "setpoint_c": setpoint_c,
        "gates": {
            "sat": sat_status_label,
            "tus": "PASS" if res["overall_pass"] else "FAIL",
            "tus_cpk": cap["cpk"],
            "tc_reuse": tc_res["status"],
            "ams2770_quench_qfa": quench_summary,
            "ams2769_vacuum": vacuum_summary,
            "vv_self_check": "PASS" if vv_ok else "FAIL",
        },
        "carbon_protected_kg_co2e": co2_saved,
    })

    zip_bytes = pro.build_nadcap_zip_pack(
        audit_pdf=pdf_bytes, ncr_pdf=ncr_pdf_bytes,
        corr_tus_csv=df_corr.to_csv(index=False),
        fleet_csv=fleet_eval.to_csv(index=False),
        manifest_json=manifest_json,
    )

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button("Download Complete Nadcap Pack (.ZIP)", zip_bytes, file_name=f"PyroGuard2750_Nadcap_Pack_{data_sha256}.zip", mime="application/zip", type="primary", width="stretch")
    with dl2:
        st.download_button("Download Audit Certificate (PDF)", pdf_bytes, file_name="PyroGuard_AMS2750H_Audit_Certificate.pdf", mime="application/pdf", width="stretch")
    with dl3:
        st.download_button("Download MES Audit Manifest (JSON)", manifest_json, file_name="pyroguard_mes_manifest.json", mime="application/json", width="stretch")

    with st.expander("Preview Machine-Readable MES/QMS JSON Audit Manifest"):
        st.code(manifest_json, language="json")

# --- POPULATE LIVE 5-GATE PLANT COMPLIANCE STRIP AT VERY TOP OF PAGE ---
with top_status_strip.container():
    g_sat = "PASS" if ("PASS" in sat_status_label or "N/A" in sat_status_label) else "FAIL"
    g_tus = "PASS" if res["overall_pass"] else "FAIL"
    g_tc = "PASS" if tc_res["status"] != "RETIRE / LOCKOUT" else "LOCKOUT"
    g_q = "PASS" if quench_both_pass else "FAIL"
    g_v = "PASS" if v_res["overall_pass"] else "FAIL"

    def _badge(name: str, state: str, detail: str) -> str:
        icon = "🟢" if state == "PASS" else "🔴"
        return f"{icon} **{name}:** `{state}` ({detail})"

    bcols = st.columns(5)
    bcols[0].markdown(_badge("SAT", g_sat, sat_diff_str))
    bcols[1].markdown(_badge("TUS", g_tus, f"Cpk {cap['cpk']:.2f}"))
    bcols[2].markdown(_badge("TC Reuse", g_tc, tc_res["status"].split(" ")[0]))
    bcols[3].markdown(_badge("AMS 2770 QFA", g_q, f"Q={qfa_res['Q']:.1f}"))
    bcols[4].markdown(_badge("AMS 2769 Vac", g_v, f"{v_res['lur_um_hr']:.1f} μm/hr"))
    st.divider()