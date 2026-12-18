# PyroGuard 2750 — SAE AMS 2750H Aerospace Pyrometry & ML Diagnostics Suite

**PyroGuard 2750** is an interactive aerospace heat-treatment compliance, metallurgical kinetics, and machine-learning diagnostics suite built for Special Process Engineers and Nadcap audit preparation.

## Highlights
* **Live 5-Gate Plant Compliance Strip:** Real-time status header across SAT, TUS, TC Reuse, AMS 2770 QFA, and AMS 2769 Vacuum.
* **Automated Physics V&V Self-Check:** Verifies NIST ITS-90 Type K/S reference points, Evancho–Staley 7075-T6 C-curve nose, AMS 2750H extrapolation lockouts, and Biot number validity on boot.
* **Tamper-Evident Auditability:** SHA-256 integrity stamps on PDFs, a machine-readable MES JSON manifest, and a 1-click Nadcap Audit Pack (`.zip`).

## Engineering Modules (9 Tabs)
1. **Furnace Setup (AMS 2750H Tables 8, 11, 14, 15):** Class 1–6 tolerances (dual °C/°F), Instrumentation Types A–E, work-zone sensor counts, and initial vs. extended SAT/TUS schedules.
2. **SAT, NIST mV & Probabilistic SPC:** Direct °C or raw thermocouple millivolt (mV) entry with Cold-Junction Compensation (NIST Monograph 175 Type K/S + Type N rational polynomials), Table 6 Field Test Instrument (FTI) accuracy guard, Type K green-rot alerts, 3-point calibration checks, and a 95% prediction band with next-cycle breach probability.
3. **TUS, GRAPHTEC GL840 Parser, Capability & 3D ML:**
   * Native auto-parser for raw **GRAPHTEC GL840** 14-channel CSV exports plus a CSV auto-mapper and dropped-packet integrity scan.
   * Dual-end wire-roll calibration averaging, failed-sensor 3D adjacency rules, thermal process capability ($C_p / C_{pk}$), and §3.2.6.1.2 / §3.5.15.2.1 TUS offset optimizer.
   * Advisory `RandomForestClassifier` root-cause triage, 3D directional gradients ($\Delta T_X, \Delta T_Y, \Delta T_Z$), and interactive volumetric thermal slices.
4. **TC Reuse Auditor:** Enforces base-metal (K/E/N/J) vs. noble-metal (R/S/B) cycle and calendar lockouts and green-rot warnings.
5. **Fleet Scheduler:** Multi-furnace compliance runway with automatic resets to Initial Intervals on failures, overdue tests, or major repairs.
6. **Lot Impact & 8D NCR Builder:** Back-dated suspect work-order traceability, MRB dispositions, embodied CO₂e at risk, and SHA-256 stamped 8D NCR PDF export.
7. **Quench QFA (AMS 2770) & Vacuum Lab (AMS 2769):**
   * **Evancho–Staley Quench Factor Analysis ($Q$):** Integrates $Q = \int dt / C_T(T)$ for Al 7075-T6/T73, predicts post-quench yield strength ($F_{ty}$) against **MIL-HDBK-5J** minimums, checks Biot number ($Bi$) validity, and back-solves the maximum safe transfer delay.
   * **Vacuum Integrity Auditor:** Validates isolated leak-up rate ($\mu\text{m Hg/hr}$), operating vacuum (Torr), and inert backfill dew point.
8. **Real Experimental 12-TC ML Lab:** Trained on the **TU Berlin 12-Channel Thermocouple Dataset** (`DOI: 10.5281/zenodo.21043249`, 211 sequences) with stratified 80/20 sequence-level validation—combines 12 leave-one-channel-out `Ridge` Virtual Sensors (`1.06 °C` holdout MAE, `0.9978 R²`) with `IsolationForest` silent-drift localization.
9. **Audit Pack (.ZIP / PDF / JSON):** One-click Nadcap `.zip` archive containing the Audit Certificate PDF, 8D NCR PDF, Corrected TUS CSV, Fleet Schedule CSV, and MES JSON manifest.

## Data & Standards References
* **NIST Monograph 175 (ITS-90):** Type K and Type S reference polynomials; Type N ITS-90 rational approximations.
* **TU Berlin 12-Channel Experimental Dataset:** M. Brzosko, `DOI: 10.5281/zenodo.21043249`.
* **GRAPHTEC GL840 Logger Export:** 14-channel hardware CSV (`220104-140954_Converted.csv`).
* **Metallurgy & Allowables:** Evancho & Staley (1974), Staley (1987), ASM Handbook Vol. 4, MIL-HDBK-5J Ch. 3.7.
* *Disclaimer:* Engineering simulation and audit-preparation tool; flight-hardware release requires certified OEM/SAE AMS 2750H procedures.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py