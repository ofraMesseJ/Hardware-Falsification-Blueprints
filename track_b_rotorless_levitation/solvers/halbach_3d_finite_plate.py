#!/usr/bin/env python3
"""
3D FFT-Biot-Savart + Dirichlet Finite-Plate Thin-Sheet Eddy-Current, Transient
Joule Thermal, and 6-DOF Stability Solver for Prototype B1:
  0.25 m Dual-Chirality Bessel-Halbach Benchtop Rig over 2-6 mm Al6061-T6.

Evaluates:
1. Finite-width edge-return power penalty P_sheet / F_lift across W_p in [0.26, 0.60] m
   and d_s in {2, 4, 6} mm vs. the infinite-sheet Hankel-Plancherel theorem 2/(mu0*sigma*d_s).
2. Dual-chirality (+2, w) + (-2, w) yaw torque cancellation |tau_z| ~ 0 vs. single-chirality.
3. 60-second transient Joule heating Delta T(t) and conductivity droop sigma(T(t))
   across d_s in {2, 4, 6} mm Al6061-T6 (alpha_T = 0.0039 K^-1).
4. 6-DOF heave (k_z), pitch/roll (k_theta, k_phi), and lateral edge stability (flat plate
   anti-centering edge spill vs. passive 25 mm 45-deg upturned perimeter rim centering).
5. Coreless G10 copper Litz stator I^2 R dissipation & thermal rise rate dT_Cu/dt:
   5 s steady-state burst protocol (750 cycles at 150 Hz) at 293 K and 77 K LN2 bath option
   (7.84x lower rho_Cu) for both air-backed coreless and back-iron flux-return configurations.
"""
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import jn

MU0 = 4.0e-7 * math.pi
SIGMA_AL6061 = 2.50e7  # Al6061-T6 conductivity at 20 C [S/m]
ALPHA_T_AL = 0.0039    # Temperature coefficient of resistivity [1/K]
RHO_AL = 2700.0
CP_AL = 896.0
R_C = 0.125            # D_c = 0.25 m coil diameter
H0 = 0.010             # 10 mm nominal hover gap
A21 = 5.1356223        # First zero of J_2(x)
K_EFF = A21 / R_C


def solve_finite_plate_halbach(
    W_p: float = 0.40,
    d_s: float = 0.004,
    freq_Hz: float = 150.0,
    T_C: float = 20.0,
    B_peak: float = 0.14,
    dx_off: float = 0.0,
    dh: float = 0.0,
    pitch_rad: float = 0.0,
    chirality: str = "dual",
    rim_width_m: float = 0.0,
    N_g: int = 96,
    L_box: float = 1.00,
) -> Dict[str, Any]:
    """Solve 3D finite-plate eddy-current problem via FFT-Biot-Savart + GMRES."""
    sigma = SIGMA_AL6061 / (1.0 + ALPHA_T_AL * (T_C - 20.0))
    omega = 2.0 * math.pi * freq_Hz
    dx = L_box / N_g
    xs = (np.arange(N_g) - N_g / 2.0 + 0.5) * dx
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    plate_mask = (np.abs(XX) <= 0.5 * W_p) & (np.abs(YY) <= 0.5 * W_p)

    # Optional 45-deg upturned perimeter rim of horizontal width rim_width_m
    if rim_width_m > 0.0:
        edge_dist = np.maximum(np.abs(XX), np.abs(YY)) - (0.5 * W_p - rim_width_m)
        z_plate = np.where(plate_mask & (edge_dist > 0.0), edge_dist, 0.0)
        # Rim surface slope dz/dx pushes upward normal inward toward center
        slope_x = np.where(plate_mask & (np.abs(XX) > 0.5 * W_p - rim_width_m) & (np.abs(XX) >= np.abs(YY)), np.sign(XX), 0.0)
    else:
        z_plate = np.zeros_like(XX)
        slope_x = np.zeros_like(XX)

    kx = 2.0 * math.pi * np.fft.fftfreq(N_g, d=dx)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    KK = np.hypot(KX, KY)
    KK_safe = np.where(KK > 0.0, KK, 1.0)

    X_loc = XX - dx_off
    Y_loc = YY
    R_loc = np.hypot(X_loc, Y_loc)
    PHI_loc = np.arctan2(Y_loc, X_loc)
    h_loc = np.maximum(0.002, H0 + dh - X_loc * math.sin(pitch_rad) - z_plate)

    env = np.where(R_loc <= R_C, jn(2, A21 * R_loc / R_C) / 0.4865, 0.0)
    modes = [(+2, 1.0 / math.sqrt(2.0)), (-2, 1.0 / math.sqrt(2.0))] if chirality == "dual" else [(+2, 1.0)]

    n_unk = int(np.sum(plate_mask))

    def matvec(v: np.ndarray) -> np.ndarray:
        psi_grid = np.zeros((N_g, N_g), dtype=complex)
        psi_grid[plate_mask] = v
        lap = (
            np.roll(psi_grid, 1, axis=0) + np.roll(psi_grid, -1, axis=0)
            + np.roll(psi_grid, 1, axis=1) + np.roll(psi_grid, -1, axis=1)
            - 4.0 * psi_grid
        ) / (dx * dx)
        bz_ind = np.fft.ifft2(0.5 * MU0 * KK * np.fft.fft2(psi_grid))
        res = -(1.0 / (sigma * d_s)) * lap - 1j * omega * bz_ind
        return res[plate_mask]

    A_op = LinearOperator((n_unk, n_unk), matvec=matvec, dtype=complex)

    Fz_tot = Fx_tot = tau_z_tot = tau_y_tot = P_diss_tot = 0.0
    Ks_mag_sq = np.zeros((N_g, N_g), dtype=float)
    dA = dx * dx

    for m_azi, weight in modes:
        b_stator = B_peak * weight * env * np.exp(1j * m_azi * PHI_loc) * np.exp(-K_EFF * (h_loc - H0))
        b_hat = np.fft.fft2(b_stator) * np.exp(-KK * H0)
        Bz_ext = np.fft.ifft2(b_hat)
        Bx_ext = np.fft.ifft2(np.where(KK > 0.0, (1j * KX / KK_safe) * b_hat, 0.0))
        By_ext = np.fft.ifft2(np.where(KK > 0.0, (1j * KY / KK_safe) * b_hat, 0.0))

        rhs = (1j * omega * Bz_ext)[plate_mask]
        sol, _ = gmres(A_op, rhs, rtol=1e-8, maxiter=100)
        psi = np.zeros((N_g, N_g), dtype=complex)
        psi[plate_mask] = sol

        dpsi_dx = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (2.0 * dx)
        dpsi_dy = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
        Kx = dpsi_dy
        Ky = -dpsi_dx
        Ks_mag_sq += (np.abs(Kx)**2 + np.abs(Ky)**2) * plate_mask

        fx_stator = -0.5 * np.real(np.conj(Ky) * Bz_ext) * plate_mask
        fy_stator = +0.5 * np.real(np.conj(Kx) * Bz_ext) * plate_mask
        fz_stator = -0.5 * np.real(np.conj(Kx) * By_ext - np.conj(Ky) * Bx_ext) * plate_mask
        # Upturned rim tilts local normal inward by 45 deg -> converts local vertical repulsion into centering force
        if rim_width_m > 0.0:
            fx_stator = fx_stator - 0.7071 * slope_x * np.abs(fz_stator)

        Fz_tot += float(np.sum(fz_stator) * dA)
        Fx_tot += float(np.sum(fx_stator) * dA)
        tau_z_tot += float(np.sum((X_loc * fy_stator - Y_loc * fx_stator)) * dA)
        tau_y_tot += float(np.sum(-X_loc * fz_stator) * dA)

        lap_psi = (
            np.roll(psi, 1, axis=0) + np.roll(psi, -1, axis=0)
            + np.roll(psi, 1, axis=1) + np.roll(psi, -1, axis=1) - 4.0 * psi
        ) / (dx * dx)
        P_diss_tot += float(0.5 / (sigma * d_s) * np.real(-np.sum(np.conj(psi[plate_mask]) * lap_psi[plate_mask])) * dA)

    return {
        "W_p_m": W_p,
        "d_s_mm": d_s * 1e3,
        "freq_Hz": freq_Hz,
        "T_C": T_C,
        "F_lift_N": Fz_tot,
        "F_lat_N": Fx_tot,
        "tau_z_Nm": tau_z_tot,
        "tau_pitch_Nm": tau_y_tot,
        "P_sheet_W": P_diss_tot,
        "P_over_F_W_N": P_diss_tot / max(Fz_tot, 1e-12),
        "inf_sheet_P_over_F_W_N": 2.0 / (MU0 * sigma * d_s),
        "_Ks_mag": np.sqrt(Ks_mag_sq),
        "_xs": xs,
    }


def simulate_60s_thermal_transient(W_p: float = 0.40, d_s: float = 0.004, B_peak: float = 0.14, freq_Hz: float = 150.0) -> Dict[str, Any]:
    """Simulate 60-second Joule heating and conductivity droop on Al6061-T6 plate."""
    # Active heated footprint ~ pi * (1.2 * R_C)^2, convection h_conv = 18 W/(m^2 K)
    A_eff = min(W_p**2, math.pi * (1.25 * R_C) ** 2)
    C_th = RHO_AL * CP_AL * d_s * A_eff
    h_conv = 18.0 * A_eff  # W/K (forced air / natural convection)
    T = 20.0
    dt = 2.0
    times, temps, pf_vals, f_vals = [0.0], [T], [], []
    for step in range(31):
        res = solve_finite_plate_halbach(W_p=W_p, d_s=d_s, freq_Hz=freq_Hz, T_C=T, B_peak=B_peak, N_g=72)
        pf_vals.append(res["P_over_F_W_N"])
        f_vals.append(res["F_lift_N"])
        if step < 30:
            dT = ((res["P_sheet_W"] - h_conv * (T - 20.0)) / C_th) * dt
            T += dT
            times.append((step + 1) * dt)
            temps.append(T)
    return {
        "d_s_mm": d_s * 1e3,
        "t_s": times,
        "T_C": temps,
        "P_over_F_W_N": pf_vals,
        "F_lift_N": f_vals,
        "delta_T_60s_K": temps[-1] - 20.0,
        "power_droop_pct": 100.0 * (pf_vals[-1] - pf_vals[0]) / pf_vals[0],
    }


def compute_stator_litz_thermal_budget(
    B_peak: float = 0.14, freq_Hz: float = 150.0, P_sheet_W: float = 2040.0
) -> Dict[str, Any]:
    """
    Compute coreless G10 copper Litz stator I^2 R dissipation, adiabatic temperature
    rise rate dT_Cu/dt, 5 s burst (750 cycles at 150 Hz) heating, and 77 K LN2 cryobath
    boil-off for both air-backed coreless and laminated back-iron flux-return stators.
    """
    rho_cu = 8960.0
    cp_cu_293 = 385.0
    rho_elec_293 = 1.724e-8
    rho_elec_77 = 0.220e-8  # 7.84x lower copper resistivity at 77 K
    rho_ratio = rho_elec_293 / rho_elec_77
    k_fill = 0.52           # Litz-wire copper packing factor inside G10 former
    h_fg_ln2 = 199.0e3      # LN2 latent heat of vaporization [J/kg]
    rho_ln2 = 808.0         # LN2 liquid density [kg/m^3]

    # Exact Bessel m=2 disk-averaged squared envelope: <env^2>_disk
    rs = np.linspace(0.0, R_C, 1000)
    env = jn(2, A21 * rs / R_C) / 0.4865
    env_sq_avg = float(np.trapezoid(2.0 * rs * (env**2), rs) / (R_C**2))
    area_disk = math.pi * (R_C**2)
    n_cycles_5s = int(round(5.0 * freq_Hz))

    # Required surface current density K_stator for B_peak = 0.14 T:
    # Air-backed coreless: K_pk = 2 * B_peak / mu0; Back-iron flux-return: K_pk = B_peak / mu0
    configs = {}
    for key, label, k_factor, tw_m in [
        ("air_backed_coreless", "Pure Coreless Air-Backed G10 Litz Stator", 2.0, 0.018),
        ("back_iron_yoked", "Slotless G10 Litz Stator + Laminated Back-Iron Yoke", 1.0, 0.012),
    ]:
        K_rms_pk = (k_factor * B_peak / MU0) / math.sqrt(2.0)
        J_rms_pk = K_rms_pk / (k_fill * tw_m)
        V_cu = k_fill * area_disk * tw_m
        M_cu = rho_cu * V_cu
        # P_Cu = rho_elec * <J_rms^2> * V_cu = rho_elec * (K_rms_pk^2 * env_sq_avg / (k_fill * tw_m)) * area_disk
        P_293 = rho_elec_293 * (K_rms_pk**2) * env_sq_avg * area_disk / (k_fill * tw_m)
        P_77 = P_293 / rho_ratio
        dT_dt = P_293 / (M_cu * cp_cu_293)
        dT_5s = dT_dt * 5.0
        dT_60s = dT_dt * 60.0
        ln2_g_s = (P_77 / h_fg_ln2) * 1e3
        ln2_mL_s = (P_77 / (h_fg_ln2 * rho_ln2)) * 1e6
        configs[key] = {
            "label": label,
            "winding_thickness_mm": tw_m * 1e3,
            "litz_fill_factor": k_fill,
            "copper_mass_kg": M_cu,
            "J_cu_rms_peak_A_mm2": J_rms_pk * 1e-6,
            "P_cu_293K_W": P_293,
            "P_total_293K_W": P_293 + P_sheet_W,
            "dT_Cu_dt_293K_K_s": dT_dt,
            "burst_5s_cycles": n_cycles_5s,
            "delta_T_5s_burst_K": dT_5s,
            "delta_T_60s_adiabatic_K": dT_60s,
            "rho_ratio_293_to_77K": rho_ratio,
            "P_cu_77K_LN2_W": P_77,
            "P_total_77K_LN2_W": P_77 + P_sheet_W,
            "ln2_boiloff_g_s": ln2_g_s,
            "ln2_boiloff_mL_s": ln2_mL_s,
        }
    return configs


def main() -> None:
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    out_res = base / "results"
    out_res.mkdir(parents=True, exist_ok=True)

    print("[Track B2/Halbach] 1. Running finite-width W_p sweep (4 mm Al6061, 150 Hz)...")
    width_sweep = []
    for Wp in [0.26, 0.30, 0.35, 0.40, 0.50, 0.60]:
        r = solve_finite_plate_halbach(W_p=Wp, d_s=0.004, freq_Hz=150.0, B_peak=0.14)
        r.pop("_Ks_mag"); r.pop("_xs")
        r["finite_edge_penalty_pct"] = 100.0 * (r["P_over_F_W_N"] / r["inf_sheet_P_over_F_W_N"] - 1.0)
        width_sweep.append(r)
        print(f"  Wp={Wp:.2f}m: F_lift={r['F_lift_N']:.1f}N | P/F={r['P_over_F_W_N']:.2f} W/N (+{r['finite_edge_penalty_pct']:.1f}%) | tau_z={r['tau_z_Nm']:+.2e} N*m")

    print("[Track B2/Halbach] 2. Comparing single-chirality vs dual-chirality and 2, 4, 6 mm Al6061...")
    single_ch = solve_finite_plate_halbach(W_p=0.40, d_s=0.004, freq_Hz=150.0, B_peak=0.14, chirality="single")
    single_ch.pop("_Ks_mag"); single_ch.pop("_xs")
    thickness_sweep = []
    for ds_mm in [2.0, 4.0, 6.0]:
        r = solve_finite_plate_halbach(W_p=0.40, d_s=ds_mm * 1e-3, freq_Hz=150.0, B_peak=0.14)
        r.pop("_Ks_mag"); r.pop("_xs")
        thickness_sweep.append(r)

    print("[Track B2/Halbach] 3. Running 60s Joule thermal transient across 2, 4, 6 mm Al6061...")
    thermal_2 = simulate_60s_thermal_transient(W_p=0.40, d_s=0.002, B_peak=0.14)
    thermal_4 = simulate_60s_thermal_transient(W_p=0.40, d_s=0.004, B_peak=0.14)
    thermal_6 = simulate_60s_thermal_transient(W_p=0.40, d_s=0.006, B_peak=0.14)
    print(f"  60s dT: 2mm=+{thermal_2['delta_T_60s_K']:.1f}K (+{thermal_2['power_droop_pct']:.1f}% P/F), "
          f"4mm=+{thermal_4['delta_T_60s_K']:.1f}K (+{thermal_4['power_droop_pct']:.1f}% P/F), "
          f"6mm=+{thermal_6['delta_T_60s_K']:.1f}K (+{thermal_6['power_droop_pct']:.1f}% P/F)")

    print("[Track B2/Halbach] 4. Computing 6-DOF heave, pitch/roll, and lateral stability (flat vs 25 mm 45-deg rim)...")
    dh_vals = [-0.003, -0.0015, 0.0, 0.0015, 0.003, 0.006]
    heave_curve = []
    for dh in dh_vals:
        r = solve_finite_plate_halbach(W_p=0.40, d_s=0.004, freq_Hz=150.0, B_peak=0.14, dh=dh, N_g=80)
        heave_curve.append({"gap_mm": (H0 + dh) * 1e3, "F_lift_N": r["F_lift_N"]})
    k_heave = -(heave_curve[3]["F_lift_N"] - heave_curve[1]["F_lift_N"]) / 0.003

    pitch_vals = [-0.03, -0.015, 0.0, 0.015, 0.03]
    pitch_curve = []
    for pr in pitch_vals:
        r = solve_finite_plate_halbach(W_p=0.40, d_s=0.004, freq_Hz=150.0, B_peak=0.14, pitch_rad=pr, N_g=80)
        pitch_curve.append({"pitch_mrad": pr * 1e3, "tau_pitch_Nm": r["tau_pitch_Nm"]})
    k_pitch = -(pitch_curve[3]["tau_pitch_Nm"] - pitch_curve[1]["tau_pitch_Nm"]) / 0.030

    dx_vals = [0.0, 0.02, 0.04, 0.06, 0.08]
    lat_flat, lat_rim = [], []
    for dx_o in dx_vals:
        rf = solve_finite_plate_halbach(W_p=0.36, d_s=0.004, freq_Hz=150.0, B_peak=0.14, dx_off=dx_o, rim_width_m=0.0, N_g=80)
        rr = solve_finite_plate_halbach(W_p=0.36, d_s=0.004, freq_Hz=150.0, B_peak=0.14, dx_off=dx_o, rim_width_m=0.025, N_g=80)
        lat_flat.append({"dx_mm": dx_o * 1e3, "F_lat_N": rf["F_lat_N"]})
        lat_rim.append({"dx_mm": dx_o * 1e3, "F_lat_N": rr["F_lat_N"]})

    print("[Track B2/Halbach] 5. Computing coreless G10 Litz stator I^2 R thermal budget (5 s burst & 77 K LN2)...")
    w400_ref = [w for w in width_sweep if abs(w["W_p_m"] - 0.40) < 1e-6][0]
    stator_th = compute_stator_litz_thermal_budget(B_peak=0.14, freq_Hz=150.0, P_sheet_W=w400_ref["P_sheet_W"])
    air_s = stator_th["air_backed_coreless"]
    fe_s = stator_th["back_iron_yoked"]
    print(f"  Air-backed G10: P_Cu(293K)={air_s['P_cu_293K_W']:.0f} W (dT/dt={air_s['dT_Cu_dt_293K_K_s']:.2f} K/s, 5s burst=+{air_s['delta_T_5s_burst_K']:.1f} K) | 77K LN2: P_Cu={air_s['P_cu_77K_LN2_W']:.0f} W ({air_s['ln2_boiloff_g_s']:.2f} g/s)")
    print(f"  Back-iron G10 : P_Cu(293K)={fe_s['P_cu_293K_W']:.0f} W (5s burst=+{fe_s['delta_T_5s_burst_K']:.1f} K) | 77K LN2: P_Cu={fe_s['P_cu_77K_LN2_W']:.0f} W ({fe_s['ln2_boiloff_g_s']:.2f} g/s)")

    out_data = {
        "rig_params": {
            "D_c_m": 2.0 * R_C,
            "h0_mm": H0 * 1e3,
            "B_peak_T": 0.14,
            "freq_Hz": 150.0,
            "sigma_Al6061_20C_S_m": SIGMA_AL6061,
        },
        "width_sweep_4mm": width_sweep,
        "thickness_sweep_400mm": thickness_sweep,
        "single_chirality_yaw_Nm": single_ch["tau_z_Nm"],
        "thermal_60s": {
            "al_2mm": thermal_2,
            "al_4mm": thermal_4,
            "al_6mm": thermal_6,
        },
        "stator_thermal_budget": stator_th,
        "stability_6dof": {
            "k_heave_N_m": k_heave,
            "k_pitch_Nm_rad": k_pitch,
            "heave_curve": heave_curve,
            "pitch_curve": pitch_curve,
            "lateral_flat_plate": lat_flat,
            "lateral_upturned_rim_25mm": lat_rim,
        },
        "elapsed_seconds": time.time() - t0,
    }

    out_file = out_res / "halbach_3d_finite_plate.json"
    out_file.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[Track B2/Halbach] Saved {out_file} in {out_data['elapsed_seconds']:.2f}s")
    print(f"  k_heave={k_heave:.1f} N/m | k_pitch={k_pitch:.1f} N*m/rad | Flat F_lat(60mm)={lat_flat[3]['F_lat_N']:+.2f} N vs Rim F_lat(60mm)={lat_rim[3]['F_lat_N']:+.2f} N")


if __name__ == "__main__":
    main()
