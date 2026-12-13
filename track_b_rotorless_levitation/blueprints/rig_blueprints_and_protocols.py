#!/usr/bin/env python3
"""
Benchtop Test-Rig Blueprints, Instrumentation Protocols, Itemized BOMs, Falsification
Thresholds, and 300-DPI Publication Figures for Track B (MON-08B):
  - Prototype B1: 0.25 m Dual-Chirality Bessel-Halbach Rig over 2-6 mm Al6061-T6
                  (with 5 s steady-state burst protocol & 77 K LN2 stator cryobath option)
  - Prototype B2: 20 x 20 cm 5-Stage Active +11 kV Split-Collector (+15 K PTC Heated,
                  PTFE-Ribbed) NACA-0012 Vapor-Quench 20 nm Nanocluster EAD Cell
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solvers"))
from ead_2d_naca_streamer import WireToNaca2DSolver, L_GAP, C_AIR, H_Y
from halbach_3d_finite_plate import solve_finite_plate_halbach

COL_BASALT = "#0C0D10"
COL_GOLD = "#B87814"
COL_BRONZE = "#A96B08"
COL_EMERALD = "#2B7A50"
COL_VERMILION = "#E05A3A"
COL_SLATE = "#525866"
COL_BG = "#FBF9F5"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.edgecolor": COL_BASALT,
    "axes.linewidth": 0.9,
    "xtick.color": COL_BASALT,
    "ytick.color": COL_BASALT,
})


def build_blueprints_and_bom(ead: Dict[str, Any], halbach: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble CAD specs, instrumentation, BOMs, and sharp pass/fail falsification thresholds."""
    st_th = halbach["stator_thermal_budget"]["air_backed_coreless"]
    b1_spec = {
        "name": "Prototype B1: 0.25 m Dual-Chirality Bessel-Halbach Benchtop Rig",
        "stator_outer_diameter_m": 0.250,
        "coil_architecture": "Concentric counter-rotating (+m=2, w) + (-m=2, w) Litz-wire Halbach planar stator (G10/FR4 coreless former, B_peak = 0.14 T at h0 = 10 mm)",
        "drive_electronics": "Dual 3-phase SiC MOSFET inverter (10 kHz PWM, 48-96 V DC bus, f = 40-300 Hz phase-locked)",
        "reaction_plates": "400 x 400 mm Al6061-T6 plates (d_s = 2.0, 4.0, 6.0 mm) with interchangeable 25 mm 45-deg upturned perimeter rim",
        "stator_thermal_protocols": {
            "ambient_293K_5s_burst": f"5.0 s steady-state burst (750 cycles at 150 Hz); P_Cu = {st_th['P_cu_293K_W']:.0f} W, dT/dt = {st_th['dT_Cu_dt_293K_K_s']:.2f} K/s, delta_T_5s = +{st_th['delta_T_5s_burst_K']:.1f} K",
            "cryogenic_77K_LN2_option": f"77 K LN2 bath immersion (7.84x lower rho_Cu); P_Cu = {st_th['P_cu_77K_LN2_W']:.0f} W, LN2 boil-off = {st_th['ln2_boiloff_g_s']:.2f} g/s for continuous 60 s runs",
        },
        "instrumentation": [
            "ATI / JR3 6-axis strain-gauge load cell (Fz <= 2000 N, tau_z <= 50 N*m, 1 kHz)",
            "FLIR A325sc / E8 IR thermography camera + 4x Type-K plate thermocouples + stator RTD",
            "3-axis Hall probe array (1 mm gap) + Yokogawa WT1800 precision power analyzer",
            "Laser triangulation gap sensor (10 um resolution)",
        ],
        "falsification_thresholds": {
            "P1_thin_sheet_invariant": "Measured P_sheet / F_lift on Wp=0.40 m Al6061 (2, 4, 6 mm) must stay within <= +5% of 2/(mu0*sigma*d_s) across 60-250 Hz (FALSIFIED if > +15% anomalous loss).",
            "P2_yaw_cancellation": "Dual-chirality residual |tau_z| must drop >= 100x below single-chirality yaw torque (FALSIFIED if |tau_z| > 0.5 N*m at 500 N lift).",
            "P3_thermal_droop": "5 s burst stator dT_Cu/dt and 60 s plate d(P/F)/dt must match I^2 R + alpha_T = 0.0039 K^-1 within +-10%.",
            "P4_rim_stabilization": "25 mm 45-deg upturned rim must flip lateral stiffness from negative (flat plate) to restoring F_lat < 0 at dx = +40 mm.",
        },
        "bom": [
            {"item": "B1-01", "description": "0.25 m coreless CNC G10 stator + 1800-strand Litz windings (+m=2 / -m=2)", "qty": 1, "total_usd": 2400},
            {"item": "B1-02", "description": "Dual 3-phase SiC inverter + isolated gate drivers + DC link", "qty": 2, "total_usd": 1900},
            {"item": "B1-03", "description": "400x400 mm Al6061-T6 plates (2, 4, 6 mm) + 45-deg rimmed tray", "qty": 4, "total_usd": 680},
            {"item": "B1-04", "description": "6-axis load cell + DAQ + laser gap sensor + IR/thermocouples", "qty": 1, "total_usd": 4200},
            {"item": "B1-05", "description": "Open-cell G10/PTFE 77 K LN2 stator cryobath trough option (7.84x lower rho_Cu)", "qty": 1, "total_usd": 450},
        ],
    }
    b1_spec["total_bom_usd"] = sum(x["total_usd"] for x in b1_spec["bom"])

    b2_spec = {
        "name": "Prototype B2: 20 x 20 cm 5-Stage Active Heated Split-Collector Nanocluster EAD Cell",
        "duct_cross_section_m2": 0.040,
        "duct_dimensions_mm": [200.0, 200.0, 180.0],
        "stage_geometry": {
            "N_stages": 5,
            "stage_pitch_mm": 27.0,
            "collector_pitch_mm": 13.0,
            "n_collectors_total": 75,
            "emitter_wire": "50 um diameter stainless/tungsten wire, 13.0 mm pitch, +/-18-21 kV bipolar",
            "collector_airfoil": "NACA-0012 (c = 15.0 mm, r_LE = 237.9 um): +9.60 kV HV-divider-tapped conductive guard cap (xi in [0, 0.12]) + 10.80 mm grooved virgin PTFE isolation body (xi in (0.12, 0.84), eps_r=2.1) housing hermetically encapsulated grading + +15 K PTC heater spine (1,350 W rated across 902 W forced convection + ~80 W vaporization, 30 kV ferrite-isolated) + 0 V aft Al trailing wedge",
            "gap_L_mm": 12.0,
        },
        "aerosol_seeder": "Heated evaporation-condensation vapor-quench 20 nm nanocluster generator (or Taylor-cone electrospray array, 0.24 g/s water feed, St=3.74e-5), replacing falsified 2.4 MHz ultrasonic nebulizer (Lang d=2.32-2.80 um, St=0.0311 on c=15 mm)",
        "instrumentation": [
            "16-port Setra/Sensirion differential micromanometer rake (+/-500 Pa, 0.1 Pa resolution)",
            "Inline TSI SMPS / DMA + Faraday-cup aerosol electrometer (verifying mu_d in [1.0e-7, 5.0e-7] m^2/Vs)",
            "1-axis precision strain load cell + Pitot-static velocity rake (18.26 m/s blower baseline)",
            "254 nm UV-photometric O3 analyzer + 200 MHz HV current probe (streamer pulse counter)",
        ],
        "falsification_thresholds": {
            "P1_mobility_lock": "Inline DMA + Faraday cup must verify charged-nanocluster mobility mu_d in [1.0e-7, 5.0e-7] m^2/Vs (FALSIFIED if mu_d > 5e-6 m^2/Vs due to free-ion slip or Lang micron-droplet flooding).",
            "P2_break_mit_ceiling": "5-stage active split-collector cell must achieve net Delta_p >= 60 Pa (>= 12.0 Pa/stage) at <= 22 kV without streamer runaway (FALSIFIED if net Delta_p < 40 Pa or 8.0 Pa/stage).",
            "P3_bare_vs_split_delta": "+9.60 kV guard cap + 10.80 mm grooved virgin PTFE body + 1,350 W (+15 K) PTC heater must delay cathode back-corona onset by >= +7.5 kV (from 12.5 kV to >= 20.0 kV) and achieve >= 3.0x peak net stage pressure (17.38 vs. 5.38 Pa/stage) vs. bare-metal 15 mm NACA-0012 control with zero PTFE surface flashover (K_rib < 1.0).",
            "P4_transmission": "5-stage downstream Faraday-cup transmission must exceed 75% (impaction <= 5.5%/stage).",
        },
        "bom": [
            {"item": "B2-01", "description": "200x200 mm optically clear polycarbonate + PTFE-lined 5-stage wind tunnel duct", "qty": 1, "total_usd": 1150},
            {"item": "B2-02", "description": "75x Wire-EDM split 15 mm NACA-0012 collectors (+9.6 kV guard cap, 10.8 mm grooved PTFE body, 1.35 kW HV-isolated PTC heaters)", "qty": 75, "total_usd": 2850},
            {"item": "B2-03", "description": "Bipolar +/-30 kV, 10 mA Spellman-class HV supplies + 10 MOhm ballast resistors", "qty": 2, "total_usd": 3400},
            {"item": "B2-04", "description": "Heated vapor-quench 20 nm nanocluster generator / electrospray head + blower + O3 scrubber", "qty": 1, "total_usd": 1850},
            {"item": "B2-05", "description": "16-ch micromanometer array + inline DMA/Faraday-cup electrometer + Pitot rake", "qty": 1, "total_usd": 2800},
        ],
    }
    b2_spec["total_bom_usd"] = sum(x["total_usd"] for x in b2_spec["bom"])

    return {
        "prototype_B1_halbach": b1_spec,
        "prototype_B2_ead": b2_spec,
        "combined_benchtop_bom_usd": b1_spec["total_bom_usd"] + b2_spec["total_bom_usd"],
    }


def make_figures(ead: Dict[str, Any], halbach: Dict[str, Any], bp: Dict[str, Any], out_fig: Path) -> None:
    out_fig.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: 2D EAD Field, Streamlines & Mitigation of MIT 2.6 Pa/stage Gap ---
    solver = WireToNaca2DSolver(refine_factor=1.0)
    bare_f = solver.solve_nanocluster_stage(20.0e3, 1.44e-3, active_split=False, track_droplets=True, return_fields=True)
    split_f = solver.solve_nanocluster_stage(20.0e3, 1.44e-3, active_split=True, V_guard=9.60e3, track_droplets=True, return_fields=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) 2D |E(x,y)| comparison split top=Bare Metal, bottom=Active +9.6 kV Split Collector
    ax = axes[0]
    xg = bare_f["_fields"]["x_grid"] * 1e3
    yg = bare_f["_fields"]["y_grid"] * 1e3
    Eb = np.clip(bare_f["_fields"]["Emag"] * 1e-6, 0.0, 14.0)
    Eg = np.clip(split_f["_fields"]["Emag"] * 1e-6, 0.0, 14.0)
    X_mm, Y_mm = np.meshgrid(xg, yg, indexing="ij")
    pcm = ax.pcolormesh(X_mm, Y_mm, Eb, shading="auto", cmap="magma", vmin=0.0, vmax=12.0)
    ax.pcolormesh(X_mm, -Y_mm, Eg, shading="auto", cmap="magma", vmin=0.0, vmax=12.0)
    # Draw 15 mm NACA-0012 outline
    xi_p = np.linspace(0.0, 1.0, 120)
    yt_p = 5.0 * 0.12 * 15.0 * (0.2969 * np.sqrt(xi_p) - 0.1260 * xi_p - 0.3516 * xi_p**2 + 0.2843 * xi_p**3 - 0.1036 * xi_p**4)
    ax.fill_between(12.0 + 15.0 * xi_p, -yt_p, yt_p, color="#D8DCE3", edgecolor="white", linewidth=0.9, zorder=5)
    for tr in split_f["_fields"]["traj_sample"]:
        tx = [p[0] * 1e3 for p in tr]
        ty = [-p[1] * 1e3 for p in tr]
        ax.plot(tx, ty, color="#48E5C2", linewidth=0.9, alpha=0.9, zorder=6)
    ax.axhline(0.0, color="white", linestyle="--", linewidth=0.7)
    ax.text(1.0, 4.7, f"Bare Metal Nose\n($E_{{\\mathrm{{nose}}}}={bare_f['E_nose_MV_m']:.1f}$ MV/m)", color="white", fontsize=6.9, fontweight="bold")
    ax.text(1.0, -5.8, f"Active +9.6 kV Cap + 10.8 mm PTFE\n($E_{{\\mathrm{{rib,pk}}}}={split_f['E_rib_peak_MV_m']:.1f}$ MV/m, $K_{{\\mathrm{{rib}}}}={split_f['K_rib']:.2f}$)", color="#48E5C2", fontsize=6.7, fontweight="bold")
    ax.set_xlim(-1.0, 28.5)
    ax.set_ylim(-6.5, 6.5)
    ax.set_xlabel(r"$x$ [mm] (Emitter $x=0 \to$ NACA-0012 $c=15$ mm)")
    ax.set_ylabel(r"$y$ [mm]")
    ax.set_title("(a) 2D FVM $|E|$ & 20 nm Droplet Paths (20 kV)")
    fig.colorbar(pcm, ax=ax, label=r"$|E|$ [MV/m]", fraction=0.046, pad=0.03)

    # (b) dp_net vs V0 across MIT molecular, bare-metal nanocluster, and active split-collector nanocluster
    ax = axes[1]
    mit = ead["mit_molecular_ion_sweep"]
    bare = ead["bare_metal_nanocluster_sweep"]
    split = ead["active_split_collector_sweep"]
    ax.plot([m["V_kV"] for m in mit], [m["dp_net_Pa"] for m in mit], "s--", color=COL_SLATE, lw=1.3, label="MIT Mol. Ion (Bare Metal)")
    bare_safe = [b for b in bare if not b["back_corona_triggered"]]
    bare_post = [b for b in bare if b["back_corona_triggered"]]
    ax.plot([b["V_kV"] for b in bare_post], [b["dp_net_Pa"] for b in bare_post], "o:", color=COL_VERMILION, alpha=0.45, lw=1.1, label="Bare Metal (Post-Breakdown)")
    bare_cap = bare_f["dp_net_Pa"]
    bare_safe_val = max([b["dp_net_Pa"] for b in bare if not b["back_corona_triggered"]])
    ax.plot([b["V_kV"] for b in bare_safe], [b["dp_net_Pa"] for b in bare_safe], "X", color=COL_VERMILION, markersize=9, zorder=7, label=f"Bare-Metal Back-Corona Cap ({bare_safe_val:.2f} Pa)")
    ax.plot([g["V_kV"] for g in split], [g["dp_net_Pa"] for g in split], "^-", color=COL_EMERALD, lw=1.7, zorder=6, label="Nanocluster (+9.6 kV Split 15 mm)")
    ax.axhline(2.6, color=COL_SLATE, linestyle=":", lw=1.0, label="MIT Benchmark (2.6 Pa/st)")
    ax.axhspan(12.0, 15.0, color=COL_GOLD, alpha=0.16, label="Target Band (12-15 Pa/st)")
    ax.set_xlabel(r"Emitter Voltage $V_0$ [kV]")
    ax.set_ylabel(r"Net Stage Pressure $\Delta p_{\mathrm{net}}$ [Pa/stage]")
    ax.set_title("(b) Closing the MIT 2.6 Pa/stage Gap")
    ax.set_ylim(0.0, 42.0)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white")
    ax.grid(True, alpha=0.25)

    # (c) Collector Townsend integral K_coll & 5-stage transmission
    ax = axes[2]
    ax.plot([m["V_kV"] for m in mit], [m["K_coll"] for m in mit], "s--", color=COL_SLATE, lw=1.3, label="MIT Mol. Ion $K_{\\mathrm{coll}}$")
    ax.plot([b["V_kV"] for b in bare], [b["K_coll"] for b in bare], "o-", color=COL_VERMILION, lw=1.4, label="Bare Metal $K_{\\mathrm{coll}}$")
    ax.plot([g["V_kV"] for g in split], [g["K_coll"] for g in split], "^-", color=COL_EMERALD, lw=1.6, label="Active Split $K_{\\mathrm{coll}}$")
    ax.plot([g["V_kV"] for g in split], [g["K_rib"] for g in split], "d-", color=COL_GOLD, lw=1.4, label="PTFE Surface $K_{\\mathrm{rib}}$ ($\\approx 0$)")
    ax.axhline(4.62, color=COL_BRONZE, linestyle="--", lw=1.1, label="Back-Corona ($K=4.62$)")
    ax.axhline(18.4, color=COL_BASALT, linestyle="-.", lw=1.1, label="Streamer ($K=18.4$)")
    ax.set_xlabel(r"Emitter Voltage $V_0$ [kV]")
    ax.set_ylabel(r"Collector Townsend Integral $K_{\mathrm{coll}}$")
    ax.set_title("(c) Cathode Back-Corona & Streamer Margin")
    ax.set_ylim(0.0, 22.0)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_fig / "fig1_ead_2d_naca_streamer_gap.pdf")
    fig.savefig(out_fig / "fig1_ead_2d_naca_streamer_gap.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: 3D Finite-Plate Halbach Eddy Currents, Thermal Droop & 6-DOF Stability ---
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Sheet eddy current map on 0.40 m plate
    ax = axes[0]
    r_map = solve_finite_plate_halbach(W_p=0.40, d_s=0.004, freq_Hz=150.0, B_peak=0.14, N_g=96)
    xs_mm = r_map["_xs"] * 1e3
    X_p, Y_p = np.meshgrid(xs_mm, xs_mm, indexing="ij")
    K_kA = r_map["_Ks_mag"] * 1e-3
    pcm2 = ax.pcolormesh(X_p, Y_p, K_kA, shading="auto", cmap="inferno")
    ax.add_patch(patches.Rectangle((-200, -200), 400, 400, fill=False, edgecolor="white", lw=1.2, ls="--"))
    ax.add_patch(patches.Circle((0, 0), 125, fill=False, edgecolor="#48E5C2", lw=1.0, ls=":"))
    ax.set_xlim(-240, 240); ax.set_ylim(-240, 240)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [mm]")
    ax.set_ylabel(r"$y$ [mm]")
    ax.set_title(r"(a) 3D Finite-Plate $|\mathbf{K}_s|$ ($W_p=0.40$ m)")
    fig.colorbar(pcm2, ax=ax, label=r"$|\mathbf{K}_s|$ [kA/m]", fraction=0.046, pad=0.03)

    # (b) Finite-width P/F vs W_p/D_c & 60s thermal droop inset/curves
    ax = axes[1]
    ws = halbach["width_sweep_4mm"]
    ax.plot([w["W_p_m"] / 0.25 for w in ws], [w["P_over_F_W_N"] for w in ws], "o-", color=COL_BRONZE, lw=1.5, label="3D Finite Plate (4 mm Al6061)")
    ax.axhline(ws[0]["inf_sheet_P_over_F_W_N"], color=COL_EMERALD, ls="--", lw=1.3, label=f"Infinite Sheet ({ws[0]['inf_sheet_P_over_F_W_N']:.2f} W/N)")
    ax.set_xlabel(r"Plate-to-Coil Width Ratio $W_p / D_c$")
    ax.set_ylabel(r"Specific Power $P_{\mathrm{sheet}} / F_{\mathrm{lift}}$ [W/N]")
    ax.set_title("(b) Finite-Edge Loss & Stator $I^2R$ Budget")
    st_th = halbach["stator_thermal_budget"]["air_backed_coreless"]
    ax.text(
        1.56, 17.3,
        f"Litz Stator $I^2R$:\n293 K: {st_th['P_cu_293K_W']:.0f} W (+{st_th['delta_T_5s_burst_K']:.1f} K / 5 s)\n77 K LN2: {st_th['P_cu_77K_LN2_W']:.0f} W ({st_th['ln2_boiloff_g_s']:.2f} g/s)",
        fontsize=6.9, color=COL_BASALT,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=COL_BG, edgecolor=COL_SLATE, lw=0.7),
    )
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax.grid(True, alpha=0.25)

    # (c) Lateral restoring force (flat vs 25 mm 45-deg upturned rim) + 60s thermal inset
    ax = axes[2]
    st = halbach["stability_6dof"]
    lf = st["lateral_flat_plate"]
    lr = st["lateral_upturned_rim_25mm"]
    ax.plot([p["dx_mm"] for p in lf], [p["F_lat_N"] for p in lf], "o--", color=COL_VERMILION, lw=1.4, label="Flat Plate (Edge-Spill Unstable)")
    ax.plot([p["dx_mm"] for p in lr], [p["F_lat_N"] for p in lr], "^-", color=COL_EMERALD, lw=1.6, label="25 mm 45-deg Upturned Rim (Stable)")
    ax.axhline(0.0, color=COL_BASALT, lw=0.8)
    ax.set_xlabel(r"Lateral Offset $\Delta x$ [mm] ($W_p=0.36$ m)")
    ax.set_ylabel(r"Lateral Force $F_x$ [N] ($F_x < 0$ Restoring)")
    ax.set_title(f"(c) 6-DOF Lateral Stability ($k_z={st['k_heave_N_m']/1e3:.1f}$ kN/m)")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_fig / "fig2_halbach_3d_finite_plate_stability.pdf")
    fig.savefig(out_fig / "fig2_halbach_3d_finite_plate_stability.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: Dual Benchtop Hardware Blueprints (Prototypes B1 & B2) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    fig.patch.set_facecolor(COL_BG)

    # Prototype B1 schematic
    ax = axes[0]
    ax.set_facecolor(COL_BG)
    ax.set_xlim(-240, 240); ax.set_ylim(-90, 150)
    ax.axis("off")
    # Upturned rim Al6061 plate
    ax.plot([-200, -175, 175, 200], [25, 0, 0, 25], color=COL_SLATE, lw=4.0, label="Al6061 Plate + 45-deg Rim")
    # Stator at h=10 mm
    ax.add_patch(patches.Rectangle((-125, 10), 250, 24, facecolor=COL_GOLD, edgecolor=COL_BASALT, lw=1.3, alpha=0.85))
    ax.text(0, 22, "0.25 m Dual-Chirality Bessel-Halbach Stator", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    # 6-axis load cell & pylon
    ax.add_patch(patches.Rectangle((-48, 55), 96, 28, facecolor=COL_EMERALD, edgecolor=COL_BASALT, lw=1.1, alpha=0.9))
    ax.text(0, 69, "6-Axis Load Cell", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
    ax.plot([0, 0], [34, 55], color=COL_BASALT, lw=3.0)
    ax.plot([-160, 160], [115, 115], color=COL_BASALT, lw=2.5)
    ax.plot([0, 0], [83, 115], color=COL_BASALT, lw=3.0)
    ax.text(0, 130, "Prototype B1: 0.25 m Bessel-Halbach 6-DOF Rig", ha="center", fontsize=9.2, fontweight="bold", color=COL_BASALT)
    ax.text(0, -39, "400x400 mm Al6061 (2, 4, 6 mm) | 5 s Burst (750 cyc @ 150 Hz)\nOpt. 77 K LN2 Bath (140 W) | Gate: P/F within +5% & |tau_z| < 0.5 N*m",
            ha="center", fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=COL_SLATE))

    # Prototype B2 schematic
    ax = axes[1]
    ax.set_facecolor(COL_BG)
    ax.set_xlim(-52, 202); ax.set_ylim(-50, 120)
    ax.axis("off")
    # Duct walls
    ax.add_patch(patches.Rectangle((0, 0), 150, 75, facecolor="white", edgecolor=COL_BASALT, lw=1.5))
    # 5 stages
    for st_i in range(5):
        x_w = 22 + st_i * 25
        for y_w in [15, 37.5, 60]:
            ax.plot(x_w, y_w, "o", color=COL_VERMILION, markersize=3.5)
            ax.add_patch(patches.Polygon([[x_w+12, y_w], [x_w+14, y_w+2.2], [x_w+18, y_w], [x_w+14, y_w-2.2]],
                                         closed=True, facecolor=COL_EMERALD, edgecolor=COL_BASALT, lw=0.6))
    ax.annotate("", xy=(0, 37.5), xytext=(-26, 37.5), arrowprops=dict(arrowstyle="->", color=COL_GOLD, lw=2.2))
    ax.text(-50, 48, "18.3 m/s Air\n+ Vapor-Quench\n20 nm Mist", fontsize=6.8, color=COL_BRONZE, fontweight="bold")
    ax.annotate("", xy=(174, 37.5), xytext=(152, 37.5), arrowprops=dict(arrowstyle="->", color=COL_EMERALD, lw=2.2))
    ax.text(153, 48, "Inline DMA / Faraday\n+ O3 Scrubber", fontsize=7.0, color=COL_EMERALD, fontweight="bold")
    ax.text(75, 96, "Prototype B2: 20x20 cm 5-Stage Heated Split-Collector EAD Cell", ha="center", fontsize=9.2, fontweight="bold", color=COL_BASALT)
    ax.text(75, -30, "15 mm NACA-0012 (+9.6 kV Cap + 10.8 mm PTFE + 1.35 kW PTC)\nPass Gate: Delta_p_net >= 60 Pa (>= 12 Pa/st) & K_rib < 1.0",
            ha="center", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=COL_SLATE))

    fig.tight_layout()
    fig.savefig(out_fig / "fig3_prototypes_b1_b2_blueprints.pdf")
    fig.savefig(out_fig / "fig3_prototypes_b1_b2_blueprints.png", dpi=300)
    plt.close(fig)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    ead = json.loads((base / "results" / "ead_2d_naca_validation.json").read_text(encoding="utf-8"))
    halbach = json.loads((base / "results" / "halbach_3d_finite_plate.json").read_text(encoding="utf-8"))
    bp = build_blueprints_and_bom(ead, halbach)
    (base / "results" / "prototypes_b1_b2_blueprints.json").write_text(json.dumps(bp, indent=2), encoding="utf-8")
    make_figures(ead, halbach, bp, base / "figures")
    print("[Track B] Generated prototypes_b1_b2_blueprints.json and Figures 1-3 (PDF+PNG).")


if __name__ == "__main__":
    main()
