#!/usr/bin/env python3
"""
CAD-Ready Dimensional Blueprints, GD&T Tolerances, Itemized Commercial BOM, and 300-DPI
Publication Figures for Track A (MON-08A): Ex-Vacuum Pure-W Split-Hemisphere Newton-Null
Cavity surrounding a Sealed Concentric Spherical UHV Lollipop Cell.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as mticker
import numpy as np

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


def build_cad_bom_data() -> Dict[str, Any]:
    """Return complete CAD-ready dimensions, GD&T callouts, and itemized BOM."""
    cad_specs = {
        "cavity_hemispheres": {
            "quantity": 2,
            "material": "99.95% Pure HIPped Sintered Tungsten (ASTM B777-free, NO W-Ni-Fe)",
            "architecture": "Ex-vacuum 3-port + split north-pole collar assembly around sealed UHV cell",
            "R_in_mm": 25.000,
            "R_out_mm": 65.000,
            "radial_sphericity_tol_um": 2.0,
            "concentricity_tol_um": 2.0,
            "equatorial_mating_flatness_um": 1.5,
            "static_seam_gap_max_um": 20.0,
            "split_collar_seam_max_um": 15.0,
            "remate_repeatability_spec_um": 0.10,
            "remate_metrology": "Wrung optical-flat mating lands + 3 differential capacitive seam-gap sensors (delta_g_remate <= +-0.10 um per cradle re-clamp)",
            "orthogonal_clearance_ports": "3x phi 10.00 mm (+x, +y, +z) clearing phi 3.6 mm UHV stalk + X0=3.0 mm triad stroke",
            "density_homogeneity_spec": "delta_rho / rho <= 1e-4 (ultrasonic + Archimedes verified)",
            "surface_finish_Ra_um": 0.20,
            "mass_total_kg": 20.64,
        },
        "uhv_lollipop_cell": {
            "geometry": "Stationary concentric spherical fused-silica (SiO2) / Ti-6Al-4V UHV cell + 500 nm inner Au Faraday film",
            "R_cell_in_mm": 19.50,
            "R_cell_out_mm": 21.00,
            "wall_thickness_mm": 1.50,
            "zoelly_buckling_safety_factor": 4569,
            "neck_stalk_OD_mm": 3.60,
            "external_air_gap_to_W_mm": 4.00,
            "vacuum_pressure_Pa": 1.0e-8,
            "pumping": "2 L/s appendage ion + NEG getter pump at top of neck stalk (UHV never broken during 3-cradle re-indexing)",
            "patch_potential_max_mV_rms": 5.0,
        },
        "kinematic_3axis_cradle": {
            "geometry": "Ex-vacuum Precision-ground Invar-36 Cubic Indexing Frame",
            "outer_envelope_mm": [152.0, 152.0, 152.0],
            "mounting_pads": "3-axis orthogonal Maxwell kinematic vee-grooves + 6 mm Si3N4 balls",
            "angular_orthogonality_arcsec": 2.0,
            "repeatability_um": 0.5,
            "translation_stage": "Ex-vacuum counterbalanced linear stage + 10 nm optical encoder (X0 = 3.000 mm along (1,1,1)/sqrt(3), 2f = 1.0 mHz)",
        },
        "proof_sphere_and_flexure": {
            "proof_sphere_material": "Grade-3 Pure W or 90Au-10Pt Non-Magnetic Sphere (sealed inside UHV cell)",
            "R_test_mm": 8.000,
            "sphericity_tol_um": 0.5,
            "proof_mass_g": 41.28,
            "suspension": "Counterbalanced Monolithic SiO2 Torsion-Flexure (f0 = 0.020 Hz, Q_300K >= 5e5, Q_4K >= 2e6)",
            "readout": "Dual-channel homodyne quadrature laser interferometer (0.2 pm/rtHz at 1 mHz) + electrostatic dither (A_probe = 1.50 mm)",
        },
        "compact_magnetic_thermal_enclosure": {
            "magnetic_shield": "Compact tabletop dual-layer 1.5 mm Mu-Metal cylinder (B_dc < 5 nT, dB_2f < 10 pT)",
            "thermal_shield": "3-stage nested Al6061 radiation shield, dT_2f <= 10 uK",
        },
    }

    bom = [
        {"item": "A-01", "subsystem": "Source Mass", "description": "2x CNC-ground & precision-lapped 99.95% pure HIPped W hemispheres + split north collar (Rin=25mm, Rout=65mm, +-2um, 3x phi 10mm ports)", "qty": 2, "unit_usd": 14000, "total_usd": 28000},
        {"item": "A-02", "subsystem": "Test Mass", "description": "Grade-3 16.000 mm diameter non-magnetic W/Au-Pt proof sphere (+-0.5um)", "qty": 1, "unit_usd": 650, "total_usd": 650},
        {"item": "A-03", "subsystem": "Oscillator", "description": "Laser-machined monolithic fused-silica (SiO2) dual-flexure stage + Au mirror (sealed in UHV)", "qty": 2, "unit_usd": 1400, "total_usd": 2800},
        {"item": "A-04", "subsystem": "Indexing", "description": "Ex-vacuum Invar-36 3-axis cradle + wrung optical-flat lands + 3x capacitive seam sensors (+-0.10 um)", "qty": 1, "unit_usd": 3500, "total_usd": 3500},
        {"item": "A-05", "subsystem": "Modulator", "description": "Ex-vacuum counterbalanced linear translation stage (6 mm stroke, 10 nm optical encoder)", "qty": 1, "unit_usd": 2600, "total_usd": 2600},
        {"item": "A-06", "subsystem": "UHV Cell", "description": "Concentric spherical fused-silica/Ti UHV lollipop cell (R=19.5-21.0mm, inner Au film, 2 L/s ion+NEG pump, 10^-8 Pa) + UV LED", "qty": 1, "unit_usd": 3400, "total_usd": 3400},
        {"item": "A-07", "subsystem": "Readout", "description": "Homodyne quadrature laser interferometer + UHV optical window", "qty": 1, "unit_usd": 5200, "total_usd": 5200},
        {"item": "A-08", "subsystem": "Env Control", "description": "Compact tabletop dual Mu-Metal shield + 3-stage nested Al6061 thermal PID enclosure", "qty": 1, "unit_usd": 2900, "total_usd": 2900},
    ]
    total_usd = sum(b["total_usd"] for b in bom)
    phase0_cu_usd = 3200
    phase0_total_usd = total_usd - 28000 + phase0_cu_usd
    return {
        "cad_specifications": cad_specs,
        "bill_of_materials": bom,
        "total_benchtop_300K_bom_usd": total_usd,
        "cryo_4K_upgrade_delta_usd": 18500,
        "phase0_calibration_option": {
            "item": "A-00",
            "description": "Single-point diamond-turned OFHC Copper (99.99% Cu) split-hemisphere calibration shell (+-2 um, 9.61 kg)",
            "unit_usd": phase0_cu_usd,
            "phase0_commissioning_total_usd": phase0_total_usd,
        },
    }


def make_figures(data: Dict[str, Any], cad_bom: Dict[str, Any], out_fig: Path) -> None:
    out_fig.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: 4-Protocol Comparison & 24-Run MC Newtonian Trace Suppression ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) 4-protocol Signal-to-Newtonian-Leakage at lam=10mm, |a_H|=2.5e-4
    ax = axes[0]
    p12 = data["protocols_10mm"]["A1_A2"]
    p3 = data["protocols_10mm"]["A3_rotor"]
    p4 = data["protocols_10mm"]["A4_trace_canonical"]
    labels = ["A1\nGap Open", "A2\nOctupole\n+Trim", "A3\nY22 Rotor\n3-Stop", "A4\n3-Cradle\nTrace (JH)"]
    snrs = [
        p12["A1_signal_to_newton"],
        p12["A2_signal_to_newton"],
        p3["A3_signal_to_newton"],
        p4["yukawa_H_2f_s2"] / p4["trace_remate_0p10um_drift10ppm_2f_s2"],
    ]
    colors = [COL_VERMILION, COL_SLATE, COL_GOLD, COL_EMERALD]
    bars = ax.bar(labels, snrs, color=colors, edgecolor=COL_BASALT, linewidth=0.8)
    ax.axhline(1.0, color=COL_BASALT, linestyle="--", linewidth=0.9, label="S/N = 1 Break-Even")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e5)
    ax.set_ylabel(r"Yukawa / Newtonian Leakage ($|\alpha_H|=2.5\times 10^{-4}$)")
    ax.set_title(r"(a) 1 mHz Protocol Discrimination ($\lambda=10$ mm)")
    for b, val in zip(bars, snrs):
        ax.text(b.get_x() + b.get_width() / 2.0, val * 1.4, f"{val:.1e}", ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # (b) 24-Run Monte Carlo Newtonian Trace Residual vs Raw Single-Axis
    ax = axes[1]
    mc = data["monte_carlo_24runs_10mm"]
    runs = np.arange(1, len(mc["samples_s2"]) + 1)
    ax.semilogy(runs, mc["samples_s2"], "o-", color=COL_BRONZE, markersize=4.5, linewidth=1.1, label="3-Cradle Trace Residual (24 MC runs)")
    ax.axhline(mc["raw_mean_s2"], color=COL_VERMILION, linestyle="-.", linewidth=1.2, label=f"Raw Single-Axis ({mc['raw_mean_s2']:.1e} s^-2)")
    ax.axhline(p4["yukawa_H_2f_s2"], color=COL_EMERALD, linestyle="--", linewidth=1.2, label=f"Yukawa J_H (2.5e-4)")
    ax.axhline(p4["yukawa_B_2f_s2"], color=COL_GOLD, linestyle=":", linewidth=1.4, label=f"Yukawa J_B (2.0e-6)")
    ax.set_xlabel("Monte Carlo Machining Realization (#)")
    ax.set_ylabel(r"2f (1 mHz) Stiffness Amplitude [s$^{-2}$]")
    ax.set_title(f"(b) 3D Tolerance MC ({mc['mean_suppression']:.1e}x Suppression)")
    ax.set_ylim(1e-16, 2e-9)
    ax.legend(loc="center right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (c) Suppression scaling across lambda
    ax = axes[2]
    rc = data["discovery_reach_curve"]
    lams = [r["lam_mm"] for r in rc]
    sig_H = [r["isl_bound"] * r["yukawa_unit_2f_s2"] for r in rc]
    sig_B = [r["wep_baryon_bound"] * r["yukawa_unit_2f_s2"] for r in rc]
    ax.loglog(lams, sig_H, "o-", color=COL_EMERALD, linewidth=1.4, label=r"3-Cradle $J_H^\mu$ (at ISL bound)")
    ax.loglog(lams, sig_B, "s-", color=COL_GOLD, linewidth=1.4, label=r"3-Cradle $J_B^\mu$ (at WEP bound)")
    ax.axhline(mc["trace_p95_s2"], color=COL_VERMILION, linestyle="--", linewidth=1.2, label=f"95% MC Newton Trace ({mc['trace_p95_s2']:.1e})")
    ax.set_xlabel(r"Yukawa Range $\lambda$ [mm]")
    ax.set_ylabel(r"Trace Signal [s$^{-2}$]")
    ax.set_title(r"(c) Trace Signal vs. 95% Newton Floor")
    ax.set_xticks([2, 3, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white")
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_fig / "fig1_cavity_3d_multipole_leakage.pdf")
    fig.savefig(out_fig / "fig1_cavity_3d_multipole_leakage.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: Systematic Error Waterfall & 5-sigma Reach ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    b = data["systematic_and_thermal_budget"]
    items = [
        ("Raw 1-Axis\nNewton", data["monte_carlo_24runs_10mm"]["raw_mean_s2"], COL_VERMILION),
        ("3-Cradle MC\nNewton (95%)", b["sigma_newton_mc_p95_s2"], COL_BRONZE),
        ("300 K SiO2\nThermal", b["sigma_K_thermal_300K_s2"], COL_GOLD),
        ("4.2 K SiO2\nThermal", b["sigma_K_thermal_4K_s2"], COL_EMERALD),
        ("Seismic\nTilt", b["sigma_K_seismic_s2"], COL_SLATE),
        ("Knudsen\nRad.", b["sigma_K_radiometric_s2"], COL_SLATE),
        ("Magnetic\n(Mu-Metal)", b["sigma_K_magnetic_s2"], COL_SLATE),
        ("UHV Wall\n2f Jitter", b["sigma_uhv_wall_2f_s2"], COL_SLATE),
        ("Patch 2f\nDrift", b["sigma_K_patch_2f_s2"], COL_SLATE),
    ]
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    bars = ax.bar(names, vals, color=cols, edgecolor=COL_BASALT, linewidth=0.8)
    ax.axhline(p4["yukawa_H_2f_s2"], color=COL_EMERALD, linestyle="--", linewidth=1.1, label=r"$J_H^\mu$ Signal ($|\alpha_H|=2.5\times 10^{-4}$)")
    ax.axhline(p4["yukawa_B_2f_s2"], color=COL_GOLD, linestyle=":", linewidth=1.3, label=r"$J_B^\mu$ Signal ($|\alpha_B|=2.0\times 10^{-6}$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-21, 1e-8)
    ax.set_ylabel(r"Equivalent 1 mHz Stiffness Noise [s$^{-2}$]")
    ax.set_title(r"(a) 1 mHz Systematic & Thermal Noise Budget ($T_{\mathrm{int}}=10^6$ s)")
    ax.tick_params(axis="x", labelsize=6.7)
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    isl_b = [r["isl_bound"] for r in rc]
    wep_b = [r["wep_baryon_bound"] for r in rc]
    r300 = [r["reach_5sigma_300K"] for r in rc]
    r4k = [r["reach_5sigma_4K"] for r in rc]
    cu_r = [data["phase0_ofhc_cu_calibration"]["reach_5sigma_300K_by_lam_mm"][str(lm)] for lm in lams]
    ax.loglog(lams, isl_b, "-", color=COL_BASALT, linewidth=1.5, label="Published ISL 95% Bound")
    ax.loglog(lams, wep_b, "--", color=COL_VERMILION, linewidth=1.5, label="Eot-Wash Baryon WEP (Wagner+ 2012)")
    ax.loglog(lams, cu_r, ":", color=COL_BRONZE, linewidth=1.4, label=r"Phase-0 OFHC Cu 300 K ($5\sigma$)")
    ax.loglog(lams, r300, "o-", color=COL_GOLD, linewidth=1.5, label=r"MON-08A W-Core 300 K ($5\sigma$)")
    ax.loglog(lams, r4k, "s-", color=COL_EMERALD, linewidth=1.5, label=r"MON-08A W-Core 4.2 K ($5\sigma$)")
    ax.fill_between(lams, r4k, isl_b, where=np.array(r4k) < np.array(isl_b), color=COL_EMERALD, alpha=0.10)
    ax.set_xlabel(r"Yukawa Range $\lambda$ [mm]")
    ax.set_ylabel(r"Coupling Strength $|\alpha(\lambda)|$")
    ax.set_title(r"(b) $5\sigma$ Falsification & Discovery Window")
    ax.set_ylim(1e-8, 1e-2)
    ax.set_xticks([2, 3, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_fig / "fig2_cavity_systematic_budget_and_reach.pdf")
    fig.savefig(out_fig / "fig2_cavity_systematic_budget_and_reach.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: Ex-Vacuum Cradle + Sealed Spherical UHV Lollipop Cell Blueprint ---
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    fig.patch.set_facecolor(COL_BG)
    ax.set_facecolor(COL_BG)
    ax.set_aspect("equal")
    ax.set_xlim(-120, 152)
    ax.set_ylim(-85, 92)
    ax.axis("off")

    # Outer cubic Invar-36 ex-vacuum cradle (-76 to +76 mm)
    cradle = patches.Rectangle((-76, -76), 152, 152, linewidth=1.8, edgecolor=COL_SLATE, facecolor="none", linestyle="--")
    ax.add_patch(cradle)
    # Compact tabletop Mu-metal shield
    ax.add_patch(patches.Rectangle((-84, -82), 168, 164, linewidth=1.0, edgecolor=COL_BASALT, facecolor="none", linestyle=":"))

    # Ex-vacuum Upper & Lower W Hemispheres (R_in=25, R_out=65)
    w_outer = patches.Wedge((0, 0), 65.0, 1.0, 179.0, width=40.0, facecolor="#C7C9CE", edgecolor=COL_BASALT, linewidth=1.3)
    w_lower = patches.Wedge((0, 0), 65.0, 181.0, 359.0, width=40.0, facecolor="#D6D8DC", edgecolor=COL_BASALT, linewidth=1.3)
    ax.add_patch(w_outer)
    ax.add_patch(w_lower)
    # Clear phi 10.0 mm north stalk-clearance port (r=5.0 mm) + equatorial/right ports
    ax.add_patch(patches.Rectangle((-5.0, 24.5), 10.0, 41.0, facecolor=COL_BG, edgecolor="none", zorder=3))
    ax.plot([-5.0, -5.0], [25.0, 65.0], color=COL_BASALT, linewidth=1.0, zorder=4)
    ax.plot([5.0, 5.0], [25.0, 65.0], color=COL_BASALT, linewidth=1.0, zorder=4)
    ax.add_patch(patches.Rectangle((24.5, -5.0), 41.0, 10.0, facecolor=COL_BG, edgecolor="none", zorder=3))
    ax.plot([25.0, 65.0], [-5.0, -5.0], color=COL_BASALT, linewidth=0.9, zorder=4)
    ax.plot([25.0, 65.0], [5.0, 5.0], color=COL_BASALT, linewidth=0.9, zorder=4)

    # Stationary Concentric Spherical SiO2 UHV Lollipop Cell (R_in=19.5, R_out=21.0) + vertical phi 3.6 mm neck stalk
    uhv_wall = patches.Wedge((0, 0), 21.0, 0.0, 360.0, width=1.5, facecolor="#9AD1D4", edgecolor=COL_BASALT, linewidth=1.0, zorder=5)
    ax.add_patch(uhv_wall)
    # Inner 500 nm Au Faraday film
    faraday = patches.Circle((0, 0), 19.3, facecolor="none", edgecolor=COL_GOLD, linewidth=1.4, zorder=6)
    ax.add_patch(faraday)
    # Vertical phi 3.6 mm UHV neck stalk + top appendage ion/NEG pump
    ax.add_patch(patches.Rectangle((-1.8, 20.5), 3.6, 57.0, facecolor="#9AD1D4", edgecolor=COL_BASALT, linewidth=0.8, zorder=5))
    ax.add_patch(patches.Rectangle((-25.0, 76.5), 50.0, 11.5, facecolor=COL_EMERALD, edgecolor=COL_BASALT, linewidth=1.0, zorder=6))
    ax.text(0, 82.2, r"$2\;\mathrm{L/s}$ Ion+NEG ($10^{-8}\;\mathrm{Pa}$)", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold", zorder=7)

    # Solid W/Au test sphere (R_t=8 mm) + SiO2 flexure stalk inside UHV
    proof = patches.Circle((0, 0), 8.0, facecolor=COL_BRONZE, edgecolor=COL_BASALT, linewidth=1.2, alpha=0.88, zorder=7)
    ax.add_patch(proof)
    ax.plot([0, 0], [8.0, 77.5], color=COL_EMERALD, linewidth=1.5, zorder=8)

    # Dimension arrows & engineering callouts
    ax.annotate("", xy=(65, -20), xytext=(0, -20), arrowprops=dict(arrowstyle="<->", color=COL_VERMILION, lw=1.1))
    ax.text(44, -26.5, r"$R_{\mathrm{out}}=65.0$ mm", color=COL_VERMILION, fontsize=7.6, fontweight="bold", ha="center")
    ax.annotate("", xy=(-25, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=COL_EMERALD, lw=1.1))
    ax.text(-14, 12.5, r"$R_{\mathrm{in}}=25$ mm", color=COL_EMERALD, fontsize=7.2, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85), zorder=9)

    callouts = [
        ((46, 46), (89, 64), r"Ex-Vacuum 99.95% HIPped W" + "\n" + r"(20.64 kg, $\pm 2\,\mu$m, $\Delta\rho/\rho \leq 10^{-4}$" + "\n" + r"3$\times\varnothing 10$ mm ports + Phase-0 Cu opt.)"),
        ((5, 55), (89, 36), r"$\varnothing 10.0$ mm Clearance Port" + "\n" + r"(Clears $\varnothing 3.6$ mm UHV stalk" + "\n" + r"+ $X_0=3.0$ mm triad stroke)"),
        ((21, 5), (89, 8), r"Sealed Spherical UHV Cell" + "\n" + r"($R=19.5$--$21.0$ mm $\mathrm{SiO}_2$/Au" + "\n" + r"4,569$\times$ buckling SF; $4$ mm gap)"),
        ((6, -6), (89, -22), r"Grade-3 Proof Sphere" + "\n" + r"($R_t=8.0$ mm, 41.28 g)" + "\n" + r"+ $\mathrm{SiO}_2$ Flexure ($f_0=20$ mHz)"),
        ((65, -2), (89, -52), r"Equatorial Seam ($\leq 20\,\mu$m)" + "\n" + r"+ Split Collar ($\leq 15\,\mu$m)" + "\n" + r"Re-mate $\pm 0.10\,\mu$m (cap. sensors)"),
        ((-76, -55), (-118, -70), r"Ex-Vacuum Invar-36 Cradle" + "\n" + r"(152 mm cube, $\mathrm{Si}_3\mathrm{N}_4$ balls)" + "\n" + r"+ Compact Mu-Metal ($<5$ nT)"),
    ]
    for xy, xytext, txt in callouts:
        ax.annotate(
            txt, xy=xy, xytext=xytext,
            arrowprops=dict(arrowstyle="->", color=COL_BASALT, lw=0.9),
            fontsize=7.3, color=COL_BASALT,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=COL_SLATE, lw=0.7),
            zorder=9,
        )

    ax.set_title("MON-08A Ex-Vacuum Cradle Blueprint: Sealed Spherical UHV Lollipop Cell Inside Pure-W Cavity", fontsize=10.0, fontweight="bold", color=COL_BASALT, pad=8)
    fig.tight_layout()
    fig.savefig(out_fig / "fig3_cavity_cad_blueprint.pdf")
    fig.savefig(out_fig / "fig3_cavity_cad_blueprint.png", dpi=300)
    plt.close(fig)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    res_file = base / "results" / "cavity_3d_falsification.json"
    data = json.loads(res_file.read_text(encoding="utf-8"))
    cad_bom = build_cad_bom_data()
    (base / "results" / "cavity_cad_bom.json").write_text(json.dumps(cad_bom, indent=2), encoding="utf-8")
    make_figures(data, cad_bom, base / "figures")
    print("[Track A] Generated cavity_cad_bom.json and Figures 1-3 (PDF+PNG).")


if __name__ == "__main__":
    main()
