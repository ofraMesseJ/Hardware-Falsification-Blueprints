#!/usr/bin/env python3
"""
End-to-End Verification Runner for the Dual-Track MON-08 Hardware Falsification Suite:
  - Track A (MON-08A): 3D Cavity Multipole FEM + CAD/BOM + Figures
  - Track B (MON-08B): 2D Wire-to-NACA-0012 EAD + 3D Finite-Plate Halbach + Blueprints
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_step(cmd, cwd: Path) -> None:
    print(f"[verify_all] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def assert_invariants(root: Path) -> None:
    a_res = json.loads((root / "track_a_newton_null_cavity" / "results" / "cavity_3d_falsification.json").read_text(encoding="utf-8"))
    assert a_res["sympy_theorems"]["sympy_laplacian_N2"] == 0
    assert a_res["sympy_theorems"]["sympy_laplacian_N4"] == 0
    assert a_res["sympy_theorems"]["sympy_helmholtz_residual"] == 0
    assert a_res["ideal_mesh_verification"]["g_N_residual_m_s2"] < 1.0e-18
    assert a_res["ideal_mesh_verification"]["yukawa_rel_error"] < 1.0e-12
    assert a_res["protocols_10mm"]["A1_A2"]["A1_signal_to_newton"] < 1.0e-3
    assert a_res["remate_spec_um"] == 0.10
    assert a_res["monte_carlo_24runs_10mm"]["remate_jitter_um"] == 0.10
    assert a_res["monte_carlo_24runs_10mm"]["mean_suppression"] > 5000.0
    assert a_res["uhv_cell_verification"]["buckling_safety_factor"] > 4000.0
    assert a_res["uhv_cell_verification"]["wall_25um_jitter10nm_2f_s2"] < 1.0e-18

    a_bom = json.loads((root / "track_a_newton_null_cavity" / "results" / "cavity_cad_bom.json").read_text(encoding="utf-8"))
    w_cost = [b["total_usd"] for b in a_bom["bill_of_materials"] if b["item"] == "A-01"][0]
    assert 24000 <= w_cost <= 32000
    assert a_bom["phase0_calibration_option"]["unit_usd"] == 3200

    b_ead = json.loads((root / "track_b_rotorless_levitation" / "results" / "ead_2d_naca_validation.json").read_text(encoding="utf-8"))
    assert b_ead["geometry"]["chord_mm"] == 15.0
    assert b_ead["geometry"]["ptfe_rib_width_mm"] >= 7.5
    assert b_ead["mesh_convergence"]["dp_gross_rel_diff"] < 0.02
    assert b_ead["mesh_convergence"]["E_nose_rel_diff"] < 0.05
    kv = b_ead["key_verdicts"]
    assert kv["bare_metal_max_safe_dp_net_Pa"] < 6.0
    assert kv["active_split_20kV_dp_net_Pa"] >= 15.0
    assert kv["active_split_20kV_K_coll"] < 4.62
    assert kv["active_split_20kV_K_rib"] < 1.0
    assert kv["active_split_20kV_E_rib_avg_MV_m"] <= 1.8
    assert kv["active_split_20kV_E_rib_peak_MV_m"] < 3.0
    assert kv["ptc_heater_rated_cell_W"] >= 1.25 * (kv["ptc_forced_conv_cell_W"] + kv["ptc_evap_load_cell_W"])
    assert kv["exceeds_12_to_15_Pa_target"] is True
    assert b_ead["aerosol_nucleation_comparison"]["ultrasonic_2p4MHz"]["d_lang_um"] > 2.0
    assert b_ead["aerosol_nucleation_comparison"]["stokes_ratio"] > 500.0

    b_hal = json.loads((root / "track_b_rotorless_levitation" / "results" / "halbach_3d_finite_plate.json").read_text(encoding="utf-8"))
    w400 = [w for w in b_hal["width_sweep_4mm"] if abs(w["W_p_m"] - 0.40) < 1e-6][0]
    assert abs(w400["tau_z_Nm"]) < 1.0e-12
    assert b_hal["stability_6dof"]["k_heave_N_m"] > 0.0
    assert b_hal["stability_6dof"]["lateral_flat_plate"][3]["F_lat_N"] > 0.0
    assert b_hal["stability_6dof"]["lateral_upturned_rim_25mm"][3]["F_lat_N"] < 0.0
    assert b_hal["stator_thermal_budget"]["air_backed_coreless"]["rho_ratio_293_to_77K"] > 7.5
    assert b_hal["stator_thermal_budget"]["air_backed_coreless"]["delta_T_5s_burst_K"] < 10.0
    print("[verify_all] All Track A and Track B physics & hardware invariants PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-existing-only", action="store_true", help="Assert invariants on existing JSON artifacts without re-running slow 3D FEM sweeps.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    py = sys.executable

    if not args.verify_existing_only:
        run_step([py, str(root / "track_a_newton_null_cavity" / "solvers" / "cavity_multipole_fem.py")], root)
        run_step([py, str(root / "track_a_newton_null_cavity" / "blueprints" / "cad_bom_generator.py")], root)
        run_step([py, str(root / "track_b_rotorless_levitation" / "solvers" / "ead_2d_naca_streamer.py")], root)
        run_step([py, str(root / "track_b_rotorless_levitation" / "solvers" / "halbach_3d_finite_plate.py")], root)
        run_step([py, str(root / "track_b_rotorless_levitation" / "blueprints" / "rig_blueprints_and_protocols.py")], root)
    else:
        # Re-run fast blueprint/figure scripts (<30s) and verify all JSON invariants
        run_step([py, str(root / "track_a_newton_null_cavity" / "blueprints" / "cad_bom_generator.py")], root)
        run_step([py, str(root / "track_b_rotorless_levitation" / "solvers" / "halbach_3d_finite_plate.py")], root)
        run_step([py, str(root / "track_b_rotorless_levitation" / "blueprints" / "rig_blueprints_and_protocols.py")], root)

    assert_invariants(root)


if __name__ == "__main__":
    main()
