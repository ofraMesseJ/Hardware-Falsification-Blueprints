# Hardware Falsification Blueprints (`MON-08A` & `MON-08B`)

[![Verify Dual-Track Hardware Falsification Suite](https://github.com/ofraMesseJ/Hardware-Falsification-Blueprints/actions/workflows/verify.yml/badge.svg)](https://github.com/ofraMesseJ/Hardware-Falsification-Blueprints/actions/workflows/verify.yml)
[![MON-08A DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25166815.svg)](https://doi.org/10.5281/zenodo.25166815)
[![MON-08B DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25166878.svg)](https://doi.org/10.5281/zenodo.25166878)

Strictly separated Dual-Track 3D Computational Falsification & Benchtop Hardware Blueprint Suite from [**ofraMesseJ**](https://oframessej.com) (*Foundational Models for Physical Reality & Neuro-Symbolic Physics Division*).

---

## Track A (`MON-08A`) — Tabletop Tungsten Split-Hemisphere Newton-Null Cavity
- **Monograph Page:** [`oframessej.com/monographs/newton-null-cavity-blueprint.html`](https://oframessej.com/monographs/newton-null-cavity-blueprint.html)
- **Official Zenodo DOI:** [`10.5281/zenodo.25166815`](https://doi.org/10.5281/zenodo.25166815)
- **Monograph PDF:** [`track_a_newton_null_cavity/paper/ofraMesseJ-MON-08A-Newton-Null-Cavity-Blueprint.pdf`](./track_a_newton_null_cavity/paper/ofraMesseJ-MON-08A-Newton-Null-Cavity-Blueprint.pdf)
- **3D Isoparametric FEM Solver:** [`track_a_newton_null_cavity/solvers/cavity_multipole_fem.py`](./track_a_newton_null_cavity/solvers/cavity_multipole_fem.py)
- **CAD/GD&T & BOM Generator:** [`track_a_newton_null_cavity/blueprints/cad_bom_generator.py`](./track_a_newton_null_cavity/blueprints/cad_bom_generator.py)
- **Key Findings:**
  - Proves naive `0.5 mm` split-hemisphere gap modulation is falsified by `8.3e4x` Newtonian leakage, and 2D horizontal ($z=0$) torsion pendulums hit an irreducible planar harmonic-ambiguity floor (`S/N ~ 0.015`).
  - Demonstrates that an **ex-vacuum 3-port W shell** ($20.64\;\mathrm{kg}$) around a **sealed concentric spherical $\mathrm{SiO}_2$/Au UHV lollipop cell** ($R=19.5\text{--}21.0\;\mathrm{mm}$, $10^{-8}\;\mathrm{Pa}$, `4,569x` Zoelly buckling safety, $\le 5.77\times 10^{-21}\;\mathrm{s^{-2}}$ $2f$ jitter leakage) using **closed-sphere $2f=1\;\mathrm{mHz}$ triad translation + 3-cradle stiffness-trace ($\mathrm{Tr}\,\mathbf{K}$)** suppresses Newtonian leakage by **`3.80e4x`** across 24 Monte Carlo realizations including `10 ppm` encoder drift and independent per-axis ($\pm 0.10\;\mu\mathrm{m}$) seam/collar re-mating jitter, reaching $5\sigma$ sensitivity $|\alpha|=2.35\times 10^{-4}$ at $300\;\mathrm{K}$ ($3.46\times 10^{-5}$ at $4.2\;\mathrm{K}$) with a realistic `$49,050` W-core BOM (`$28,000` HIPped W hemispheres + capacitive seam metrology) plus a `$3,200` Phase-0 OFHC Cu calibration shell option (`$24,250` commissioning build).

## Track B (`MON-08B`) — Closing the MIT `2.6 Pa/stage` EAD Gap & 3D Bessel–Halbach Stability
- **Monograph Page:** [`oframessej.com/monographs/rotorless-levitation-blueprints.html`](https://oframessej.com/monographs/rotorless-levitation-blueprints.html)
- **Official Zenodo DOI:** [`10.5281/zenodo.25166878`](https://doi.org/10.5281/zenodo.25166878)
- **Monograph PDF:** [`track_b_rotorless_levitation/paper/ofraMesseJ-MON-08B-Rotorless-Levitation-Blueprints.pdf`](./track_b_rotorless_levitation/paper/ofraMesseJ-MON-08B-Rotorless-Levitation-Blueprints.pdf)
- **2D Wire-to-NACA-0012 EAD Solver:** [`track_b_rotorless_levitation/solvers/ead_2d_naca_streamer.py`](./track_b_rotorless_levitation/solvers/ead_2d_naca_streamer.py)
- **3D Finite-Plate Bessel–Halbach Solver:** [`track_b_rotorless_levitation/solvers/halbach_3d_finite_plate.py`](./track_b_rotorless_levitation/solvers/halbach_3d_finite_plate.py)
- **Prototypes B1 & B2 Blueprints & BOM:** [`track_b_rotorless_levitation/blueprints/rig_blueprints_and_protocols.py`](./track_b_rotorless_levitation/blueprints/rig_blueprints_and_protocols.py)
- **Key Findings:**
  - Proves bare-metal `15 mm` NACA-0012 collectors cap `20 nm` nanoclusters at **`5.38 Pa/stage`** via cathode back-corona ($K_{\mathrm{coll}}\ge 4.62$), whereas a **`15 mm`-chord split collector (`+9.60 kV` guard cap + `10.80 mm` grooved virgin PTFE body encapsulating a `+15 K` `1.35 kW` HV-isolated PTC heater & grading spine)** eliminates PTFE surface flashover ($E_{\mathrm{rib,avg}}=0.89\;\mathrm{MV/m}$, $E_{\mathrm{rib,pk}}=2.78\;\mathrm{MV/m} < 3.0\;\mathrm{MV/m}$, $K_{\mathrm{rib}}=0.000 \ll 1.0$) and unlocks **`17.38 Pa/stage` net** at `20 kV` (`83.7%` 5-stage transmission), while falsifying raw `2.4 MHz` ultrasonic nebulization (Lang $d=2.32\text{--}2.80\;\mu\mathrm{m}$, $St=0.0311$) in favor of heated vapor-quench `20 nm` generation + inline DMA/Faraday verification.
  - Quantifies finite-plate edge losses (`+1.6%` at $W_p=0.40\;\mathrm{m}$), 60-second plate Joule droop (`+91.8 K` on `6 mm` Al6061), coreless G10 Litz stator $I^2 R$ heating (`1,094 W` at `293 K`, `+3.5 K` in a `5 s` / `750`-cycle burst, or `140 W` / `0.70 g/s` boil-off in a `77 K` $\mathrm{LN}_2$ cryobath), and passive lateral stabilization via a `25 mm` `45°` upturned rim (`$9,630` for B1; `$12,050` for B2; `$21,680` combined).

## Full Independent Reproducibility
```bash
pip install -r requirements-lock.txt
python -u verify_all.py
```

---
<sub>Part of the [**ofraMesseJ**](https://oframessej.com) Open Technical Archive · [Research &amp; Publications Desk](https://oframessej.com/#contact)</sub>
