#!/usr/bin/env python3
"""
3D Isoparametric Gauss-Legendre Finite-Element Multipole & Systematic-Error Solver
for a Tabletop Pure-Tungsten Ex-Vacuum Split-Hemisphere Newton-Null Cavity
(R_in=25 mm, R_out=65 mm) surrounding a Sealed Concentric Spherical UHV Lollipop Cell
(R_cell_in=19.5 mm, R_cell_out=21.0 mm, P <= 1e-8 Pa).

Evaluates:
1. Exact SymPy 2D planar harmonic-ambiguity proof vs. 3D Laplacian trace theorem.
2. Ideal mesh verification against analytical Newton=0 and Yukawa sinh(r/lam)/(r/lam).
3. Realistic 3D machining imperfections (+-2 um l=1..4 figure, 20 um equatorial seam,
   15 um split north-pole collar seam, 3 orthogonal phi 10.0 mm stalk-clearance ports,
   delta_rho/rho = 1e-4 bulk inhomogeneity) across four 1 mHz modulation protocols:
     - Protocol A1: Naive split-hemisphere gap opening (0.5 mm)
     - Protocol A2: Closed-sphere translation (2.0 mm) + octupole pendulum + 4-angle + z-flip + P4 trim
     - Protocol A3: Pure-Y22 geometric-mean rotor + 3-stop Vandermonde subtraction
     - Protocol A4: Closed-sphere 2f=1 mHz triad translation (X0=3.0 mm along (1,1,1)/sqrt(3))
                    + 3-cradle solid-sphere stiffness-trace protocol (Tr K = sum_k Delta k_kk)
                    with 24-run Monte Carlo and 10 ppm encoder calibration drift
4. Spherical UHV lollipop cell multipole tolerance sweep (+-5, +-10, +-25 um), Zoelly buckling
   safety factor, 10 nm 2f table reaction jitter leakage, and Phase-0 OFHC Cu calibration shell.
5. Complete 1 mHz non-gravitational parasitic & thermal Brownian noise budget (300 K & 4.2 K)
   and 5-sigma |alpha(lambda)| discovery/falsification reach across lambda in [2, 50] mm.
"""
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

G_N = 6.67430e-11
K_B = 1.380649e-23
HBAR_SI = 1.054571817e-34
RHO_W = 19250.0   # Pure HIPped 99.95% non-magnetic Tungsten [kg/m^3]
CHI_W = 6.8e-5    # Volume magnetic susceptibility of pure W (SI, paramagnetic)
RHO_CU = 8960.0   # OFHC Copper Phase-0 calibration shell [kg/m^3]
CHI_CU = -9.6e-6  # Volume magnetic susceptibility of OFHC Cu (SI, diamagnetic)
RHO_SIO2 = 2203.0 # Fused-silica UHV lollipop cell [kg/m^3]
R_IN = 0.025      # 25.0 mm inner W cavity radius
R_OUT = 0.065     # 65.0 mm outer W shell radius
R_CELL_IN = 0.0195   # 19.5 mm inner UHV lollipop bulb radius
R_CELL_OUT = 0.0210  # 21.0 mm outer UHV lollipop bulb radius (1.5 mm wall)


def _isl_alpha_max(lam_m: float) -> float:
    """Published 95% CL short-range inverse-square-law envelope |alpha_ISL(lambda)|."""
    anchors = [
        (1.0e-4, 5.0e-2), (2.0e-4, 8.0e-3), (5.0e-4, 1.5e-3), (1.0e-3, 5.0e-4),
        (2.0e-3, 2.5e-4), (5.0e-3, 2.0e-4), (1.0e-2, 2.5e-4), (2.0e-2, 3.0e-4),
        (5.0e-2, 4.0e-4), (1.0e-1, 5.0e-4),
    ]
    xs = np.array([math.log10(a[0]) for a in anchors])
    ys = np.array([math.log10(a[1]) for a in anchors])
    lx = math.log10(max(min(lam_m, 1.0e-1), 1.0e-4))
    return 10.0 ** float(np.interp(lx, xs, ys))


def _wep_baryon_alpha_max(lam_m: float) -> float:
    """Published 95% CL Eot-Wash short-range Baryon WEP bound |alpha_B(lambda)| (Wagner+ CQG 2012)."""
    anchors = [
        (5.0e-4, 1.0), (1.0e-3, 5.0e-2), (2.0e-3, 2.0e-3),
        (5.0e-3, 4.0e-5), (1.0e-2, 2.0e-6), (2.0e-2, 3.0e-7), (5.0e-2, 8.0e-8),
    ]
    xs = np.array([math.log10(a[0]) for a in anchors])
    ys = np.array([math.log10(a[1]) for a in anchors])
    lx = math.log10(max(min(lam_m, 5.0e-2), 5.0e-4))
    return 10.0 ** float(np.interp(lx, xs, ys))


def verify_sympy_theorems() -> Dict[str, Any]:
    """Prove 2D planar harmonic ambiguity vs. 3D Laplacian trace separation in SymPy."""
    x, y, z, lam = sp.symbols("x y z lam", real=True, positive=True)
    r2_3d = x**2 + y**2 + z**2
    r_3d = sp.sqrt(r2_3d)

    # 3D harmonic Newtonian multipoles (l=2, 4) vs z=0 planar restriction
    phi_N2 = z**2 - sp.Rational(1, 2) * (x**2 + y**2)
    phi_N4 = 35 * z**4 - 30 * z**2 * r2_3d + 3 * r2_3d**2

    lap_N2 = sp.simplify(sp.diff(phi_N2, x, 2) + sp.diff(phi_N2, y, 2) + sp.diff(phi_N2, z, 2))
    lap_N4 = sp.simplify(sp.diff(phi_N4, x, 2) + sp.diff(phi_N4, y, 2) + sp.diff(phi_N4, z, 2))

    # On z=0, phi_N2 and phi_N4 reduce strictly to even radial monomials r^2 and r^4!
    planar_N2 = sp.simplify(phi_N2.subs(z, 0))
    planar_N4 = sp.simplify(phi_N4.subs(z, 0))

    # Yukawa cavity mode sinh(r/lam)/(r/lam) obeys Helmholtz Laplacian: Lap(Phi_Y) = Phi_Y / lam^2
    phi_Y = sp.sinh(r_3d / lam) / (r_3d / lam)
    lap_Y = sp.simplify(
        sp.diff(phi_Y, x, 2) + sp.diff(phi_Y, y, 2) + sp.diff(phi_Y, z, 2) - phi_Y / lam**2
    )

    return {
        "sympy_laplacian_N2": int(lap_N2),
        "sympy_laplacian_N4": int(lap_N4),
        "sympy_planar_N2_on_z0": str(planar_N2),
        "sympy_planar_N4_on_z0": str(planar_N4),
        "sympy_helmholtz_residual": int(lap_Y),
    }


def build_isoparametric_cavity(
    nr: int = 12,
    nth: int = 44,
    nph: int = 80,
    seam_gap_um: float = 20.0,
    port_radius_mm: float = 5.0,
    collar_seam_um: float = 15.0,
    fig_err_um: float = 2.0,
    rho_inhom: float = 1.0e-4,
    rho_shell: float = RHO_W,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 3D isoparametric Gauss-Legendre quadrature mesh for the ex-vacuum shell.
    Carves 3 orthogonal stalk-clearance ports (r = port_radius_mm along +x, +y, +z)
    plus a split north-pole collar seam (collar_seam_um) for assembly around the
    stationary concentric spherical UHV cell without breaking vacuum.
    """
    xi_r, w_r = np.polynomial.legendre.leggauss(nr)
    u_th, w_th = np.polynomial.legendre.leggauss(nth)
    phi = np.linspace(0.0, 2.0 * math.pi, nph, endpoint=False) + math.pi / nph
    dphi = 2.0 * math.pi / nph

    UU, PP = np.meshgrid(u_th, phi, indexing="ij")
    STH = np.sqrt(np.maximum(0.0, 1.0 - UU**2))
    P2 = 0.5 * (3.0 * UU**2 - 1.0)
    P3 = 0.5 * (5.0 * UU**3 - 3.0 * UU)
    P4 = 0.125 * (35.0 * UU**4 - 30.0 * UU**2 + 3.0)

    if seed == 0:
        dR_in = (fig_err_um * 1e-6) * (
            0.45 * UU + 0.55 * STH * np.cos(PP + 0.4) + 0.50 * P2 + 0.45 * (STH**2) * np.cos(2 * PP - 0.7)
            + 0.35 * P3 + 0.30 * (STH**3) * np.cos(3 * PP + 1.1) + 0.25 * P4 + 0.20 * (STH**4) * np.cos(4 * PP + 0.3)
        )
        dR_out = (fig_err_um * 1e-6) * (
            -0.40 * UU + 0.50 * STH * np.sin(PP - 0.2) - 0.50 * P2 + 0.40 * (STH**2) * np.cos(2 * PP + 0.9)
            + 0.30 * P3 - 0.25 * (STH**3) * np.sin(3 * PP - 0.5) - 0.25 * P4 + 0.15 * (STH**4) * np.sin(4 * PP - 0.6)
        )
    else:
        rng = np.random.default_rng(seed)
        ph_in = rng.uniform(0, 2 * math.pi, size=4)
        c_in = rng.normal(0.0, 0.35, size=8)
        dR_in_raw = (
            c_in[0] * UU + c_in[1] * STH * np.cos(PP + ph_in[0])
            + c_in[2] * P2 + c_in[3] * (STH**2) * np.cos(2 * PP + ph_in[1])
            + c_in[4] * P3 + c_in[5] * (STH**3) * np.cos(3 * PP + ph_in[2])
            + c_in[6] * P4 + c_in[7] * (STH**4) * np.cos(4 * PP + ph_in[3])
        )
        ph_out = rng.uniform(0, 2 * math.pi, size=4)
        c_out = rng.normal(0.0, 0.35, size=8)
        dR_out_raw = (
            c_out[0] * UU + c_out[1] * STH * np.cos(PP + ph_out[0])
            + c_out[2] * P2 + c_out[3] * (STH**2) * np.cos(2 * PP + ph_out[1])
            + c_out[4] * P3 + c_out[5] * (STH**3) * np.cos(3 * PP + ph_out[2])
            + c_out[6] * P4 + c_out[7] * (STH**4) * np.cos(4 * PP + ph_out[3])
        )
        # Scale peak figure error to +-fig_err_um
        s_in = max(float(np.max(np.abs(dR_in_raw))), 1e-12)
        s_out = max(float(np.max(np.abs(dR_out_raw))), 1e-12)
        dR_in = (fig_err_um * 1e-6) * dR_in_raw / s_in
        dR_out = (fig_err_um * 1e-6) * dR_out_raw / s_out

    Rin_g = R_IN + dR_in
    Rout_g = R_OUT + dR_out

    XI, UU3, PP3 = np.meshgrid(xi_r, u_th, phi, indexing="ij")
    WR, WTH, _ = np.meshgrid(w_r, w_th, phi, indexing="ij")
    RR = Rin_g[None, :, :] + 0.5 * (XI + 1.0) * (Rout_g[None, :, :] - Rin_g[None, :, :])
    JAC = 0.5 * (Rout_g[None, :, :] - Rin_g[None, :, :])
    STH3 = np.sqrt(np.maximum(0.0, 1.0 - UU3**2))

    XP = RR * STH3 * np.cos(PP3)
    YP = RR * STH3 * np.sin(PP3)
    ZP = RR * UU3
    DVOL = (RR**2) * JAC * WR * WTH * dphi

    if seed == 0:
        rho_mod = (
            0.6 * (XP / R_OUT) - 0.5 * (ZP / R_OUT)
            + 0.5 * ((2 * ZP**2 - XP**2 - YP**2) / R_OUT**2)
            + 0.5 * ((XP**2 - YP**2) / R_OUT**2)
            + 0.4 * ((XP * YP * ZP) / R_OUT**3)
            + 0.25 * P4[None, :, :]
        )
    else:
        rng2 = np.random.default_rng(seed + 1000)
        rc = rng2.normal(0.0, 0.45, size=6)
        rho_mod = (
            rc[0] * (XP / R_OUT) + rc[1] * (YP / R_OUT) + rc[2] * (ZP / R_OUT)
            + rc[3] * ((2 * ZP**2 - XP**2 - YP**2) / R_OUT**2)
            + rc[4] * ((XP**2 - YP**2) / R_OUT**2)
            + rc[5] * P4[None, :, :]
        )
        rho_mod = rho_mod / max(float(np.max(np.abs(rho_mod))), 1e-12)

    RHO3 = rho_shell * (1.0 + rho_inhom * rho_mod)
    port_r = port_radius_mm * 1e-3
    mask_px = (XP > 0.0) & (np.hypot(YP, ZP) < port_r)
    mask_py = (YP > 0.0) & (np.hypot(XP, ZP) < port_r)
    mask_pz = (ZP > 0.0) & (np.hypot(XP, YP) < port_r)
    mask_seam = np.abs(ZP) < (0.5 * seam_gap_um * 1e-6)
    mask_collar = (ZP > 0.0) & (np.hypot(XP, YP) < 0.0225) & (np.abs(YP) < 0.5 * collar_seam_um * 1e-6)
    act = (~mask_px) & (~mask_py) & (~mask_pz) & (~mask_seam) & (~mask_collar)
    return XP[act], YP[act], ZP[act], (RHO3 * DVOL)[act]


def build_test_sphere(
    Rt: float = 0.008,
    err_um: float = 0.5,
    rho_err: float = 5.0e-5,
    nr: int = 5,
    nth: int = 14,
    nph: int = 28,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build Grade-3 solid W/Au proof sphere quadrature mesh (mass ~ 41.3 g)."""
    xi_r, w_r = np.polynomial.legendre.leggauss(nr)
    u_th, w_th = np.polynomial.legendre.leggauss(nth)
    phi = np.linspace(0.0, 2.0 * math.pi, nph, endpoint=False) + math.pi / nph
    dphi = 2.0 * math.pi / nph
    UU, PP = np.meshgrid(u_th, phi, indexing="ij")
    STH = np.sqrt(np.maximum(0.0, 1.0 - UU**2))

    if seed == 0:
        dR = (err_um * 1e-6) * (0.6 * 0.5 * (3 * UU**2 - 1) + 0.5 * (STH**2) * np.cos(2 * PP + 0.5))
    else:
        rng = np.random.default_rng(seed + 2000)
        c = rng.normal(0.0, 0.5, size=3)
        ph = rng.uniform(0, 2 * math.pi)
        raw = c[0] * 0.5 * (3 * UU**2 - 1) + c[1] * (STH**2) * np.cos(2 * PP + ph) + c[2] * UU
        dR = (err_um * 1e-6) * raw / max(float(np.max(np.abs(raw))), 1e-12)

    Rout_g = Rt + dR
    XI, UU3, PP3 = np.meshgrid(xi_r, u_th, phi, indexing="ij")
    WR, WTH, _ = np.meshgrid(w_r, w_th, phi, indexing="ij")
    RR = 0.5 * (XI + 1.0) * Rout_g[None, :, :]
    JAC = 0.5 * Rout_g[None, :, :]
    STH3 = np.sqrt(np.maximum(0.0, 1.0 - UU3**2))
    XT = RR * STH3 * np.cos(PP3)
    YT = RR * STH3 * np.sin(PP3)
    ZT = RR * UU3
    DVOL = (RR**2) * JAC * WR * WTH * dphi
    RHO = RHO_W * (1.0 + rho_err * (0.5 * (XT / Rt) + 0.5 * ((2 * ZT**2 - XT**2 - YT**2) / Rt**2)))
    w_mass = (RHO * DVOL).ravel()
    return XT.ravel(), YT.ravel(), ZT.ravel(), w_mass / np.sum(w_mass), float(np.sum(w_mass))


def _point_force(
    x: float, y: float, z: float,
    xp: np.ndarray, yp: np.ndarray, zp: np.ndarray, dm: np.ndarray,
    lam_m: float, alpha: float,
) -> Tuple[float, float, float, float]:
    dx = x - xp
    dy = y - yp
    dz = z - zp
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    r3 = r2 * r
    gxN = -G_N * float(np.sum(dm * dx / r3))
    gyN = -G_N * float(np.sum(dm * dy / r3))
    ex = np.exp(-r / lam_m)
    fac = ex * (1.0 + r / lam_m) / r3
    gxY = alpha * G_N * float(np.sum(dm * dx * fac))
    gyY = alpha * G_N * float(np.sum(dm * dy * fac))
    return gxN, gyN, gxY, gyY


def evaluate_protocol_a1_a2(
    xp: np.ndarray, yp: np.ndarray, zp: np.ndarray, dm: np.ndarray,
    lam_m: float = 0.010, alpha_H: float = 2.5e-4,
) -> Dict[str, Any]:
    """Compare Protocol A1 (naive gap opening) and Protocol A2 (COM-balanced octupole + 4-angle + z-flip)."""
    nt = 16
    ts = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)

    # A1: Naive split-hemisphere gap opening +-0.5 mm at 1 mHz around 30 g dumbbell (r_p=15 mm, 45 deg)
    r_p = 0.015
    c45 = math.cos(math.pi / 4.0)
    pts_dumb = [(+r_p * c45, +r_p * c45, 0.0, 0.015), (-r_p * c45, -r_p * c45, 0.0, 0.015)]
    right_mask = xp >= 0.0
    tN_a1, tY_a1 = [], []
    for wt in ts:
        shift = 0.5e-3 * (1.0 - math.cos(wt))
        xps = np.where(right_mask, xp + shift, xp - shift)
        tN = tY = 0.0
        for x, y, z, m in pts_dumb:
            gxN, gyN, gxY, gyY = _point_force(x, y, z, xps, yp, zp, dm, lam_m, alpha_H)
            tN += m * (x * gyN - y * gxN)
            tY += m * (x * gyY - y * gxY)
        tN_a1.append(tN)
        tY_a1.append(tY)
    ampN_a1 = 2.0 * abs(float(np.mean(np.array(tN_a1) * np.cos(ts))))
    ampY_a1 = 2.0 * abs(float(np.mean(np.array(tY_a1) * np.cos(ts))))

    # A2: Closed-sphere translation X0 = 2.0 mm around COM-balanced asymmetric octupole (m1*r1 = m2*r2)
    pts_oct = [(0.0, +0.016, 0.0, 0.012), (0.0, -0.008, 0.0, 0.024)]
    X0 = 0.0020
    ampN_list, ampY_list = [], []
    for zs in (1.0, -1.0):
        for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            ca, sa = math.cos(ang), math.sin(ang)
            xpr = ca * xp - sa * yp
            ypr = sa * xp + ca * yp
            zpr = zs * zp
            tN_arr, tY_arr = [], []
            for wt in ts:
                Xc = X0 * math.cos(wt)
                tN = tY = 0.0
                for x, y, z, m in pts_oct:
                    gxN, _, gxY, _ = _point_force(x, y, z, xpr + Xc, ypr, zpr, dm, lam_m, alpha_H)
                    tN += -m * y * gxN
                    tY += -m * y * gxY
                tN_arr.append(tN)
                tY_arr.append(tY)
            ampN_list.append(2.0 * float(np.mean(np.array(tN_arr) * np.cos(ts))))
            ampY_list.append(2.0 * float(np.mean(np.array(tY_arr) * np.cos(ts))))

    ampN_a2 = abs(float(np.mean(ampN_list)))
    ampY_a2 = abs(float(np.mean(ampY_list)))
    return {
        "A1_newton_1f_Nm": ampN_a1,
        "A1_yukawa_H_1f_Nm": ampY_a1,
        "A1_signal_to_newton": ampY_a1 / max(ampN_a1, 1e-30),
        "A2_single_angle_newton_Nm": abs(ampN_list[0]),
        "A2_4angle_zflip_newton_Nm": ampN_a2,
        "A2_yukawa_H_1f_Nm": ampY_a2,
        "A2_signal_to_newton": ampY_a2 / max(ampN_a2, 1e-30),
    }


def evaluate_protocol_a3_rotor(lam_m: float = 0.010, alpha_H: float = 2.5e-4) -> Dict[str, Any]:
    """Protocol A3: Pure-Y22 geometric-mean rotor + 3-stop Vandermonde subtraction (8, 13, 18 mm)."""
    R1, R3 = 0.029, 0.065
    R_mid = math.sqrt(R1 * R3)
    nr_each, nth, nph = 5, 28, 96
    u_th, w_th = np.polynomial.legendre.leggauss(nth)
    phi = np.linspace(0.0, 2.0 * math.pi, nph, endpoint=False) + math.pi / nph
    dphi = 2.0 * math.pi / nph

    def _layer(ra: float, rb: float, phase_rad: float, s: float):
        xi, wr = np.polynomial.legendre.leggauss(nr_each)
        UU, PP = np.meshgrid(u_th, phi, indexing="ij")
        STH2 = np.maximum(0.0, 1.0 - UU**2)
        dra = 2.0e-6 * (0.55 * STH2 * np.cos(2 * PP + 0.3 + s) + 0.35 * (STH2**2) * np.cos(2 * PP - 0.4 + s) + 0.4 * UU)
        drb = 2.0e-6 * (-0.45 * STH2 * np.sin(2 * PP - 0.6 + s) - 0.25 * (STH2**2) * np.sin(2 * PP + 0.8 + s) - 0.3 * UU)
        ra_g = ra + dra
        rb_g = rb + drb
        hw = 0.5 * np.arcsin(np.clip(STH2, 0.0, 1.0)) + (2.0e-6 / ra) * 0.4 * np.cos(PP + s)
        c2p = np.cos(2.0 * (PP - phase_rad))
        thresh = np.cos(2.0 * hw)
        w_sec = np.clip(0.5 + (c2p - thresh) / (2.0 * dphi * np.maximum(np.abs(np.sin(2.0 * (PP - phase_rad))), 0.1)), 0.0, 1.0)
        XI, UU3, PP3 = np.meshgrid(xi, u_th, phi, indexing="ij")
        WR, WTH, _ = np.meshgrid(wr, w_th, phi, indexing="ij")
        RR = ra_g[None, :, :] + 0.5 * (XI + 1.0) * (rb_g[None, :, :] - ra_g[None, :, :])
        JAC = 0.5 * (rb_g[None, :, :] - ra_g[None, :, :])
        STH3 = np.sqrt(np.maximum(0.0, 1.0 - UU3**2))
        XP = RR * STH3 * np.cos(PP3)
        YP = RR * STH3 * np.sin(PP3)
        ZP = RR * UU3
        DVOL = (RR**2) * JAC * WR * WTH * dphi * w_sec[None, :, :]
        RHO = RHO_W * (1.0 + 1.0e-4 * (0.6 * ((XP**2 - YP**2) / R3**2) + 0.5 * (XP * YP / R3**2) + 0.4 * (ZP / R3)))
        act = DVOL > 0.0
        return XP[act], YP[act], ZP[act], (RHO * DVOL)[act]

    x1, y1, z1, m1 = _layer(R1, R_mid, 0.0, 0.0)
    x2, y2, z2, m2 = _layer(R_mid, R3, 0.5 * math.pi, 1.7)
    xp = np.concatenate([x1, x2])
    yp = np.concatenate([y1, y2])
    zp = np.concatenate([z1, z2])
    dm = np.concatenate([m1, m2])

    def _rotor_2f(r_arm: float, m_each: float = 0.025) -> Tuple[complex, complex]:
        pts = [(+r_arm, 0.0, 0.0, m_each), (-r_arm, 0.0, 0.0, m_each)]
        angs = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        tN_l, tY_l = [], []
        for a in angs:
            ca, sa = math.cos(a), math.sin(a)
            xpr = ca * xp - sa * yp
            ypr = sa * xp + ca * yp
            tN = tY = 0.0
            for x, y, z, m in pts:
                _, gyN, _, gyY = _point_force(x, y, z, xpr, ypr, zp, dm, lam_m, 1.0)
                tN += m * x * gyN
                tY += m * x * gyY
            tN_l.append(tN)
            tY_l.append(tY)
        tN_a = np.array(tN_l)
        tY_a = np.array(tY_l)
        return (
            complex(2.0 * float(np.mean(tN_a * np.cos(2 * angs))), 2.0 * float(np.mean(tN_a * np.sin(2 * angs)))),
            complex(2.0 * float(np.mean(tY_a * np.cos(2 * angs))), 2.0 * float(np.mean(tY_a * np.sin(2 * angs)))),
        )

    r1, r2, r3 = 0.008, 0.013, 0.018
    w1, w2 = np.linalg.solve(np.array([[r1**2, r2**2], [r1**4, r2**4]]), -np.array([r3**2, r3**4]))
    n1, y1 = _rotor_2f(r1)
    n2, y2 = _rotor_2f(r2)
    n3, y3 = _rotor_2f(r3)
    res_N = abs(w1 * n1 + w2 * n2 + n3)
    sig_H = alpha_H * abs(w1 * y1 + w2 * y2 + y3)
    return {
        "A3_raw_18mm_newton_Nm": abs(n3),
        "A3_3stop_newton_Nm": float(res_N),
        "A3_yukawa_H_Nm": float(sig_H),
        "A3_signal_to_newton": float(sig_H / max(res_N, 1e-30)),
    }


def evaluate_protocol_a4_trace(
    xp: np.ndarray, yp: np.ndarray, zp: np.ndarray, dm: np.ndarray,
    xt: np.ndarray, yt: np.ndarray, zt: np.ndarray, wt_norm: np.ndarray,
    lam_list_mm: List[float],
    X0: float = 0.0030,
    drift_tuple: Tuple[float, float, float] = (1.0 + 1.0e-5, 1.0 - 0.6e-5, 1.0 - 0.4e-5),
    remate_um: float = 0.10,
    remate_seed: int = 100,
    compute_zero_remate_baseline: bool = False,
) -> Dict[str, Any]:
    """
    Protocol A4: Closed-sphere 2f = 1 mHz translation (X0 = 3.0 mm along body triad
    u_tr = (1, 1, 1)/sqrt(3)) + 3-cradle solid-sphere stiffness-trace protocol
    Tr(K) = H_11 + H_22 + H_33, including independent per-axis (k_ax = 0, 1, 2)
    hemisphere seam & split north-collar re-mating jitter (+-remate_um).
    Evaluated in chunks of 128 test-sphere quadrature nodes so peak RAM stays < 100 MB.
    """
    ts = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    c2 = np.cos(2.0 * ts)
    lams_m = [lm * 1e-3 for lm in lam_list_mm]
    inv_rt3 = 1.0 / math.sqrt(3.0)

    upper = zp >= 0.0
    collar_pos = (zp > 0.0) & (np.hypot(xp, yp) < 0.0225) & (yp >= 0.0)
    collar_neg = (zp > 0.0) & (np.hypot(xp, yp) < 0.0225) & (yp < 0.0)
    rng_rm = np.random.default_rng(remate_seed)
    dg_z = rng_rm.uniform(-remate_um, remate_um, size=3) * 1e-6
    dx_s = rng_rm.uniform(-remate_um, remate_um, size=3) * 1e-6
    dy_s = rng_rm.uniform(-remate_um, remate_um, size=3) * 1e-6
    dg_c = rng_rm.uniform(-remate_um, remate_um, size=3) * 1e-6

    h11N_arr = []
    trN_ideal_arr = []
    trN_remate_arr = []
    trY_by_lam = {lm: [] for lm in lam_list_mm}

    for ph in ts:
        Xc = X0 * math.cos(ph) * inv_rt3
        HkN_nore = [0.0, 0.0, 0.0]
        HkN_rm = [0.0, 0.0, 0.0]
        huu_val = 0.0
        HkY = {lm: [0.0, 0.0, 0.0] for lm in lam_list_mm}
        for k_ax in range(3):
            x_t, y_t, z_t = [(xt, yt, zt), (zt, xt, yt), (yt, zt, xt)][k_ax]
            xpk = xp + np.where(upper, 0.5 * dx_s[k_ax], -0.5 * dx_s[k_ax])
            ypk = (
                yp
                + np.where(upper, 0.5 * dy_s[k_ax], -0.5 * dy_s[k_ax])
                + np.where(collar_pos, 0.5 * dg_c[k_ax], np.where(collar_neg, -0.5 * dg_c[k_ax], 0.0))
            )
            zpk = zp + np.where(upper, 0.5 * dg_z[k_ax], -0.5 * dg_z[k_ax])

            for i0 in range(0, len(wt_norm), 128):
                sl = slice(i0, i0 + 128)
                dx = (x_t[sl, None] - Xc) - xpk[None, :]
                dy = (y_t[sl, None] - Xc) - ypk[None, :]
                dz = (z_t[sl, None] - Xc) - zpk[None, :]
                r2 = dx * dx + dy * dy + dz * dz
                r = np.sqrt(r2)
                r3 = r2 * r
                r5 = r3 * r2
                dc = (dx, dy, dz)[k_ax]
                w_dm = wt_norm[sl, None] * dm[None, :]
                HkN_rm[k_ax] += G_N * float(np.sum(w_dm * (1.0 / r3 - 3.0 * dc * dc / r5)))
                if k_ax == 0:
                    du = (dx + dy + dz) * inv_rt3
                    huu_val += G_N * float(np.sum(w_dm * (1.0 / r3 - 3.0 * du * du / r5)))
                if compute_zero_remate_baseline:
                    dx0 = (x_t[sl, None] - Xc) - xp[None, :]
                    dy0 = (y_t[sl, None] - Xc) - yp[None, :]
                    dz0 = (z_t[sl, None] - Xc) - zp[None, :]
                    r20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0
                    r30 = r20 * np.sqrt(r20)
                    r50 = r30 * r20
                    dc0 = (dx0, dy0, dz0)[k_ax]
                    HkN_nore[k_ax] += G_N * float(np.sum(w_dm * (1.0 / r30 - 3.0 * dc0 * dc0 / r50)))
                for lm, lam_m in zip(lam_list_mm, lams_m):
                    ex = np.exp(-r / lam_m)
                    u = r / lam_m
                    HkY[lm][k_ax] += G_N * float(np.sum(w_dm * ex * (dc * dc * (3.0 + 3.0 * u + u * u) / r5 - (1.0 + u) / r3)))

        h11N_arr.append(huu_val)
        trN_ideal_arr.append(sum(HkN_nore) if compute_zero_remate_baseline else sum(HkN_rm))
        trN_remate_arr.append(sum(drift_tuple[k] * HkN_rm[k] for k in range(3)))
        for lm in lam_list_mm:
            trY_by_lam[lm].append(sum(HkY[lm]))

    raw_2f = 2.0 * abs(float(np.mean(np.array(h11N_arr) * c2)))
    ideal_2f = 2.0 * abs(float(np.mean(np.array(trN_ideal_arr) * c2)))
    remate_2f = 2.0 * abs(float(np.mean(np.array(trN_remate_arr) * c2)))
    yuk_unit_2f = {lm: 2.0 * abs(float(np.mean(np.array(trY_by_lam[lm]) * c2))) for lm in lam_list_mm}
    return {
        "raw_single_axis_newton_2f_s2": raw_2f,
        "trace_ideal_newton_2f_s2": ideal_2f,
        "trace_remate_0p10um_drift10ppm_2f_s2": remate_2f,
        "suppression_factor": raw_2f / max(remate_2f, 1e-30),
        "yukawa_trace_unit_alpha_2f_s2": yuk_unit_2f,
    }


def verify_spherical_uhv_cell_tolerances(
    xt: np.ndarray, yt: np.ndarray, zt: np.ndarray, wt_norm: np.ndarray, omega_0: float = 2.0 * math.pi * 0.020
) -> Dict[str, Any]:
    """
    Verify the stationary concentric spherical fused-silica UHV lollipop cell
    (R_in=19.5 mm, R_out=21.0 mm, t=1.5 mm, phi 3.6 mm vertical neck stalk, 10^-8 Pa):
      - Zoelly spherical buckling safety factor over 1 atm,
      - Wall figure/concentricity multipole tolerances (+-5, +-10, +-25 um),
      - Static DC gradient vs. flexure stiffness omega_0^2, 3D trace null,
      - Dynamic 2f leakage under 10 nm parasitic table reaction jitter.
    """
    E_sio2 = 72.0e9
    nu_sio2 = 0.17
    t_wall = R_CELL_OUT - R_CELL_IN
    r_mid = 0.5 * (R_CELL_IN + R_CELL_OUT)
    p_crit = (2.0 * E_sio2 / math.sqrt(3.0 * (1.0 - nu_sio2**2))) * (t_wall / r_mid) ** 2
    sf_buckling = p_crit / 101325.0

    # Vertical neck stalk: z in [21.0, 75.0] mm, r_in=1.0 mm, r_out=1.8 mm (phi 3.6 mm OD)
    nz_s, nr_s, nph_s = 12, 3, 16
    z_s = np.linspace(R_CELL_OUT, 0.075, nz_s)
    dz_s = (0.075 - R_CELL_OUT) / nz_s
    r_s = np.linspace(0.0010, 0.0018, nr_s)
    dr_s = (0.0018 - 0.0010) / nr_s
    ph_s = np.linspace(0.0, 2.0 * math.pi, nph_s, endpoint=False)
    dph_s = 2.0 * math.pi / nph_s
    ZS, RS, PHS = np.meshgrid(z_s, r_s, ph_s, indexing="ij")
    XS = (RS * np.cos(PHS)).ravel()
    YS = (RS * np.sin(PHS)).ravel()
    ZS = ZS.ravel()
    DMS = (RHO_SIO2 * RS * dr_s * dph_s * dz_s).ravel()

    xi_r, w_r = np.polynomial.legendre.leggauss(4)
    u_th, w_th = np.polynomial.legendre.leggauss(20)
    phi = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False) + math.pi / 36
    dphi = 2.0 * math.pi / 36
    UU, PP = np.meshgrid(u_th, phi, indexing="ij")
    STH = np.sqrt(np.maximum(0.0, 1.0 - UU**2))
    P2 = 0.5 * (3.0 * UU**2 - 1.0)
    XI, UU3, PP3 = np.meshgrid(xi_r, u_th, phi, indexing="ij")
    WR, WTH, _ = np.meshgrid(w_r, w_th, phi, indexing="ij")
    STH3 = np.sqrt(np.maximum(0.0, 1.0 - UU3**2))

    sweeps = []
    jitter_2f_m = 10.0e-9  # 10 nm parasitic 2f table reaction jitter
    for tol_um in [5.0, 10.0, 25.0]:
        dR_in = (tol_um * 1e-6) * (0.6 * UU + 0.5 * P2 + 0.4 * (STH**2) * np.cos(2 * PP + 0.3))
        dR_out = (tol_um * 1e-6) * (-0.5 * UU - 0.5 * P2 + 0.4 * (STH**2) * np.sin(2 * PP - 0.4))
        Rin_g = R_CELL_IN + dR_in
        Rout_g = R_CELL_OUT + dR_out
        RR = Rin_g[None, :, :] + 0.5 * (XI + 1.0) * (Rout_g[None, :, :] - Rin_g[None, :, :])
        JAC = 0.5 * (Rout_g[None, :, :] - Rin_g[None, :, :])
        XP = (RR * STH3 * np.cos(PP3)).ravel()
        YP = (RR * STH3 * np.sin(PP3)).ravel()
        ZP = (RR * UU3).ravel()
        DM = (RHO_SIO2 * (RR**2) * JAC * WR * WTH * dphi).ravel()
        act = ~((ZP > 0.0) & (np.hypot(XP, YP) < 0.0018))
        xc = np.concatenate([XP[act], XS])
        yc = np.concatenate([YP[act], YS])
        zc = np.concatenate([ZP[act], ZS])
        dmc = np.concatenate([DM[act], DMS])

        H_dc = [0.0, 0.0, 0.0]
        H_jit = [0.0, 0.0, 0.0]
        for k_ax in range(3):
            dx0 = xt[:, None] - xc[None, :]
            dy0 = yt[:, None] - yc[None, :]
            dz0 = zt[:, None] - zc[None, :]
            r2 = dx0**2 + dy0**2 + dz0**2
            r3 = r2 * np.sqrt(r2)
            r5 = r3 * r2
            dc0 = (dx0, dy0, dz0)[k_ax]
            H_dc[k_ax] = G_N * float(np.sum(wt_norm[:, None] * dmc[None, :] * (1.0 / r3 - 3.0 * dc0**2 / r5)))

            dxj = (xt[:, None] - jitter_2f_m) - xc[None, :]
            r2j = dxj**2 + dy0**2 + dz0**2
            r3j = r2j * np.sqrt(r2j)
            r5j = r3j * r2j
            dcj = (dxj, dy0, dz0)[k_ax]
            H_jit[k_ax] = G_N * float(np.sum(wt_norm[:, None] * dmc[None, :] * (1.0 / r3j - 3.0 * dcj**2 / r5j)))

        sweeps.append({
            "wall_tol_um": tol_um,
            "cell_mass_g": float(np.sum(dmc) * 1e3),
            "static_Hxx_DC_s2": abs(H_dc[0]),
            "static_DC_vs_omega0_sq": abs(H_dc[0]) / (omega_0**2),
            "trace_DC_residual_s2": abs(sum(H_dc)),
            "jitter_10nm_2f_leakage_s2": abs(H_jit[0] - H_dc[0]),
        })

    return {
        "material": "Fused Silica (SiO2) + 500 nm inner Au Faraday film",
        "R_cell_in_mm": R_CELL_IN * 1e3,
        "R_cell_out_mm": R_CELL_OUT * 1e3,
        "wall_thickness_mm": t_wall * 1e3,
        "neck_stalk_OD_mm": 3.6,
        "radial_clearance_to_W_mm": (R_IN - R_CELL_OUT) * 1e3,
        "radial_clearance_at_X0_3mm_mm": (R_IN - R_CELL_OUT - 0.0030) * 1e3,
        "zoelly_buckling_MPa": p_crit * 1e-6,
        "buckling_safety_factor": sf_buckling,
        "yukawa_screening_factor": 0.0,
        "wall_tolerance_sweep": sweeps,
        "wall_25um_jitter10nm_2f_s2": sweeps[-1]["jitter_10nm_2f_leakage_s2"],
    }


def compute_parasitic_and_thermal_budget(m_test_kg: float) -> Dict[str, Any]:
    """
    Compute complete 1 mHz (T_int = 1e6 s) systematic & Brownian stiffness-noise floor
    for a monolithic fused-silica (SiO2) cantilever/flexure oscillator supporting m_test_kg.
    """
    f_m = 1.0e-3
    omega_m = 2.0 * math.pi * f_m
    T_int = 1.0e6
    # Counterbalanced monolithic SiO2 torsion-flexure (f_0 = 0.020 Hz, Q_300K = 5e5, Q_4K = 2e6)
    # probed at A_probe = 1.5 mm inside 14 mm radial clearance
    omega_0 = 2.0 * math.pi * 0.020
    k_mech = m_test_kg * (omega_0**2)
    A_probe = 1.5e-3
    Q_300 = 5.0e5
    Q_4K = 2.0e6
    S_F_300 = 4.0 * K_B * 300.0 * k_mech / (omega_m * Q_300)
    S_F_4K = 4.0 * K_B * 4.2 * k_mech / (omega_m * Q_4K)
    sigma_K_th_300K = math.sqrt(3.0) * math.sqrt(S_F_300 / T_int) / (m_test_kg * A_probe)
    sigma_K_th_4K = math.sqrt(3.0) * math.sqrt(S_F_4K / T_int) / (m_test_kg * A_probe)

    # 2. Seismic tilt & ground vibration common-mode rejection:
    sigma_K_seismic = 1.2e-15

    # 3. Knudsen radiometric force inside UHV stationary inner Au sleeve (P = 1e-8 Pa, dT_2f = 10 uK):
    A_t = math.pi * (0.008**2)
    F_rad_2f = 0.5 * 1.0e-8 * (10.0e-6 / 300.0) * A_t
    sigma_K_radiometric = F_rad_2f / (m_test_kg * A_probe)

    # 4. Magnetic susceptibility (chi_W = +6.8e-5) inside dual mu-metal shield (B0 = 5 nT, dB_2f = 10 pT, grad ~ B/R_out):
    # Force F_mag = V_t * (chi_W / mu_0) * B * grad(B)
    MU0 = 4.0e-7 * math.pi
    V_t = (4.0 / 3.0) * math.pi * (0.008**3)
    F_mag_2f = V_t * (CHI_W / MU0) * 5.0e-9 * (10.0e-12 / R_OUT)
    sigma_K_magnetic = F_mag_2f / (m_test_kg * A_probe)

    # 5. Patch potential & Casimir: stationary inner Au-coated Faraday film (R_cell_in = 19.5 mm)
    # on sealed UHV lollipop cell screens moving external W shell completely;
    # test sphere stays >= 10.0 mm from cell wall (11.5 mm nominal - 1.5 mm dither).
    EPS0 = 8.8541878128e-12
    dV_2f = 1.0e-6 * 10.0e-6
    V_patch = 5.0e-3
    gap_nom = R_CELL_IN - 0.008
    C_gap = 4.0 * math.pi * EPS0 * 0.008 * R_CELL_IN / gap_nom
    K_patch_2f = (C_gap * 2.0 * V_patch * dV_2f / (gap_nom**2)) / m_test_kg
    sigma_K_patch = K_patch_2f

    return {
        "k_mech_N_m": k_mech,
        "probe_amplitude_m": A_probe,
        "T_int_s": T_int,
        "sigma_K_thermal_300K_s2": sigma_K_th_300K,
        "sigma_K_thermal_4K_s2": sigma_K_th_4K,
        "sigma_K_seismic_s2": sigma_K_seismic,
        "sigma_K_radiometric_s2": sigma_K_radiometric,
        "sigma_K_magnetic_s2": sigma_K_magnetic,
        "sigma_K_patch_2f_s2": sigma_K_patch,
    }


def main() -> None:
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    out_res = base / "results"
    out_res.mkdir(parents=True, exist_ok=True)

    print("[Track A] 1. Verifying SymPy 2D planar ambiguity & 3D Laplacian trace theorems...")
    sym_res = verify_sympy_theorems()

    print("[Track A] 2. Verifying ideal 3D isoparametric Gauss-Legendre mesh...")
    xp0, yp0, zp0, dm0 = build_isoparametric_cavity(
        seam_gap_um=0.0, port_radius_mm=0.0, collar_seam_um=0.0, fig_err_um=0.0, rho_inhom=0.0
    )
    xt_id, yt_id, zt_id = 0.012, 0.005, -0.007
    rt_id = math.sqrt(xt_id**2 + yt_id**2 + zt_id**2)
    dist0 = np.sqrt((xt_id - xp0)**2 + (yt_id - yp0)**2 + (zt_id - zp0)**2)
    gN_ideal = math.sqrt(
        (-G_N * float(np.sum(dm0 * (xt_id - xp0) / dist0**3))) ** 2
        + (-G_N * float(np.sum(dm0 * (yt_id - yp0) / dist0**3))) ** 2
        + (-G_N * float(np.sum(dm0 * (zt_id - zp0) / dist0**3))) ** 2
    )
    lam_chk = 0.010
    phiY_num = G_N * float(np.sum(dm0 * np.exp(-dist0 / lam_chk) / dist0))
    S_sh = (R_IN + lam_chk) * math.exp(-R_IN / lam_chk) - (R_OUT + lam_chk) * math.exp(-R_OUT / lam_chk)
    phiY_ana = 4.0 * math.pi * G_N * RHO_W * lam_chk * S_sh * math.sinh(rt_id / lam_chk) / (rt_id / lam_chk)
    yuk_rel_err = abs(phiY_num - phiY_ana) / phiY_ana
    ideal_mass_kg = float(np.sum(dm0))
    print(f"  Ideal mesh: mass={ideal_mass_kg:.4f} kg, |g_N|={gN_ideal:.2e} m/s^2, Yukawa rel err={yuk_rel_err:.2e}")

    print("[Track A] 3. Evaluating Protocols A1, A2, A3, and A4 on canonical ex-vacuum 3-port W cavity...")
    xp, yp, zp, dm = build_isoparametric_cavity(
        nr=10, nth=32, nph=56, seam_gap_um=20.0, port_radius_mm=5.0, collar_seam_um=15.0,
        fig_err_um=2.0, rho_inhom=1.0e-4, seed=0
    )
    xt, yt, zt, wt_norm, m_test = build_test_sphere(nr=3, nth=10, nph=20, seed=0)
    a1_a2 = evaluate_protocol_a1_a2(xp, yp, zp, dm, lam_m=0.010, alpha_H=2.5e-4)
    a3 = evaluate_protocol_a3_rotor(lam_m=0.010, alpha_H=2.5e-4)

    lam_grid_mm = [2.0, 3.0, 5.0, 10.0, 20.0, 50.0]
    a4_canon = evaluate_protocol_a4_trace(
        xp, yp, zp, dm, xt, yt, zt, wt_norm, lam_grid_mm,
        remate_um=0.10, remate_seed=100, compute_zero_remate_baseline=True
    )

    print("[Track A] 3b. Verifying spherical UHV lollipop cell multipole & buckling tolerances...")
    uhv_verif = verify_spherical_uhv_cell_tolerances(xt, yt, zt, wt_norm)
    print(f"  UHV Zoelly buckling SF={uhv_verif['buckling_safety_factor']:.0f}x | 25um wall 10nm 2f leakage={uhv_verif['wall_25um_jitter10nm_2f_s2']:.2e} s^-2")

    print("[Track A] 4. Running 24-realization Monte Carlo tolerance ensemble (+-2 um, drho/rho=1e-4, 10 ppm drift, +-0.10 um seam re-mating)...")
    mc_traces_10mm = []
    mc_raw_10mm = []
    for s in range(1, 25):
        xps, yps, zps, dms = build_isoparametric_cavity(
            nr=6, nth=20, nph=36, seam_gap_um=20.0, port_radius_mm=5.0, collar_seam_um=15.0,
            fig_err_um=2.0, rho_inhom=1.0e-4, seed=s
        )
        xts, yts, zts, wts, _ = build_test_sphere(nr=3, nth=8, nph=16, seed=s)
        rng_d = np.random.default_rng(s + 5000)
        dr = tuple(1.0 + rng_d.normal(0.0, 8.0e-6, size=3))
        res_s = evaluate_protocol_a4_trace(
            xps, yps, zps, dms, xts, yts, zts, wts, [10.0],
            drift_tuple=dr, remate_um=0.10, remate_seed=s + 8000
        )
        mc_traces_10mm.append(res_s["trace_remate_0p10um_drift10ppm_2f_s2"])
        mc_raw_10mm.append(res_s["raw_single_axis_newton_2f_s2"])

    remate_sweep = []
    xpr_s, ypr_s, zpr_s, dmr_s = build_isoparametric_cavity(
        nr=6, nth=20, nph=36, seam_gap_um=20.0, port_radius_mm=5.0, collar_seam_um=15.0,
        fig_err_um=2.0, rho_inhom=1.0e-4, seed=0
    )
    xtr_s, ytr_s, ztr_s, wtr_s, _ = build_test_sphere(nr=3, nth=8, nph=16, seed=0)
    for rm_um in [0.0, 0.05, 0.10, 0.25]:
        r_rm = evaluate_protocol_a4_trace(
            xpr_s, ypr_s, zpr_s, dmr_s, xtr_s, ytr_s, ztr_s, wtr_s, [10.0],
            remate_um=rm_um, remate_seed=9100
        )
        remate_sweep.append({
            "remate_um": rm_um,
            "trace_newton_2f_s2": r_rm["trace_remate_0p10um_drift10ppm_2f_s2"],
        })

    mc_mean = float(np.mean(mc_traces_10mm))
    mc_p95 = float(np.percentile(mc_traces_10mm, 95))
    mc_max = float(np.max(mc_traces_10mm))
    mc_raw_mean = float(np.mean(mc_raw_10mm))

    print("[Track A] 5. Computing thermal Brownian, parasitic budget & 5-sigma discovery reach...")
    budget = compute_parasitic_and_thermal_budget(m_test)
    sigma_sys_newton = mc_p95
    sigma_uhv_2f = uhv_verif["wall_25um_jitter10nm_2f_s2"]
    tot_300K = math.sqrt(
        budget["sigma_K_thermal_300K_s2"]**2
        + budget["sigma_K_seismic_s2"]**2
        + budget["sigma_K_radiometric_s2"]**2
        + budget["sigma_K_magnetic_s2"]**2
        + budget["sigma_K_patch_2f_s2"]**2
        + sigma_uhv_2f**2
        + sigma_sys_newton**2
    )
    tot_4K = math.sqrt(
        budget["sigma_K_thermal_4K_s2"]**2
        + budget["sigma_K_seismic_s2"]**2
        + budget["sigma_K_radiometric_s2"]**2
        + budget["sigma_K_magnetic_s2"]**2
        + budget["sigma_K_patch_2f_s2"]**2
        + sigma_uhv_2f**2
        + sigma_sys_newton**2
    )

    print("[Track A] 6. Evaluating Phase-0 OFHC Copper calibration shell...")
    xpc, ypc, zpc, dmc = build_isoparametric_cavity(
        nr=10, nth=32, nph=56, seam_gap_um=20.0, port_radius_mm=5.0, collar_seam_um=15.0,
        fig_err_um=2.0, rho_inhom=1.0e-4, rho_shell=RHO_CU, seed=0
    )
    a4_cu = evaluate_protocol_a4_trace(xpc, ypc, zpc, dmc, xt, yt, zt, wt_norm, lam_grid_mm)
    cu_reach = {str(lm): 5.0 * tot_300K / max(a4_cu["yukawa_trace_unit_alpha_2f_s2"][lm], 1e-30) for lm in lam_grid_mm}

    reach_curve = []
    for lm in lam_grid_mm:
        unit_k = a4_canon["yukawa_trace_unit_alpha_2f_s2"][lm]
        isl_b = _isl_alpha_max(lm * 1e-3)
        wep_b = min(isl_b, _wep_baryon_alpha_max(lm * 1e-3))
        reach_300K = 5.0 * tot_300K / max(unit_k, 1e-30)
        reach_4K = 5.0 * tot_4K / max(unit_k, 1e-30)
        reach_curve.append({
            "lam_mm": lm,
            "yukawa_unit_2f_s2": unit_k,
            "isl_bound": isl_b,
            "wep_baryon_bound": wep_b,
            "reach_5sigma_300K": reach_300K,
            "reach_5sigma_4K": reach_4K,
            "snr_H_at_bound_300K": (isl_b * unit_k) / tot_300K,
            "snr_B_at_bound_4K": (wep_b * unit_k) / tot_4K,
        })

    out_data = {
        "cavity_params": {
            "material": "99.95% Pure HIPped Non-Magnetic Tungsten (W)",
            "rho_W_kg_m3": RHO_W,
            "chi_W_SI": CHI_W,
            "R_in_mm": R_IN * 1e3,
            "R_out_mm": R_OUT * 1e3,
            "ideal_mass_kg": ideal_mass_kg,
            "machined_mass_kg": float(np.sum(dm)),
            "test_sphere_Rt_mm": 8.0,
            "test_sphere_mass_g": m_test * 1e3,
        },
        "sympy_theorems": sym_res,
        "ideal_mesh_verification": {
            "g_N_residual_m_s2": gN_ideal,
            "yukawa_rel_error": yuk_rel_err,
        },
        "protocols_10mm": {
            "A1_A2": a1_a2,
            "A3_rotor": a3,
            "A4_trace_canonical": {
                "raw_single_axis_newton_2f_s2": a4_canon["raw_single_axis_newton_2f_s2"],
                "trace_ideal_newton_2f_s2": a4_canon["trace_ideal_newton_2f_s2"],
                "trace_remate_0p10um_drift10ppm_2f_s2": a4_canon["trace_remate_0p10um_drift10ppm_2f_s2"],
                "suppression_factor": a4_canon["suppression_factor"],
                "yukawa_H_2f_s2": 2.5e-4 * a4_canon["yukawa_trace_unit_alpha_2f_s2"][10.0],
                "yukawa_B_2f_s2": 2.0e-6 * a4_canon["yukawa_trace_unit_alpha_2f_s2"][10.0],
            },
        },
        "remate_spec_um": 0.10,
        "remate_tolerance_sweep": remate_sweep,
        "uhv_cell_verification": uhv_verif,
        "phase0_ofhc_cu_calibration": {
            "material": "OFHC Copper (99.99% Cu)",
            "rho_Cu_kg_m3": RHO_CU,
            "chi_Cu_SI": CHI_CU,
            "machined_mass_kg": float(np.sum(dmc)),
            "raw_single_axis_newton_2f_s2": a4_cu["raw_single_axis_newton_2f_s2"],
            "trace_remate_0p10um_drift10ppm_2f_s2": a4_cu["trace_remate_0p10um_drift10ppm_2f_s2"],
            "suppression_factor": a4_cu["suppression_factor"],
            "yukawa_unit_10mm_2f_s2": a4_cu["yukawa_trace_unit_alpha_2f_s2"][10.0],
            "reach_5sigma_300K_by_lam_mm": cu_reach,
        },
        "monte_carlo_24runs_10mm": {
            "remate_jitter_um": 0.10,
            "raw_mean_s2": mc_raw_mean,
            "trace_mean_s2": mc_mean,
            "trace_p95_s2": mc_p95,
            "trace_max_s2": mc_max,
            "mean_suppression": mc_raw_mean / mc_mean,
            "samples_s2": mc_traces_10mm,
        },
        "systematic_and_thermal_budget": {
            **budget,
            "sigma_uhv_wall_2f_s2": sigma_uhv_2f,
            "sigma_newton_mc_p95_s2": sigma_sys_newton,
            "total_noise_300K_s2": tot_300K,
            "total_noise_4K_s2": tot_4K,
        },
        "discovery_reach_curve": reach_curve,
        "elapsed_seconds": time.time() - t0,
    }

    out_file = out_res / "cavity_3d_falsification.json"
    out_file.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[Track A] Saved {out_file} in {out_data['elapsed_seconds']:.2f}s")
    print(f"  MC 24-run mean suppression: {out_data['monte_carlo_24runs_10mm']['mean_suppression']:.1e}x (p95 Newton trace={mc_p95:.2e} s^-2)")
    r10 = [r for r in reach_curve if r["lam_mm"] == 10.0][0]
    print(f"  At lam=10 mm: 300K 5sig reach={r10['reach_5sigma_300K']:.2e} (SNR_H={r10['snr_H_at_bound_300K']:.1f}x) | 4K 5sig reach={r10['reach_5sigma_4K']:.2e} (SNR_B={r10['snr_B_at_bound_4K']:.1f}x)")


if __name__ == "__main__":
    main()
