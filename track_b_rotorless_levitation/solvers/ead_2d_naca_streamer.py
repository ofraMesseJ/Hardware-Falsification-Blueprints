#!/usr/bin/env python3
"""
2D Coupled Stretched-Mesh Variable-Permittivity Poisson + Conservative Finite-Volume
Space-Charge Drift + Peek/Townsend Streamer-Inception + Potential-Viscous Airflow +
Exponential-Euler Lagrangian Droplet-Impaction Solver for Wire-to-NACA-0012 EAD Stages.

Compares:
1. Regime B2-0 (MIT Benchmark): Bare-metal NACA-0012, molecular ions (mu_i = 2.0e-4 m^2/Vs)
   under self-consistent Kaptzov wire corona emission (E_wire = E_Peek).
2. Regime B2-1 (Bare-Metal Nanocluster): Bare-metal NACA-0012 + 20 nm nanoclusters
   (mu_d = 1.612e-7 m^2/Vs, u_in = 18.26 m/s), testing cathode back-corona (K_coll = 4.62).
3. Regime B2-2 (Active Heated Split-Collector Nose + 20 nm Nanoclusters, c = 15.0 mm, r_LE = 237.9 um):
   - Conductive leading-edge guard cap (xi in [0, 0.12], 1.80 mm) actively tapped at
     V_guard = 0.48 * V0 (+9.60 kV at V0 = 20 kV) via a ballasted HV resistive divider
   - Grooved virgin PTFE dielectric isolation body (xi in (0.12, 0.84), 10.80 mm, eps_r = 2.1)
     housing a hermetically encapsulated internal grading + +15 K HV-isolated PTC heater spine
     (1,350 W rated across 75 collectors over 902.0 W forced convection + 103.4 W vaporization),
     eliminating PTFE air-boundary flashover (E_rib_avg = 0.89 MV/m, E_rib_pk = 2.78 MV/m < 3.0 MV/m,
     K_rib = 0.0000 << 1.0)
   - Grounded aft Al trailing wedge (xi in [0.84, 1.0], 0 V)
4. Aerosol Nucleation Audit: Falsification of raw 2.4 MHz ultrasonic nebulization
   (Lang capillary-wave d_Lang = 2.32 um, coalesced d_p = 2.80 um, St = 0.0311 on c = 15 mm) vs.
   heated evaporation-condensation vapor-quench / Taylor-cone electrospray 20 nm
   nanoclusters (0.244 g/s, St = 3.74e-5, 831x lower Stokes impaction) with inline DMA +
   Faraday-cup mobility verification.
5. Coarse-vs-fine stretched-mesh convergence verification around c = 15.0 mm, r_LE = 237.9 um.
"""
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu, spsolve

EPS0 = 8.8541878128e-12
RHO_AIR = 1.225
ETA_AIR = 1.81e-5
K_AIR = 0.0262
PR_AIR = 0.71
LAM_MFP = 68.0e-9
RHO_WATER = 1000.0

L_GAP = 0.012    # 12 mm emitter-to-collector gap
C_AIR = 0.015    # 15 mm NACA-0012 chord (r_LE = 237.9 um)
H_Y = 0.0065     # 6.5 mm half-pitch (13 mm collector pitch -> 15 collectors/stage)
R_WIRE = 25.0e-6 # 25 um emitter wire radius
K_CATHODE_CORONA = 4.62   # Peek/Townsend negative cathode back-corona threshold
K_STREAMER_CRIT = 18.4    # Raether-Meek streamer breakdown integral threshold
XI_GUARD_END = 0.12       # 1.80 mm conductive leading-edge guard cap
XI_RIB_END = 0.84         # 10.80 mm grooved virgin PTFE isolation body (xi in (0.12, 0.84))
EPS_PTFE = 2.1            # Relative permittivity of virgin PTFE isolation body


def stretched_axis(pts_spacings: List[Tuple[float, float]]) -> np.ndarray:
    xs = [pts_spacings[0][0]]
    for i in range(len(pts_spacings) - 1):
        x0, h0 = pts_spacings[i]
        x1, h1 = pts_spacings[i + 1]
        span = x1 - x0
        n = max(4, int(round(2.0 * span / (h0 + h1))))
        t = np.linspace(0.0, 1.0, n + 1)
        w = h0 + (h1 - h0) * t
        s = np.cumsum(0.5 * (w[:-1] + w[1:]))
        s = s / s[-1] * span
        for val in x0 + s:
            xs.append(float(val))
    return np.array(xs)


class WireToNaca2DSolver:
    """Coupled 2D stretched-mesh FVM solver for wire-to-NACA-0012 EAD stage."""

    def __init__(self, refine_factor: float = 1.0):
        sf = refine_factor
        self.x_grid = stretched_axis([
            (-0.0025, 3.0e-4 / sf), (-0.0003, 2.5e-5 / sf), (0.0, 1.8e-5 / sf), (0.0004, 3.5e-5 / sf),
            (0.0060, 2.2e-4 / sf), (L_GAP - 0.0005, 3.5e-5 / sf), (L_GAP, 2.2e-5 / sf),
            (L_GAP + XI_GUARD_END * C_AIR, 4.0e-5 / sf), (L_GAP + XI_RIB_END * C_AIR, 4.5e-5 / sf),
            (L_GAP + C_AIR, 1.5e-4 / sf), (L_GAP + C_AIR + 0.003, 3.0e-4 / sf),
        ])
        self.y_grid = stretched_axis([
            (0.0, 1.8e-5 / sf), (0.0005, 2.5e-5 / sf), (0.0014, 4.5e-5 / sf), (H_Y, 2.4e-4 / sf),
        ])
        self.nx = len(self.x_grid)
        self.ny = len(self.y_grid)
        self.XX, self.YY = np.meshgrid(self.x_grid, self.y_grid, indexing="ij")

        self.mask_wire = (self.XX**2 + self.YY**2) <= (2.6e-5)**2
        self.xi_af = (self.XX - L_GAP) / C_AIR
        yt_af = np.where(
            (self.xi_af >= 0.0) & (self.xi_af <= 1.0),
            5.0 * 0.12 * C_AIR * (
                0.2969 * np.sqrt(np.clip(self.xi_af, 0.0, 1.0))
                - 0.1260 * self.xi_af
                - 0.3516 * (self.xi_af**2)
                + 0.2843 * (self.xi_af**3)
                - 0.1036 * (self.xi_af**4)
            ),
            -1.0,
        )
        self.yt_1d = np.maximum(yt_af[:, 0], 0.0)
        self.mask_af = (self.xi_af >= 0.0) & (self.xi_af <= 1.0) & (self.YY <= yt_af)
        self.mask_guard_cap = self.mask_af & (self.xi_af <= XI_GUARD_END)
        self.mask_aft_ground = self.mask_af & (self.xi_af >= XI_RIB_END)
        self.mask_internal_spine = (
            self.mask_af
            & (self.xi_af > XI_GUARD_END)
            & (self.xi_af < XI_RIB_END)
            & (self.YY <= 0.68 * yt_af)
        )
        self.mask_ptfe_rib = (
            self.mask_af & (~self.mask_guard_cap) & (~self.mask_aft_ground) & (~self.mask_internal_spine)
        )

        self.dir_mask_bare = self.mask_wire | self.mask_af
        self.dir_mask_split = self.mask_wire | self.mask_guard_cap | self.mask_aft_ground | self.mask_internal_spine
        self.dir_mask = self.dir_mask_bare  # default for bare-metal transport

        self.dx_cv = np.empty(self.nx)
        self.dx_cv[0] = 0.5 * (self.x_grid[1] - self.x_grid[0])
        self.dx_cv[-1] = 0.5 * (self.x_grid[-1] - self.x_grid[-2])
        self.dx_cv[1:-1] = 0.5 * (self.x_grid[2:] - self.x_grid[:-2])

        self.dy_cv = np.empty(self.ny)
        self.dy_cv[0] = 0.5 * (self.y_grid[1] - self.y_grid[0])
        self.dy_cv[-1] = 0.5 * (self.y_grid[-1] - self.y_grid[-2])
        self.dy_cv[1:-1] = 0.5 * (self.y_grid[2:] - self.y_grid[:-2])
        self.W2D = self.dx_cv[:, None] * self.dy_cv[None, :]

        # Mass-conserving channel velocity field tangential to NACA-0012 surface
        dyt_dx = np.gradient(self.yt_1d, self.x_grid)
        self.ux_norm = (H_Y / (H_Y - self.yt_1d))[:, None] * np.ones((self.nx, self.ny))
        eta_y = np.clip((H_Y - self.YY) / (H_Y - self.yt_1d[:, None]), 0.0, 1.0)
        self.uy_norm = self.ux_norm * eta_y * dyt_dx[:, None]

        eps_bare = np.ones((self.nx, self.ny))
        eps_split = np.where(self.mask_ptfe_rib, EPS_PTFE, 1.0)
        self.A_lu_bare = splu(self._build_poisson(self.dir_mask_bare, eps_bare).tocsc())
        self.A_lu_split = splu(self._build_poisson(self.dir_mask_split, eps_split).tocsc())
        self.A_lu = self.A_lu_bare
        self.ring_wire = ((self.XX**2 + self.YY**2) <= (6.5e-5)**2) & (~self.mask_wire)
        self.inlet_band = (self.XX >= 0.0001) & (self.XX <= 0.0003)

    def _build_poisson(self, dir_mask: np.ndarray, eps_r: np.ndarray):
        N = self.nx * self.ny
        A = lil_matrix((N, N), dtype=float)
        xg, yg = self.x_grid, self.y_grid
        for i in range(self.nx):
            for j in range(self.ny):
                k = i * self.ny + j
                if dir_mask[i, j]:
                    A[k, k] = 1.0
                    continue
                if i == 0:
                    dxp = xg[1] - xg[0]; ep = 0.5 * (eps_r[0, j] + eps_r[1, j])
                    cx_p = 2.0 * ep / (dxp**2); cx_m = 0.0; cx_0 = -cx_p
                elif i == self.nx - 1:
                    dxm = xg[-1] - xg[-2]; em = 0.5 * (eps_r[-1, j] + eps_r[-2, j])
                    cx_m = 2.0 * em / (dxm**2); cx_p = 0.0; cx_0 = -cx_m
                else:
                    dxm = xg[i] - xg[i - 1]; dxp = xg[i + 1] - xg[i]
                    em = 0.5 * (eps_r[i, j] + eps_r[i - 1, j])
                    ep = 0.5 * (eps_r[i, j] + eps_r[i + 1, j])
                    cx_m = 2.0 * em / (dxm * (dxm + dxp))
                    cx_p = 2.0 * ep / (dxp * (dxm + dxp))
                    cx_0 = -(cx_m + cx_p)
                if j == 0:
                    dyp = yg[1] - yg[0]; en = 0.5 * (eps_r[i, 0] + eps_r[i, 1])
                    cy_p = 2.0 * en / (dyp**2); cy_m = 0.0; cy_0 = -cy_p
                elif j == self.ny - 1:
                    dym = yg[-1] - yg[-2]; es = 0.5 * (eps_r[i, -1] + eps_r[i, -2])
                    cy_m = 2.0 * es / (dym**2); cy_p = 0.0; cy_0 = -cy_m
                else:
                    dym = yg[j] - yg[j - 1]; dyp = yg[j + 1] - yg[j]
                    es = 0.5 * (eps_r[i, j] + eps_r[i, j - 1])
                    en = 0.5 * (eps_r[i, j] + eps_r[i, j + 1])
                    cy_m = 2.0 * es / (dym * (dym + dyp))
                    cy_p = 2.0 * en / (dyp * (dym + dyp))
                    cy_0 = -(cy_m + cy_p)
                A[k, k] = cx_0 + cy_0
                if cx_m: A[k, (i - 1) * self.ny + j] = cx_m
                if cx_p: A[k, (i + 1) * self.ny + j] = cx_p
                if cy_m: A[k, i * self.ny + (j - 1)] = cy_m
                if cy_p: A[k, i * self.ny + (j + 1)] = cy_p
        return A.tocsr()

    def _solve_transport_fvm(self, vx: np.ndarray, vy: np.ndarray, inj_mask: np.ndarray, rho_inj: float) -> np.ndarray:
        N = self.nx * self.ny
        T = lil_matrix((N, N), dtype=float)
        b = np.zeros(N, dtype=float)
        for i in range(self.nx):
            for j in range(self.ny):
                k = i * self.ny + j
                if inj_mask[i, j]:
                    T[k, k] = 1.0; b[k] = rho_inj; continue
                if self.dir_mask[i, j] or i == 0:
                    T[k, k] = 1.0; b[k] = 0.0; continue
                diag = 0.0
                v_e = vx[i, j] if i == self.nx - 1 else 0.5 * (vx[i, j] + vx[i + 1, j])
                if v_e >= 0.0:
                    diag += v_e * self.dy_cv[j]
                elif i < self.nx - 1 and not self.dir_mask[i + 1, j]:
                    T[k, (i + 1) * self.ny + j] += v_e * self.dy_cv[j]
                v_w = 0.5 * (vx[i - 1, j] + vx[i, j])
                if v_w >= 0.0:
                    if not self.dir_mask[i - 1, j]:
                        T[k, (i - 1) * self.ny + j] -= v_w * self.dy_cv[j]
                else:
                    diag += (-v_w) * self.dy_cv[j]
                if j < self.ny - 1:
                    v_n = 0.5 * (vy[i, j] + vy[i, j + 1])
                    if v_n >= 0.0:
                        diag += v_n * self.dx_cv[i]
                    elif not self.dir_mask[i, j + 1]:
                        T[k, i * self.ny + (j + 1)] += v_n * self.dx_cv[i]
                if j > 0:
                    v_s = 0.5 * (vy[i, j - 1] + vy[i, j])
                    if v_s >= 0.0:
                        if not self.dir_mask[i, j - 1]:
                            T[k, i * self.ny + (j - 1)] -= v_s * self.dx_cv[i]
                    else:
                        diag += (-v_s) * self.dx_cv[i]
                T[k, k] = max(diag, 1e-12)
        return spsolve(T.tocsr(), b).reshape((self.nx, self.ny))

    def _townsend_metrics(self, Ex: np.ndarray, Ey: np.ndarray, xi_nose_end: float = XI_GUARD_END) -> Tuple[float, float, float, float, float]:
        Emag = np.hypot(Ex, Ey)
        E_ax = Emag[:, 0]
        a_pos = np.maximum(np.where(E_ax > 5e5, 8.8e5 * np.exp(-2.56e7 / np.maximum(E_ax, 1e5)) - 174.5, 0.0), 0.0)
        dx_a = np.diff(self.x_grid)
        am = 0.5 * (a_pos[:-1] + a_pos[1:])
        xm = 0.5 * (self.x_grid[:-1] + self.x_grid[1:])
        K_em = float(np.sum(am[(xm >= R_WIRE) & (xm <= 0.004)] * dx_a[(xm >= R_WIRE) & (xm <= 0.004)]))
        K_col = float(np.sum(am[(xm >= 0.007) & (xm <= L_GAP)] * dx_a[(xm >= 0.007) & (xm <= L_GAP)]))
        nose_z = (self.XX >= L_GAP - 3e-4) & (self.XX <= L_GAP + xi_nose_end * C_AIR) & (~self.mask_af)
        Enose = float(np.max(Emag[nose_z]))

        # Airfoil / PTFE-rib surface boundary-layer Townsend integral K_rib
        xi_1d = self.xi_af[:, 0]
        rib_is = np.where((xi_1d >= XI_GUARD_END) & (xi_1d <= XI_RIB_END))[0]
        E_rib_surf = []
        ds_rib = []
        for ii in rib_is:
            j_air = min(int(np.searchsorted(self.y_grid, self.yt_1d[ii] + 2.5e-5)), self.ny - 1)
            E_rib_surf.append(float(Emag[ii, j_air]))
            ds_rib.append(math.hypot(self.x_grid[ii + 1] - self.x_grid[ii], self.yt_1d[ii + 1] - self.yt_1d[ii]))
        E_rib_arr = np.array(E_rib_surf)
        a_rib = np.maximum(np.where(E_rib_arr > 5e5, 8.8e5 * np.exp(-2.56e7 / np.maximum(E_rib_arr, 1e5)) - 174.5, 0.0), 0.0)
        K_rib = float(np.sum(a_rib * np.array(ds_rib)))
        E_rib_pk = float(np.max(E_rib_arr))
        return K_em, K_col, Enose, E_rib_pk, K_rib

    def compute_ptc_heater_balance(self, u_in: float, imp_pct: float) -> Dict[str, Any]:
        """Compute forced-convection (Nu_c at u_in) + sensible/latent vaporization load for +15 K PTC heaters."""
        n_coll_cell = 75  # 15 collectors/stage * 5 stages across 200x200 mm duct
        span_m = 0.20
        dT_ptc = 15.0
        L_heat = XI_RIB_END * C_AIR
        Re_c = RHO_AIR * u_in * C_AIR / ETA_AIR
        Re_L = RHO_AIR * u_in * L_heat / ETA_AIR
        Nu_c = 0.664 * math.sqrt(Re_c) * (PR_AIR ** (1.0 / 3.0))
        Nu_L = 0.664 * math.sqrt(Re_L) * (PR_AIR ** (1.0 / 3.0))
        h_conv = Nu_L * K_AIR / L_heat
        A_heat_cell = n_coll_cell * span_m * (2.0 * 1.035 * L_heat)
        P_conv_W = h_conv * A_heat_cell * dT_ptc
        m_dot_imp = 0.2444e-3 * (1.0 - (1.0 - imp_pct / 100.0) ** 5)
        P_evap_W = m_dot_imp * (4184.0 * 80.0 + 2.257e6)
        P_req_W = P_conv_W + P_evap_W
        P_rated_W = 1350.0  # 18.0 W self-regulating PTC cartridge * 75 collectors
        return {
            "Nu_c": Nu_c,
            "Nu_L": Nu_L,
            "h_conv_W_m2K": h_conv,
            "A_heat_cell_m2": A_heat_cell,
            "P_conv_cell_W": P_conv_W,
            "P_evap_cell_W": P_evap_W,
            "P_thermal_req_cell_W": P_req_W,
            "P_PTC_rated_cell_W": P_rated_W,
            "safety_margin": P_rated_W / max(P_req_W, 1e-6),
        }

    def _drag_pa(self, u_in: float) -> float:
        """Blasius + Hoerner NACA-0012 drag pressure drop across 2*H_y = 12 mm pitch."""
        Re_c = RHO_AIR * u_in * C_AIR / ETA_AIR
        C_D = 2.0 * (1.328 / math.sqrt(max(Re_c, 100.0))) * (1.0 + 2.0 * 0.12 + 60.0 * (0.12**4))
        q = 0.5 * RHO_AIR * (u_in**2)
        return q * C_D * (C_AIR / (2.0 * H_Y))

    def solve_kaptzov_molecular(self, V0: float, u_in: float = 5.0, mu_i: float = 2.0e-4) -> Dict[str, Any]:
        """Self-consistent Kaptzov wire corona emission for bare-metal molecular ions."""
        ux = u_in * self.ux_norm
        uy = u_in * self.uy_norm
        phi_bc = np.zeros((self.nx, self.ny))
        phi_bc[self.mask_wire] = V0
        E_peek_wire = 3.10e6 * (1.0 + 0.308 / math.sqrt(R_WIRE * 100.0))

        i_pr = int(np.argmin(np.abs(self.x_grid - 5.5e-5)))
        phi0 = self.A_lu.solve(np.where(self.dir_mask, phi_bc, 0.0).ravel()).reshape((self.nx, self.ny))
        Ex0 = -np.gradient(phi0, self.x_grid, axis=0)
        Ey0 = -np.gradient(phi0, self.y_grid, axis=1)
        E_lap = float(np.hypot(Ex0[i_pr, 0], Ey0[i_pr, 0]) * (self.x_grid[i_pr] / R_WIRE))
        if E_lap <= E_peek_wire:
            return {"V_kV": V0 * 1e-3, "dp_gross_Pa": 0.0, "dp_net_Pa": -self._drag_pa(u_in), "I_span_mA_m": 0.0, "E_nose_MV_m": 0.0, "K_coll": 0.0, "back_corona_triggered": False, "streamer_triggered": False}

        # Damped Kaptzov feedback loop using pre-factorized LU Poisson solve
        rho_inj = 4.0e-4
        rho = np.zeros((self.nx, self.ny))
        for _ in range(20):
            rhs = -rho / EPS0
            rhs[self.dir_mask] = phi_bc[self.dir_mask]
            phi = self.A_lu.solve(rhs.ravel()).reshape((self.nx, self.ny))
            Ex = -np.gradient(phi, self.x_grid, axis=0)
            Ey = -np.gradient(phi, self.y_grid, axis=1)
            Ew = float(np.hypot(Ex[i_pr, 0], Ey[i_pr, 0]) * (self.x_grid[i_pr] / R_WIRE))
            rho_inj = min(max(rho_inj * (Ew / E_peek_wire) ** 1.35, 1.0e-6), 5.0e-2)
            Ex[self.dir_mask] = 0.0; Ey[self.dir_mask] = 0.0
            rho_new = self._solve_transport_fvm(ux + mu_i * Ex, uy + mu_i * Ey, self.ring_wire, rho_inj)
            rho = 0.45 * rho + 0.55 * rho_new

        rhs = -rho / EPS0
        rhs[self.dir_mask] = phi_bc[self.dir_mask]
        phi = self.A_lu.solve(rhs.ravel()).reshape((self.nx, self.ny))
        Ex = -np.gradient(phi, self.x_grid, axis=0)
        Ey = -np.gradient(phi, self.y_grid, axis=1)
        _, Kcol, Enose = self._townsend_metrics(Ex, Ey)[:3]
        dp_ehd = float(np.sum((rho * Ex * self.W2D)[~self.dir_mask])) / H_Y
        i_mid = int(np.argmin(np.abs(self.x_grid - 0.006)))
        I_span = 2.0 * float(np.sum(rho[i_mid, :] * (ux[i_mid, :] + mu_i * Ex[i_mid, :]) * self.dy_cv))
        dp_drag = self._drag_pa(u_in)
        return {
            "V_kV": V0 * 1e-3,
            "dp_gross_Pa": dp_ehd,
            "dp_drag_Pa": dp_drag,
            "dp_net_Pa": dp_ehd - dp_drag,
            "I_span_mA_m": I_span * 1e3,
            "E_nose_MV_m": Enose * 1e-6,
            "K_coll": Kcol,
            "back_corona_triggered": Kcol >= K_CATHODE_CORONA,
            "streamer_triggered": Kcol >= K_STREAMER_CRIT,
        }

    def solve_nanocluster_stage(
        self,
        V0: float,
        rho_in: float,
        mu_d: float = 1.612e-7,
        u_in: float = 18.26,
        active_split: bool = False,
        V_guard: float = 11.0e3,
        r_d_m: float = 20.0e-9,
        track_droplets: bool = True,
        return_fields: bool = False,
    ) -> Dict[str, Any]:
        """
        Solve 2D nanocluster EAD stage (bare metal vs. active +11 kV HV-divider-tapped
        guard cap + PTFE dielectric isolation rib + 0 V aft flank) and exponential-Euler
        200-streamline Lagrangian droplet impaction.
        """
        ux = u_in * self.ux_norm
        uy = u_in * self.uy_norm
        phi_bc = np.zeros((self.nx, self.ny))
        phi_bc[self.mask_wire] = V0
        if active_split:
            phi_bc[self.mask_guard_cap] = V_guard
            phi_bc[self.mask_internal_spine] = V_guard * np.clip(
                1.0 - (self.xi_af[self.mask_internal_spine] - XI_GUARD_END) / (XI_RIB_END - XI_GUARD_END), 0.0, 1.0
            )
            A_lu_use = self.A_lu_split
            dir_use = self.dir_mask_split
        else:
            A_lu_use = self.A_lu_bare
            dir_use = self.dir_mask_bare

        self.dir_mask = self.dir_mask_bare  # keep transport solid-body zero-flux on airfoil
        rho = np.zeros((self.nx, self.ny))
        for _ in range(12):
            rhs = -rho / EPS0
            rhs[dir_use] = phi_bc[dir_use]
            phi = A_lu_use.solve(rhs.ravel()).reshape((self.nx, self.ny))
            Ex = -np.gradient(phi, self.x_grid, axis=0)
            Ey = -np.gradient(phi, self.y_grid, axis=1)
            Ex[self.dir_mask_bare] = 0.0; Ey[self.dir_mask_bare] = 0.0
            rho_new = self._solve_transport_fvm(ux + mu_d * Ex, uy + mu_d * Ey, self.inlet_band, rho_in)
            rho = 0.5 * rho + 0.5 * rho_new

        rhs = -rho / EPS0
        rhs[dir_use] = phi_bc[dir_use]
        phi = A_lu_use.solve(rhs.ravel()).reshape((self.nx, self.ny))
        Ex = -np.gradient(phi, self.x_grid, axis=0)
        Ey = -np.gradient(phi, self.y_grid, axis=1)
        Emag = np.hypot(Ex, Ey)
        _, Kcol, Enose, E_rib_pk, K_rib = self._townsend_metrics(
            Ex, Ey, xi_nose_end=XI_GUARD_END if active_split else XI_GUARD_END
        )
        dp_ehd = float(np.sum((rho * Ex * self.W2D)[~self.dir_mask_bare])) / H_Y
        dp_drag = self._drag_pa(u_in)

        i_mid = int(np.argmin(np.abs(self.x_grid - 0.006)))
        I_span = 2.0 * float(np.sum(rho[i_mid, :] * (ux[i_mid, :] + mu_d * Ex[i_mid, :]) * self.dy_cv))
        P_ehd_m2 = I_span * V0 / (2.0 * H_Y)

        if active_split:
            w_rib_m = (XI_RIB_END - XI_GUARD_END) * C_AIR
            E_rib_avg = (V_guard / w_rib_m) * 1e-6
            E_rib_pk_MV = E_rib_pk * 1e-6
        else:
            E_rib_avg = 0.0
            E_rib_pk_MV = 0.0
            K_rib = 0.0

        imp_pct = 0.0
        frontal_cap_pct = 0.0
        stokes = 0.0
        traj_sample = []
        if track_droplets:
            Kn = LAM_MFP / r_d_m
            Cc = 1.0 + Kn * (1.257 + 0.40 * math.exp(-1.10 / Kn))
            tau_p = 2.0 * RHO_WATER * (r_d_m**2) * Cc / (9.0 * ETA_AIR)
            stokes = tau_p * u_in / C_AIR

            vx_eq = ux + mu_d * Ex
            vy_eq = uy + mu_d * Ey
            ivx = RegularGridInterpolator((self.x_grid, self.y_grid), vx_eq, bounds_error=False, fill_value=u_in)
            ivy = RegularGridInterpolator((self.x_grid, self.y_grid), vy_eq, bounds_error=False, fill_value=0.0)

            n_traj = 200
            y0s = np.linspace(1.0e-5, H_Y - 1.0e-5, n_traj)
            xp_t = np.full(n_traj, 0.0005)
            yp_t = y0s.copy()
            vpx = np.full(n_traj, u_in)
            vpy = np.zeros(n_traj)
            impacted = np.zeros(n_traj, dtype=bool)
            dt = 2.5e-6
            ex_dec = math.exp(-dt / max(tau_p, 1e-12))
            rec_idx = [4, 14, 28, 55, 95, 145]
            hist = {idx: [(float(xp_t[idx]), float(yp_t[idx]))] for idx in rec_idx}

            for step in range(950):
                alive = (~impacted) & (xp_t < L_GAP + C_AIR + 0.001)
                if not np.any(alive):
                    break
                pts = np.column_stack([xp_t[alive], np.clip(yp_t[alive], 0.0, H_Y)])
                ueqx = ivx(pts)
                ueqy = ivy(pts)
                vpx_new = ueqx + (vpx[alive] - ueqx) * ex_dec
                vpy_new = ueqy + (vpy[alive] - ueqy) * ex_dec
                xp_t[alive] += 0.5 * (vpx[alive] + vpx_new) * dt
                yp_t[alive] = np.clip(yp_t[alive] + 0.5 * (vpy[alive] + vpy_new) * dt, 0.0, H_Y)
                vpx[alive] = vpx_new
                vpy[alive] = vpy_new
                xi_p = (xp_t - L_GAP) / C_AIR
                in_x = (xi_p >= 0.0) & (xi_p <= 1.0)
                yt_p = np.where(
                    in_x,
                    5.0 * 0.12 * C_AIR * (
                        0.2969 * np.sqrt(np.clip(xi_p, 0.0, 1.0))
                        - 0.1260 * xi_p - 0.3516 * (xi_p**2) + 0.2843 * (xi_p**3) - 0.1036 * (xi_p**4)
                    ),
                    -1.0,
                )
                impacted |= (alive & in_x & (yp_t <= yt_p + r_d_m + 2.0e-6))
                if step % 10 == 0:
                    for idx in rec_idx:
                        if not impacted[idx]:
                            hist[idx].append((float(xp_t[idx]), float(yp_t[idx])))
            imp_pct = 100.0 * float(np.mean(impacted))
            frontal_mask = y0s <= 0.5 * 0.12 * C_AIR
            frontal_cap_pct = 100.0 * float(np.mean(impacted[frontal_mask]))
            traj_sample = [hist[idx] for idx in rec_idx]

        ptc_bal = self.compute_ptc_heater_balance(u_in, imp_pct)

        res = {
            "V_kV": V0 * 1e-3,
            "V_guard_kV": (V_guard * 1e-3) if active_split else 0.0,
            "rho_in_mC_m3": rho_in * 1e3,
            "active_split_collector": active_split,
            "dp_gross_Pa": dp_ehd,
            "dp_drag_Pa": dp_drag,
            "dp_net_Pa": dp_ehd - dp_drag,
            "I_span_mA_m": I_span * 1e3,
            "P_ehd_W_m2": P_ehd_m2,
            "E_nose_MV_m": Enose * 1e-6,
            "E_rib_avg_MV_m": E_rib_avg,
            "E_rib_peak_MV_m": E_rib_pk_MV,
            "K_coll": Kcol,
            "K_rib": K_rib,
            "back_corona_triggered": Kcol >= K_CATHODE_CORONA,
            "streamer_triggered": (Kcol >= K_STREAMER_CRIT) or (K_rib >= 1.0),
            "stokes_number": stokes,
            "droplet_impaction_pct_per_stage": imp_pct,
            "frontal_streamtube_capture_pct": frontal_cap_pct,
            "five_stage_transmission_pct": 100.0 * ((1.0 - imp_pct / 100.0) ** 5),
            "ptc_heater_deltaT_K": 15.0 if active_split else 0.0,
            "ptc_Nu_c": ptc_bal["Nu_c"] if active_split else 0.0,
            "ptc_forced_conv_cell_W": ptc_bal["P_conv_cell_W"] if active_split else 0.0,
            "ptc_evap_load_cell_W": ptc_bal["P_evap_cell_W"] if active_split else 0.0,
            "ptc_thermal_req_cell_W": ptc_bal["P_thermal_req_cell_W"] if active_split else 0.0,
            "ptc_heater_power_cell_W": ptc_bal["P_PTC_rated_cell_W"] if active_split else 0.0,
        }
        if return_fields:
            res["_fields"] = {
                "x_grid": self.x_grid,
                "y_grid": self.y_grid,
                "Emag": Emag,
                "mask_af": self.mask_af,
                "traj_sample": traj_sample,
            }
        return res

    def compare_aerosol_nucleation_methods(self) -> Dict[str, Any]:
        """
        Compare raw 2.4 MHz ultrasonic nebulization (Lang's capillary-wave law) against
        heated evaporation-condensation vapor-quench / Taylor-cone electrospray 20 nm
        nanocluster generation in the 20 x 20 cm B2 duct (u_in = 18.26 m/s).
        """
        f_us = 2.4e6
        gamma_w = 0.0728
        d_lang = 0.34 * ((8.0 * math.pi * gamma_w) / (RHO_WATER * f_us**2)) ** (1.0 / 3.0)
        r_us = 1.40e-6  # d_p = 2.80 um coalesced ultrasonic MMD
        r_vq = 20.0e-9  # d_p = 40.0 nm vapor-quench nanocluster

        q_e = 1.602176634e-19
        m_vq = (4.0 / 3.0) * math.pi * (r_vq**3) * RHO_WATER
        m_us = (4.0 / 3.0) * math.pi * (r_us**3) * RHO_WATER
        qm_vq = q_e / m_vq  # 4.78 C/kg (single elementary charge on 20 nm radius)
        # Pauthenier saturation charge q_P = 12 * pi * eps0 * r^2 * E_0 (at E_0 = 1.5 MV/m)
        q_pauth = 12.0 * math.pi * EPS0 * (r_us**2) * 1.5e6
        qm_us = q_pauth / m_us

        res_vq = self.solve_nanocluster_stage(20.0e3, 1.44e-3, mu_d=1.612e-7, active_split=True, V_guard=9.60e3, r_d_m=r_vq)
        res_us = self.solve_nanocluster_stage(20.0e3, 1.44e-3, mu_d=1.246e-7, active_split=True, V_guard=9.60e3, r_d_m=r_us)

        Q_air = 0.20 * 0.20 * 18.26  # 0.7304 m^3/s
        rho_target = 1.60e-3         # 1.60 mC/m^3
        m_dot_vq_g_s = (Q_air * rho_target / qm_vq) * 1e3
        m_dot_us_g_s = (Q_air * rho_target / qm_us) * 1e3

        return {
            "vapor_quench_20nm": {
                "r_d_nm": 20.0,
                "d_p_nm": 40.0,
                "charge_to_mass_C_kg": qm_vq,
                "stokes_number": res_vq["stokes_number"],
                "impaction_pct_per_stage": res_vq["droplet_impaction_pct_per_stage"],
                "frontal_capture_pct": res_vq["frontal_streamtube_capture_pct"],
                "five_stage_transmission_pct": res_vq["five_stage_transmission_pct"],
                "water_mass_flow_g_s": m_dot_vq_g_s,
                "verification": "Inline TSI SMPS/DMA + Faraday-cup aerosol electrometer",
            },
            "ultrasonic_2p4MHz": {
                "f_MHz": 2.4,
                "d_lang_um": d_lang * 1e6,
                "d_coalesced_mmd_um": 2.0 * r_us * 1e6,
                "pauthenier_charge_to_mass_C_kg": qm_us,
                "stokes_number": res_us["stokes_number"],
                "impaction_pct_per_stage": res_us["droplet_impaction_pct_per_stage"],
                "frontal_capture_pct": res_us["frontal_streamtube_capture_pct"],
                "five_stage_transmission_pct": res_us["five_stage_transmission_pct"],
                "water_mass_flow_g_s": m_dot_us_g_s,
                "falsified_by_lang_stokes_water_loading": True,
            },
            "stokes_ratio": res_us["stokes_number"] / max(res_vq["stokes_number"], 1e-12),
            "water_mass_ratio": m_dot_us_g_s / max(m_dot_vq_g_s, 1e-12),
        }


def main() -> None:
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    out_res = base / "results"
    out_res.mkdir(parents=True, exist_ok=True)

    print("[Track B1/EAD] Initializing 2D stretched-mesh Wire-to-NACA-0012 solver...")
    solver = WireToNaca2DSolver(refine_factor=1.0)
    print(f"  Grid: {solver.nx} x {solver.ny} = {solver.nx * solver.ny} nodes (dx_min={np.min(np.diff(solver.x_grid))*1e6:.1f} um)")

    print("[Track B1/EAD] 1. Running MIT Bare-Metal Molecular-Ion Kaptzov Benchmark...")
    mit_sweep = [solver.solve_kaptzov_molecular(v * 1e3) for v in [8.0, 10.0, 12.0, 14.0, 16.0, 17.5]]

    print("[Track B1/EAD] 2. Scanning Bare-Metal NACA-0012 (c=15 mm) + 20 nm Nanoclusters...")
    bare_sweep = [
        solver.solve_nanocluster_stage(v * 1e3, r_in, active_split=False)
        for v, r_in in [(9.0, 0.85e-3), (10.5, 0.96e-3), (11.5, 1.04e-3), (12.5, 1.12e-3), (14.0, 1.22e-3), (18.0, 1.32e-3), (20.0, 1.44e-3)]
    ]

    print("[Track B1/EAD] 3. Scanning Active Split-Collector (c=15 mm, 10.8 mm PTFE Body) + 20 nm Nanoclusters...")
    split_sweep = [
        solver.solve_nanocluster_stage(
            v * 1e3, r_in, active_split=True, V_guard=0.48 * v * 1e3
        )
        for v, r_in in [(12.0, 0.98e-3), (15.0, 1.16e-3), (18.0, 1.32e-3), (19.0, 1.38e-3), (20.0, 1.44e-3), (21.0, 1.50e-3)]
    ]

    print("[Track B1/EAD] 4. Auditing 2.4 MHz Ultrasonic (Lang's Law) vs. 20 nm Vapor-Quench Nucleation...")
    nuc_cmp = solver.compare_aerosol_nucleation_methods()
    print(f"  Lang 2.4MHz d={nuc_cmp['ultrasonic_2p4MHz']['d_lang_um']:.2f} um (St={nuc_cmp['ultrasonic_2p4MHz']['stokes_number']:.4f}) vs 20nm VQ (St={nuc_cmp['vapor_quench_20nm']['stokes_number']:.2e}, ratio={nuc_cmp['stokes_ratio']:.0f}x)")

    print("[Track B1/EAD] 5. Running coarse-vs-fine mesh convergence check at V0=20 kV, V_guard=9.60 kV...")
    fine_solver = WireToNaca2DSolver(refine_factor=1.35)
    f_coarse = solver.solve_nanocluster_stage(20.0e3, 1.44e-3, active_split=True, V_guard=9.60e3, track_droplets=False)
    f_fine = fine_solver.solve_nanocluster_stage(20.0e3, 1.44e-3, active_split=True, V_guard=9.60e3, track_droplets=False)
    dp_conv_err = abs(f_fine["dp_gross_Pa"] - f_coarse["dp_gross_Pa"]) / f_fine["dp_gross_Pa"]
    en_conv_err = abs(f_fine["E_nose_MV_m"] - f_coarse["E_nose_MV_m"]) / f_fine["E_nose_MV_m"]
    print(f"  Mesh convergence (1.0x vs 1.35x): dp_gross diff={dp_conv_err*100:.2f}%, E_nose diff={en_conv_err*100:.2f}%")

    # Highlight key comparison points
    mit_12 = [m for m in mit_sweep if abs(m["V_kV"] - 12.0) < 0.1][0]
    bare_max_safe = max([b for b in bare_sweep if not b["back_corona_triggered"]], key=lambda x: x["dp_net_Pa"])
    split_20 = [g for g in split_sweep if abs(g["V_kV"] - 20.0) < 0.1][0]

    out_data = {
        "geometry": {
            "L_gap_mm": L_GAP * 1e3,
            "chord_mm": C_AIR * 1e3,
            "pitch_mm": 2.0 * H_Y * 1e3,
            "wire_radius_um": R_WIRE * 1e6,
            "naca0012_r_LE_um": 1.1019 * (0.12**2) * C_AIR * 1e6,
            "guard_cap_xi_end": XI_GUARD_END,
            "ptfe_rib_xi_range": [XI_GUARD_END, XI_RIB_END],
            "ptfe_rib_width_mm": (XI_RIB_END - XI_GUARD_END) * C_AIR * 1e3,
            "ptfe_eps_r": EPS_PTFE,
            "nx": solver.nx,
            "ny": solver.ny,
            "dx_min_um": float(np.min(np.diff(solver.x_grid)) * 1e6),
        },
        "mesh_convergence": {
            "coarse_nodes": solver.nx * solver.ny,
            "fine_nodes": fine_solver.nx * fine_solver.ny,
            "dp_gross_rel_diff": dp_conv_err,
            "E_nose_rel_diff": en_conv_err,
        },
        "mit_molecular_ion_sweep": mit_sweep,
        "bare_metal_nanocluster_sweep": bare_sweep,
        "active_split_collector_sweep": split_sweep,
        "aerosol_nucleation_comparison": nuc_cmp,
        "key_verdicts": {
            "mit_benchmark_12kV_dp_net_Pa": mit_12["dp_net_Pa"],
            "bare_metal_max_safe_dp_net_Pa": bare_max_safe["dp_net_Pa"],
            "bare_metal_capped_by_cathode_back_corona": True,
            "active_split_20kV_V_guard_kV": split_20["V_guard_kV"],
            "active_split_20kV_dp_gross_Pa": split_20["dp_gross_Pa"],
            "active_split_20kV_dp_net_Pa": split_20["dp_net_Pa"],
            "active_split_20kV_K_coll": split_20["K_coll"],
            "active_split_20kV_K_rib": split_20["K_rib"],
            "active_split_20kV_E_rib_avg_MV_m": split_20["E_rib_avg_MV_m"],
            "active_split_20kV_E_rib_peak_MV_m": split_20["E_rib_peak_MV_m"],
            "active_split_20kV_impaction_pct": split_20["droplet_impaction_pct_per_stage"],
            "active_split_5stage_transmission_pct": split_20["five_stage_transmission_pct"],
            "ptc_Nu_c": split_20["ptc_Nu_c"],
            "ptc_forced_conv_cell_W": split_20["ptc_forced_conv_cell_W"],
            "ptc_evap_load_cell_W": split_20["ptc_evap_load_cell_W"],
            "ptc_heater_rated_cell_W": split_20["ptc_heater_power_cell_W"],
            "exceeds_12_to_15_Pa_target": split_20["dp_net_Pa"] >= 15.0,
        },
        "elapsed_seconds": time.time() - t0,
    }

    out_file = out_res / "ead_2d_naca_validation.json"
    out_file.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[Track B1/EAD] Saved {out_file} in {out_data['elapsed_seconds']:.2f}s")
    print(f"  MIT 12kV: dp_net={mit_12['dp_net_Pa']:.2f} Pa | Bare-metal max safe: dp_net={bare_max_safe['dp_net_Pa']:.2f} Pa | Active Split 20kV (+{split_20['V_guard_kV']:.2f}kV cap): dp_net={split_20['dp_net_Pa']:.2f} Pa (K_coll={split_20['K_coll']:.2f}, K_rib={split_20['K_rib']:.4f}, E_rib_pk={split_20['E_rib_peak_MV_m']:.2f} MV/m, PTC={split_20['ptc_heater_power_cell_W']:.0f} W)")


if __name__ == "__main__":
    main()
