"""Axisymmetric 1D-radial x Fourier(n*theta) thin curved shell FEM (CY2).

Implements Sanders-Koiter linear thin shell of revolution theory:
- Meridional discretization with C1 cubic Hermite interpolation for normal
  displacement w(s) and C0 quadratic Lagrange interpolation (end + midpoint nodes)
  for tangential displacements u(s), v(s) to avoid shear and membrane locking.
- Circumferential Fourier harmonic decomposition for wave number n = 0, 1, 2, ...
- Supports parametric virtual cymbal profiles (NOT laser-scanned measurements):
    1. flat_plate: z(r) = 0, uniform thickness (benchmark vs CY1 Kirchhoff plate)
    2. curved_shell: smooth arched bow curvature, no bell, uniform thickness
    3. bell_shell: raised smooth bell dome + arched bow + edge, uniform thickness
    4. variable_thickness_shell: bell + curved bow + realistic radial thickness taper
- Supports center hole (r_in > 0), center support conditions ("free", "pinned_felt",
  "clamped"), and natural free outer rim boundary condition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.linalg import eigh


ShellProfileType = Literal[
    "flat_plate",
    "curved_shell",
    "bell_shell",
    "variable_thickness_shell",
]
CenterSupportType = Literal["free", "pinned_felt", "clamped"]


@dataclass
class ShellGeometryParams:
    """Parametric virtual geometry of an axisymmetric cymbal shell.

    NOTE: These are smooth, physically reasonable VIRTUAL profiles for controlled
    ablation experiments — not laser-measured commercial cymbal scans.
    """

    profile_type: ShellProfileType = "variable_thickness_shell"
    outer_diameter_m: float = 0.508  # 20-inch ride
    center_hole_diameter_m: float = 0.0127  # 0.5-inch (12.7 mm) standard mounting hole
    bell_radius_m: float = 0.064  # ~5-inch diameter bell (r_bell / R_out ~ 0.25)
    bell_height_m: float = 0.024  # 24 mm bell height above bow transition
    bow_arch_height_m: float = 0.022  # 22 mm smooth bow arch height from edge to center
    edge_lip_droop_m: float = 0.002  # subtle outer edge curvature
    # Thickness profile parameters [m]
    uniform_thickness_m: float = 0.00110  # used for flat/curved/bell uniform profiles
    thickness_bell_m: float = 0.00200  # thick bell for variable_thickness_shell
    thickness_bow_m: float = 0.00125  # mid bow thickness
    thickness_edge_m: float = 0.00072  # thin tapered edge (total mass ~2.0 kg for 20")
    # Center mounting support condition
    center_support: CenterSupportType = "pinned_felt"
    mount_collar_radius_m: float = 0.022  # felt washer outer radius
    mount_trans_stiffness: float = 1.5e5  # [N/m^2] elastic felt vertical support stiffness density
    mount_rot_stiffness: float = 8.0e1  # [N*m/m^2] elastic felt rotational stiffness density
    # Material properties (B20 bronze, Ogawa et al., 2019)
    density_kg_m3: float = 8700.0
    youngs_modulus_pa: float = 85.1e9
    poissons_ratio: float = 0.36
    air_speed_m_s: float = 343.0
    # FEM mesh resolution
    num_elements: int = 48

    @property
    def r_in(self) -> float:
        return 0.5 * self.center_hole_diameter_m

    @property
    def r_out(self) -> float:
        return 0.5 * self.outer_diameter_m


@dataclass
class ShellMeridian:
    """Evaluated meridian curve and differential geometry on a dense sampling grid."""

    r: np.ndarray  # radial coordinate [m]
    z: np.ndarray  # axial elevation [m]
    s: np.ndarray  # meridional arc length [m]
    phi: np.ndarray  # meridian tangent angle [rad], dr/ds=cos(phi), dz/ds=sin(phi)
    kappa_s: np.ndarray  # meridional curvature -d(phi)/ds [1/m]
    kappa_theta: np.ndarray  # circumferential curvature -sin(phi)/r [1/m]
    dkappa_s_ds: np.ndarray  # d(kappa_s)/ds [1/m^2]
    dkappa_theta_ds: np.ndarray  # d(kappa_theta)/ds [1/m^2]
    thickness: np.ndarray  # thickness h(s) [m]
    mass_kg: float


@dataclass
class ShellEigenResult:
    """Raw eigensolution from axisymmetric shell FEM before modal-bank postprocessing."""

    frequencies_hz: np.ndarray  # (K,) unique harmonic eigenvalues (before cos/sin duplication)
    nodal_diameters: np.ndarray  # (K,) integer n
    nodal_circles: np.ndarray  # (K,) radial order index s_ord within each n
    normal_shapes: np.ndarray  # (K, G) mass-normalized normal displacement w(xi)
    meridional_shapes: np.ndarray  # (K, G) meridional displacement u(xi)
    circumferential_shapes: np.ndarray  # (K, G) circumferential displacement v(xi)
    transverse_energy_fraction: np.ndarray  # (K,) fraction of KE in normal w motion
    bending_energy_fraction: np.ndarray  # (K,) fraction of SE in bending vs membrane
    mount_energy_fraction: np.ndarray  # (K,) fraction of KE near center mount collar
    residuals: np.ndarray  # (K,) relative eigenproblem residual ||Kx - w^2 Mx|| / (w^2 ||Mx||)
    meridian: ShellMeridian
    radial_grid_norm: np.ndarray  # (G,) r / r_out in [r_in/r_out, 1.0]
    metadata: dict[str, Any] = field(default_factory=dict)


def evaluate_shell_profile(
    geom: ShellGeometryParams, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth C2 elevation z(r) and thickness h(r) for the virtual cymbal profile."""
    r = np.asarray(r, dtype=np.float64)
    r_out = geom.r_out
    xi = r / r_out  # in [r_in/r_out, 1.0]

    if geom.profile_type == "flat_plate":
        z = np.zeros_like(r)
        h = np.full_like(r, geom.uniform_thickness_m)
        return z, h

    # Smooth bow arch: shallow spherical-like dome peaking at center and sloping down to z=0 at rim
    # z_bow(r) = H_bow * (1 - xi^2) - lip * xi^4
    z_bow = geom.bow_arch_height_m * (1.0 - xi * xi) - geom.edge_lip_droop_m * (xi**4 - xi**2)

    if geom.profile_type == "curved_shell":
        h = np.full_like(r, geom.uniform_thickness_m)
        return z_bow, h

    # Smooth raised bell dome centered at r=0 with C^inf Gaussian-superGaussian blend
    # Transition centered around bell_radius_m with smooth shoulder width
    r_b = geom.bell_radius_m
    shoulder = 0.24 * r_b
    # Smooth step: 1 inside bell (r < r_b), 0 outside bell (r > r_b)
    bell_blend = 0.5 * (1.0 - np.tanh((r - r_b) / shoulder))
    # Slight spherical crown on top of bell
    bell_crown = 1.0 - 0.15 * np.minimum((r / max(r_b, 1e-4)) ** 2, 1.5)
    z = z_bow + geom.bell_height_m * bell_blend * bell_crown
    # Shift so outer edge sits at z = 0
    z = z - z[-1]

    if geom.profile_type == "bell_shell":
        h = np.full_like(r, geom.uniform_thickness_m)
        return z, h

    # variable_thickness_shell: smooth radial taper from thick bell -> bow -> thin edge
    # Inside bell: ~thickness_bell_m; across bow (xi_b..1): linear/smooth taper to thickness_edge_m
    xi_b = r_b / r_out
    bow_t = np.clip((xi - xi_b) / max(1.0 - xi_b, 1e-4), 0.0, 1.0)
    h_bow_edge = geom.thickness_bow_m + (geom.thickness_edge_m - geom.thickness_bow_m) * (
        bow_t**1.15
    )
    h = bell_blend * geom.thickness_bell_m + (1.0 - bell_blend) * h_bow_edge
    return z, h


def build_shell_meridian(geom: ShellGeometryParams, n_grid: int = 256) -> ShellMeridian:
    """Build differential geometry of the axisymmetric shell meridian."""
    r = np.linspace(geom.r_in, geom.r_out, n_grid, dtype=np.float64)
    z, h = evaluate_shell_profile(geom, r)

    # Smooth high-order numerical derivatives along r
    dr = r[1] - r[0]
    dz_dr = np.gradient(z, dr, edge_order=2)
    ds_dr = np.sqrt(1.0 + dz_dr * dz_dr)

    # Cumulative meridional arc length s
    s = np.zeros_like(r)
    s[1:] = np.cumsum(0.5 * (ds_dr[:-1] + ds_dr[1:]) * dr)

    phi = np.arctan2(dz_dr, np.ones_like(dz_dr))
    # dphi/ds = (dphi/dr) / (ds/dr)
    dphi_dr = np.gradient(phi, dr, edge_order=2)
    dphi_ds = dphi_dr / ds_dr

    # Signed Sanders-Koiter curvatures (positive for convex-upward dome with outward normal)
    kappa_s = -dphi_ds
    kappa_theta = -np.sin(phi) / r

    dkappa_s_ds = np.gradient(kappa_s, dr, edge_order=2) / ds_dr
    dkappa_theta_ds = np.gradient(kappa_theta, dr, edge_order=2) / ds_dr

    # Total shell mass: 2*pi * integral rho * h(s) * r(s) ds
    mass_kg = float(2.0 * math.pi * geom.density_kg_m3 * np.trapezoid(h * r * ds_dr, r))

    return ShellMeridian(
        r=r,
        z=z,
        s=s,
        phi=phi,
        kappa_s=kappa_s,
        kappa_theta=kappa_theta,
        dkappa_s_ds=dkappa_s_ds,
        dkappa_theta_ds=dkappa_theta_ds,
        thickness=h,
        mass_kg=mass_kg,
    )


def _gauss_legendre(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1]."""
    pts, wts = np.polynomial.legendre.leggauss(order)
    return 0.5 * (pts + 1.0), 0.5 * wts


def _interp_meridian_at_s(meridian: ShellMeridian, s_val: float) -> tuple[float, ...]:
    """Interpolate meridian differential-geometry quantities at arc length s_val."""
    s_arr = meridian.s
    r = float(np.interp(s_val, s_arr, meridian.r))
    phi = float(np.interp(s_val, s_arr, meridian.phi))
    ks = float(np.interp(s_val, s_arr, meridian.kappa_s))
    kt = float(np.interp(s_val, s_arr, meridian.kappa_theta))
    dks = float(np.interp(s_val, s_arr, meridian.dkappa_s_ds))
    dkt = float(np.interp(s_val, s_arr, meridian.dkappa_theta_ds))
    h = float(np.interp(s_val, s_arr, meridian.thickness))
    return r, phi, ks, kt, dks, dkt, h


def _assemble_harmonic_matrices(
    geom: ShellGeometryParams,
    meridian: ShellMeridian,
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble global K, M, K_bend, M_transverse, M_mount matrices for Fourier harmonic n.

    Uses GLOBAL cylindrical displacement DOFs (u_r, u_r', u_z, u_z', u_theta) with
    cubic Hermite interpolation for u_r(s), u_z(s) (with element-length-scaled slope
    DOFs for optimal conditioning) and quadratic Lagrange interpolation for u_theta(s).

    Why global cylindrical DOFs?
    On steeply curved shells (e.g., cymbal Bell shoulders where meridian angle phi
    varies rapidly), interpolating local (u, w) suffers severe membrane locking on
    rigid-body motions. In global (u_r, u_z, u_theta), vertical and horizontal rigid
    translations are constant fields represented EXACTLY on every element, and the
    Sanders-Koiter strains simplify cleanly while eliminating rigid-body locking.

    Element DOF layout (slope DOFs scaled by L_ref = r_out / ne for conditioning):
    - For n == 0 (axisymmetric flexural + extensional, u_theta decoupled):
        Node i (end): [u_r, L_ref*u_r', u_z, L_ref*u_z']  (4 DOFs/node)
        Total DOFs = 4 * (N_e + 1), Local DOFs = 8
    - For n >= 1 (coupled u_r, u_z, u_theta):
        Node i (end):   [u_r, L_ref*u_r', u_z, L_ref*u_z', u_theta]  (5 DOFs)
        Midpoint i+0.5: [u_theta_m]                                  (1 DOF)
        Total DOFs = 6 * N_e + 5, Local DOFs = 11
    """
    ne = geom.num_elements
    s_nodes = np.linspace(meridian.s[0], meridian.s[-1], ne + 1, dtype=np.float64)
    l_ref = float(meridian.s[-1] - meridian.s[0]) / ne

    E = geom.youngs_modulus_pa
    nu = geom.poissons_ratio
    rho = geom.density_kg_m3
    c_n = 2.0 * math.pi if n == 0 else math.pi

    if n == 0:
        n_dof = 4 * (ne + 1)
        n_loc = 8
    else:
        n_dof = 6 * ne + 5
        n_loc = 11

    K = np.zeros((n_dof, n_dof), dtype=np.float64)
    K_bend = np.zeros((n_dof, n_dof), dtype=np.float64)
    M = np.zeros((n_dof, n_dof), dtype=np.float64)
    M_w = np.zeros((n_dof, n_dof), dtype=np.float64)
    M_mount = np.zeros((n_dof, n_dof), dtype=np.float64)

    # 4-pt Gauss for bending & mass; 3-pt Gauss for membrane (exact & locking-free with cubic u_r, u_z)
    gp_full, gw_full = _gauss_legendre(4)
    gp_mem, gw_mem = _gauss_legendre(3)

    def eval_shapes(xi: float, Le: float):
        # Quadratic Lagrange on [0, 1] for u_theta
        q1 = (1.0 - xi) * (1.0 - 2.0 * xi)
        qm = 4.0 * xi * (1.0 - xi)
        q2 = xi * (2.0 * xi - 1.0)
        dq1 = (-3.0 + 4.0 * xi) / Le
        dqm = (4.0 - 8.0 * xi) / Le
        dq2 = (-1.0 + 4.0 * xi) / Le

        # Cubic Hermite on [0, 1] with slope DOFs scaled by l_ref (i.e. dof_slope = l_ref * df/ds)
        xi2 = xi * xi
        xi3 = xi2 * xi
        s_fac = Le / l_ref
        h1 = 1.0 - 3.0 * xi2 + 2.0 * xi3
        h2 = s_fac * (xi - 2.0 * xi2 + xi3)
        h3 = 3.0 * xi2 - 2.0 * xi3
        h4 = s_fac * (-xi2 + xi3)

        dh1 = (-6.0 * xi + 6.0 * xi2) / Le
        dh2 = (1.0 - 4.0 * xi + 3.0 * xi2) / l_ref
        dh3 = (6.0 * xi - 6.0 * xi2) / Le
        dh4 = (-2.0 * xi + 3.0 * xi2) / l_ref

        d2h1 = (-6.0 + 12.0 * xi) / (Le * Le)
        d2h2 = (-4.0 + 6.0 * xi) / (Le * l_ref)
        d2h3 = (6.0 - 12.0 * xi) / (Le * Le)
        d2h4 = (-2.0 + 6.0 * xi) / (Le * l_ref)

        return (
            (q1, qm, q2),
            (dq1, dqm, dq2),
            (h1, h2, h3, h4),
            (dh1, dh2, dh3, dh4),
            (d2h1, d2h2, d2h3, d2h4),
        )

    for e in range(ne):
        s0, s1 = float(s_nodes[e]), float(s_nodes[e + 1])
        Le = s1 - s0
        if n == 0:
            base = 4 * e
            dofs = list(range(base, base + 8))
            iur = (0, 1, 4, 5)
            iuz = (2, 3, 6, 7)
        else:
            base = 6 * e
            dofs = list(range(base, base + 11))
            iur = (0, 1, 6, 7)
            iuz = (2, 3, 8, 9)
            iut = (4, 5, 10)  # node_e u_theta, midpoint u_theta_m, node_{e+1} u_theta

        Ke_m = np.zeros((n_loc, n_loc), dtype=np.float64)
        Ke_b = np.zeros((n_loc, n_loc), dtype=np.float64)
        Me = np.zeros((n_loc, n_loc), dtype=np.float64)
        Me_w = np.zeros((n_loc, n_loc), dtype=np.float64)
        Me_mount = np.zeros((n_loc, n_loc), dtype=np.float64)

        # --- Membrane stiffness ---
        for xi, wt in zip(gp_mem, gw_mem):
            s_gp = s0 + xi * Le
            r, phi, _, _, _, _, h = _interp_meridian_at_s(meridian, s_gp)
            cphi = math.cos(phi)
            sphi = math.sin(phi)
            Q, dQ, H, dH, _ = eval_shapes(xi, Le)
            Cm = E * h / (1.0 - nu * nu)
            w_int = c_n * r * Le * wt

            if n == 0:
                Bm = np.zeros((2, n_loc), dtype=np.float64)
                # eps_ss = u_r' * cos(phi) + u_z' * sin(phi)
                # eps_tt = u_r / r
                for j, idx in enumerate(iur):
                    Bm[0, idx] = cphi * dH[j]
                    Bm[1, idx] = H[j] / r
                for j, idx in enumerate(iuz):
                    Bm[0, idx] = sphi * dH[j]
                Dm = Cm * np.array([[1.0, nu], [nu, 1.0]], dtype=np.float64)
            else:
                Bm = np.zeros((3, n_loc), dtype=np.float64)
                # eps_ss = u_r'*cphi + u_z'*sphi
                # eps_tt = (u_r + n*u_theta) / r
                # gamma_st = u_theta' - (cphi/r)*u_theta - (n/r)*(u_r*cphi + u_z*sphi)
                for j, idx in enumerate(iur):
                    Bm[0, idx] = cphi * dH[j]
                    Bm[1, idx] = H[j] / r
                    Bm[2, idx] = -(n * cphi / r) * H[j]
                for j, idx in enumerate(iuz):
                    Bm[0, idx] = sphi * dH[j]
                    Bm[2, idx] = -(n * sphi / r) * H[j]
                for j, idx in enumerate(iut):
                    Bm[1, idx] = (n / r) * Q[j]
                    Bm[2, idx] = dQ[j] - (cphi / r) * Q[j]
                Dm = Cm * np.array(
                    [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]],
                    dtype=np.float64,
                )
            Ke_m += (Bm.T @ Dm @ Bm) * w_int

        # --- Bending stiffness, Mass, and Elastic Mount Collar ---
        for xi, wt in zip(gp_full, gw_full):
            s_gp = s0 + xi * Le
            r, phi, ks, kt, _, _, h = _interp_meridian_at_s(meridian, s_gp)
            cphi = math.cos(phi)
            sphi = math.sin(phi)
            Q, dQ, H, dH, d2H = eval_shapes(xi, Le)
            Db_s = E * (h**3) / (12.0 * (1.0 - nu * nu))
            w_int = c_n * r * Le * wt

            # Global displacement shape vectors & local normal w = -u_r*sphi + u_z*cphi
            Nur = np.zeros(n_loc, dtype=np.float64)
            Nuz = np.zeros(n_loc, dtype=np.float64)
            dNur = np.zeros(n_loc, dtype=np.float64)
            dNuz = np.zeros(n_loc, dtype=np.float64)
            d2Nur = np.zeros(n_loc, dtype=np.float64)
            d2Nuz = np.zeros(n_loc, dtype=np.float64)
            for j, idx in enumerate(iur):
                Nur[idx] = H[j]
                dNur[idx] = dH[j]
                d2Nur[idx] = d2H[j]
            for j, idx in enumerate(iuz):
                Nuz[idx] = H[j]
                dNuz[idx] = dH[j]
                d2Nuz[idx] = d2H[j]

            Nw = -sphi * Nur + cphi * Nuz
            # Meridional rotation beta_s = u_r'*sphi - u_z'*cphi
            B_bs = sphi * dNur - cphi * dNuz
            # chi_ss = d(beta_s)/ds = u_r''*sphi - u_z''*cphi - ks*(u_r'*cphi + u_z'*sphi)
            B_chi_ss = sphi * d2Nur - cphi * d2Nuz - ks * (cphi * dNur + sphi * dNuz)

            if n == 0:
                Bb = np.zeros((2, n_loc), dtype=np.float64)
                Bb[0, :] = B_chi_ss
                Bb[1, :] = (cphi / r) * B_bs
                Db = Db_s * np.array([[1.0, nu], [nu, 1.0]], dtype=np.float64)
                mass_mat = np.outer(Nur, Nur) + np.outer(Nuz, Nuz)
            else:
                Nut = np.zeros(n_loc, dtype=np.float64)
                dNut = np.zeros(n_loc, dtype=np.float64)
                for j, idx in enumerate(iut):
                    Nut[idx] = Q[j]
                    dNut[idx] = dQ[j]

                # beta_theta = (n*w - sphi*u_theta) / r = (n*cphi*u_z - sphi*(n*u_r + u_theta)) / r
                B_bt = (n * cphi * Nuz - sphi * (n * Nur + Nut)) / r
                # Exact derivative d(beta_theta)/ds using dr/ds=cphi, d(phi)/ds=-ks:
                # d(num)/ds = n*(cphi*u_z' + ks*sphi*u_z)
                #             - sphi*(n*u_r' + u_theta') + ks*cphi*(n*u_r + u_theta)
                dnum = (
                    n * (cphi * dNuz + ks * sphi * Nuz)
                    - sphi * (n * dNur + dNut)
                    + ks * cphi * (n * Nur + Nut)
                )
                dB_bt = (dnum / r) - (cphi / r) * B_bt

                # Sanders-Koiter curvatures:
                # chi_tt = (n/r)*beta_theta + (cphi/r)*beta_s
                B_chi_tt = (n / r) * B_bt + (cphi / r) * B_bs
                # 2*chi_st = d(beta_theta)/ds - (cphi/r)*beta_theta - (n/r)*beta_s
                #          + 0.5*(kt - ks)*(u_theta' + (cphi/r)*u_theta + (n/r)*(cphi*u_r + sphi*u_z))
                B_rot_term = dNut + (cphi / r) * Nut + (n / r) * (cphi * Nur + sphi * Nuz)
                B_2chi_st = (
                    dB_bt
                    - (cphi / r) * B_bt
                    - (n / r) * B_bs
                    + 0.5 * (kt - ks) * B_rot_term
                )

                Bb = np.vstack([B_chi_ss, B_chi_tt, B_2chi_st])
                Db = Db_s * np.array(
                    [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]],
                    dtype=np.float64,
                )
                mass_mat = np.outer(Nur, Nur) + np.outer(Nuz, Nuz) + np.outer(Nut, Nut)

            Ke_b += (Bb.T @ Db @ Bb) * w_int
            Me += mass_mat * (rho * h * w_int)
            Me_w += np.outer(Nw, Nw) * (rho * h * w_int)

            # Mount collar zone tracking & elastic felt spring support
            if r <= geom.mount_collar_radius_m:
                Me_mount += mass_mat * (rho * h * w_int)
                if geom.center_support == "pinned_felt":
                    Ke_b += (
                        geom.mount_trans_stiffness * np.outer(Nw, Nw)
                        + geom.mount_rot_stiffness * np.outer(B_bs, B_bs)
                    ) * w_int

        idx_grid = np.ix_(dofs, dofs)
        K[idx_grid] += Ke_m + Ke_b
        K_bend[idx_grid] += Ke_b
        M[idx_grid] += Me
        M_w[idx_grid] += Me_w
        M_mount[idx_grid] += Me_mount

    K = 0.5 * (K + K.T)
    K_bend = 0.5 * (K_bend + K_bend.T)
    M = 0.5 * (M + M.T)
    M_w = 0.5 * (M_w + M_w.T)
    M_mount = 0.5 * (M_mount + M_mount.T)

    return K, M, K_bend, M_w, M_mount, s_nodes


def _evaluate_eigenvector_on_grid(
    vec: np.ndarray,
    n: int,
    s_nodes: np.ndarray,
    meridian: ShellMeridian,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate global cylindrical FE eigenvector and project onto local (u, v, w)."""
    ne = s_nodes.shape[0] - 1
    l_ref = float(s_nodes[-1] - s_nodes[0]) / ne
    s_eval = meridian.s
    phi_eval = meridian.phi
    u_out = np.zeros_like(s_eval)
    v_out = np.zeros_like(s_eval)
    w_out = np.zeros_like(s_eval)

    for i, s_val in enumerate(s_eval):
        e = int(np.searchsorted(s_nodes, s_val, side="right")) - 1
        e = min(max(e, 0), ne - 1)
        s0, s1 = float(s_nodes[e]), float(s_nodes[e + 1])
        Le = s1 - s0
        xi = (s_val - s0) / Le
        xi2 = xi * xi
        xi3 = xi2 * xi
        s_fac = Le / l_ref

        q1 = (1.0 - xi) * (1.0 - 2.0 * xi)
        qm = 4.0 * xi * (1.0 - xi)
        q2 = xi * (2.0 * xi - 1.0)
        h1 = 1.0 - 3.0 * xi2 + 2.0 * xi3
        h2 = s_fac * (xi - 2.0 * xi2 + xi3)
        h3 = 3.0 * xi2 - 2.0 * xi3
        h4 = s_fac * (-xi2 + xi3)

        if n == 0:
            b = 4 * e
            ur = h1 * vec[b] + h2 * vec[b + 1] + h3 * vec[b + 4] + h4 * vec[b + 5]
            uz = h1 * vec[b + 2] + h2 * vec[b + 3] + h3 * vec[b + 6] + h4 * vec[b + 7]
            ut = 0.0
        else:
            b = 6 * e
            ur = h1 * vec[b] + h2 * vec[b + 1] + h3 * vec[b + 6] + h4 * vec[b + 7]
            uz = h1 * vec[b + 2] + h2 * vec[b + 3] + h3 * vec[b + 8] + h4 * vec[b + 9]
            ut = q1 * vec[b + 4] + qm * vec[b + 5] + q2 * vec[b + 10]

        cphi = math.cos(float(phi_eval[i]))
        sphi = math.sin(float(phi_eval[i]))
        u_out[i] = ur * cphi + uz * sphi
        v_out[i] = ut
        w_out[i] = -ur * sphi + uz * cphi

    return u_out, v_out, w_out


def solve_axisymmetric_shell_eigenmodes(
    geom: ShellGeometryParams,
    f_max_hz: float = 21600.0,
    min_elastic_freq_hz: float = 10.0,
    min_transverse_ke_fraction: float = 0.05,
    n_grid: int = 256,
    max_n: int = 120,
) -> ShellEigenResult:
    """Solve all elastic flexural/coupled eigenmodes of an axisymmetric shell below f_max_hz.

    Filters out:
    - Rigid-body zero modes (f < min_elastic_freq_hz)
    - Purely in-plane membrane/shear modes (transverse KE fraction < min_transverse_ke_fraction)
      which cannot be excited transversely or radiate normal acoustic waves.
    Checks for any non-physical negative eigenvalues and computes exact residuals.
    """
    meridian = build_shell_meridian(geom, n_grid=n_grid)
    omega_max_sq = (2.0 * math.pi * f_max_hz) ** 2

    freqs_list: list[float] = []
    n_list: list[int] = []
    s_ord_list: list[int] = []
    w_list: list[np.ndarray] = []
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    trans_frac_list: list[float] = []
    bend_frac_list: list[float] = []
    mount_frac_list: list[float] = []
    res_list: list[float] = []

    negative_eigs: list[tuple[int, float]] = []
    rigid_body_count = 0
    inplane_skipped_count = 0

    for n in range(max_n + 1):
        K, M, K_bend, M_w, M_mount, s_nodes = _assemble_harmonic_matrices(geom, meridian, n)
        n_dof = K.shape[0]

        # Apply essential boundary conditions at inner edge if clamped
        if geom.center_support == "clamped":
            fixed = [0, 1, 2, 3] if n == 0 else [0, 1, 2, 3, 4]
            free = [i for i in range(n_dof) if i not in fixed]
            K_sub = K[np.ix_(free, free)]
            M_sub = M[np.ix_(free, free)]
            Kb_sub = K_bend[np.ix_(free, free)]
            Mw_sub = M_w[np.ix_(free, free)]
            Mm_sub = M_mount[np.ix_(free, free)]
        else:
            free = list(range(n_dof))
            K_sub, M_sub, Kb_sub, Mw_sub, Mm_sub = K, M, K_bend, M_w, M_mount

        # Solve generalized symmetric eigenproblem for all eigenvalues <= omega_max^2
        # Include slightly negative lower bound to detect any non-physical negative eigenvalues
        eigvals, eigvecs = eigh(
            K_sub,
            M_sub,
            subset_by_value=(-1e12, omega_max_sq),
        )

        # Record any significantly negative eigenvalues (beyond floating-point ~1e-3 rad^2/s^2 noise)
        for ev in eigvals:
            if ev < -1.0:
                negative_eigs.append((n, float(ev)))

        found_elastic_for_n = 0
        s_ord = 1 if (n in (0, 1) and geom.center_support == "free") else 0

        for k_idx in range(eigvals.shape[0]):
            lam = float(eigvals[k_idx])
            if lam <= 0.0:
                rigid_body_count += 1
                continue
            freq = math.sqrt(lam) / (2.0 * math.pi)
            if freq < min_elastic_freq_hz:
                rigid_body_count += 1
                continue
            if freq >= f_max_hz:
                continue

            xk = eigvecs[:, k_idx]
            # Normalize eigenvector to unit mass: x^T M x = 1 -> physical modal mass = 1 kg
            m_norm = float(xk @ (M_sub @ xk))
            if m_norm <= 0.0:
                continue
            xk = xk / math.sqrt(m_norm)

            # Transverse kinetic energy fraction
            t_frac = float((xk @ (Mw_sub @ xk)))
            if t_frac < min_transverse_ke_fraction:
                inplane_skipped_count += 1
                continue

            # Bending strain energy fraction
            k_tot = float(xk @ (K_sub @ xk))
            b_frac = float(xk @ (Kb_sub @ xk)) / max(k_tot, 1e-30)

            # Center-mount collar kinetic energy fraction
            mnt_frac = float(xk @ (Mm_sub @ xk))

            # Residual ||K x - lam M x|| / (lam ||M x||)
            mx = M_sub @ xk
            kx = K_sub @ xk
            res = float(np.linalg.norm(kx - lam * mx) / max(lam * np.linalg.norm(mx), 1e-30))

            # Expand back to full DOF vector
            full_x = np.zeros(n_dof, dtype=np.float64)
            full_x[free] = xk
            u_g, v_g, w_g = _evaluate_eigenvector_on_grid(full_x, n, s_nodes, meridian)

            # Re-normalize w_g to the same convention as CY1 ModalBank:
            # sqrt(M_shell) * w_g has unit disk-mass-weighted RMS = 1 (so strike gain matches CY1!)
            # Specifically, since x^T M x = 1 kg, multiplying by sqrt(M_shell) makes dimensionless
            # mode shape phi_k have area/mass average <phi^2> = 1!
            scale = math.sqrt(meridian.mass_kg)
            u_g *= scale
            v_g *= scale
            w_g *= scale
            # Canonical sign: positive at outer edge
            if w_g[-1] < 0.0:
                u_g = -u_g
                v_g = -v_g
                w_g = -w_g

            freqs_list.append(freq)
            n_list.append(n)
            s_ord_list.append(s_ord)
            w_list.append(w_g)
            u_list.append(u_g)
            v_list.append(v_g)
            trans_frac_list.append(t_frac)
            bend_frac_list.append(b_frac)
            mount_frac_list.append(mnt_frac)
            res_list.append(res)
            s_ord += 1
            found_elastic_for_n += 1

        if found_elastic_for_n == 0 and n >= 4:
            break

    # Sort all unique (n, s_ord) modes by frequency
    order = np.argsort(freqs_list)
    freqs_arr = np.array([freqs_list[i] for i in order], dtype=np.float64)
    n_arr = np.array([n_list[i] for i in order], dtype=np.int32)
    s_arr = np.array([s_ord_list[i] for i in order], dtype=np.int32)
    w_arr = np.stack([w_list[i] for i in order], axis=0)
    u_arr = np.stack([u_list[i] for i in order], axis=0)
    v_arr = np.stack([v_list[i] for i in order], axis=0)
    trans_arr = np.array([trans_frac_list[i] for i in order], dtype=np.float64)
    bend_arr = np.array([bend_frac_list[i] for i in order], dtype=np.float64)
    mount_arr = np.array([mount_frac_list[i] for i in order], dtype=np.float64)
    res_arr = np.array([res_list[i] for i in order], dtype=np.float64)

    # Compute physical coincidence frequency proxy using mean thickness
    h_mean = float(np.mean(meridian.thickness))
    D_mean = (
        geom.youngs_modulus_pa
        * (h_mean**3)
        / (12.0 * (1.0 - geom.poissons_ratio**2))
    )
    f_c_approx = (
        (geom.air_speed_m_s**2)
        / (2.0 * math.pi)
        * math.sqrt(geom.density_kg_m3 * h_mean / D_mean)
    )

    metadata = {
        "profile_type": geom.profile_type,
        "center_support": geom.center_support,
        "num_elements": geom.num_elements,
        "is_virtual_geometry": True,
        "shell_mass_kg": meridian.mass_kg,
        "unique_elastic_modes": int(freqs_arr.shape[0]),
        "rigid_body_modes_filtered": rigid_body_count,
        "inplane_modes_filtered": inplane_skipped_count,
        "negative_eigenvalues_count": len(negative_eigs),
        "negative_eigenvalues": negative_eigs[:10],
        "max_residual": float(np.max(res_arr)) if res_arr.size else 0.0,
        "median_residual": float(np.median(res_arr)) if res_arr.size else 0.0,
        "fundamental_freq_hz": float(freqs_arr[0]) if freqs_arr.size else 0.0,
        "highest_freq_hz": float(freqs_arr[-1]) if freqs_arr.size else 0.0,
        "max_nodal_diameter": int(np.max(n_arr)) if n_arr.size else 0,
        "coincidence_freq_approx_hz": f_c_approx,
    }

    return ShellEigenResult(
        frequencies_hz=freqs_arr,
        nodal_diameters=n_arr,
        nodal_circles=s_arr,
        normal_shapes=w_arr,
        meridional_shapes=u_arr,
        circumferential_shapes=v_arr,
        transverse_energy_fraction=trans_arr,
        bending_energy_fraction=bend_arr,
        mount_energy_fraction=mount_arr,
        residuals=res_arr,
        meridian=meridian,
        radial_grid_norm=meridian.r / geom.r_out,
        metadata=metadata,
    )
