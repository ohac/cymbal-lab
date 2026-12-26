"""Offline spatial acoustic radiation model for CY2.

Computes mode-shape-dependent acoustic radiation weights from each mode's
radial profile W_k(r), shell elevation z(r), and circumferential order n_k.

Physical formulation & explicit assumptions:
1. Baffled Rayleigh Integral ("rayleigh_baffled"):
   Assumes the vibrating axisymmetric surface sits in an infinite rigid planar baffle.
   Using the exact Jacobi-Anger azimuthal identity:
     integral_0^{2pi} cos(n*theta) * exp(j*k*r*sin(th)*cos(theta - phi)) dtheta
       = 2*pi * j^n * J_n(k*r*sin(th)) * cos(n*phi),
   the 2D far-field Rayleigh integral reduces exactly to a 1D radial integral:
     I_k(th) = integral_{r_in}^{r_out} W_k(r) * exp(j*k*z(r)*cos(th)) * J_n(k*r*sin(th)) * r ds.
   The exact hemispherical radiation efficiency is:
     sigma_baffled(k) = k^2 * [ integral_0^{pi/2} |I_k(th)|^2 sin(th) dth ] / [ integral W_k(r)^2 r ds ],
   which approaches 1.0 in the high-frequency limit (exact match to rigid piston 1 - J1(2ka)/(ka)).

2. Unbaffled Dipole-Corrected Rayleigh Model ("rayleigh_unbaffled"):
   A real cymbal hangs freely in air (NO infinite rigid baffle). Opposite acoustic
   pressures on the upper and lower surfaces cancel around the free outer edge when
   acoustic wavelength exceeds the disk dimensions (k*a < ~2), turning low-frequency
   monopole-like baffled radiation into dipole-like cancellation. We apply an explicit
   unbaffled dipole acoustic short-circuiting correction factor:
     D_unbaffled(k*a) = (k*a / 1.8)^2 / (1 + (k*a / 1.8)^2)
   so sigma_unbaffled = sigma_baffled * D_unbaffled, while preserving full mode-shape
   interference (J_n acoustic short-circuiting, coincidence peak, and Bell geometry effects).
   NOTE: Exact 3D edge diffraction requires BEM (planned only if needed after CY2).

3. Directional Far-Field Observation ("rayleigh_directional"):
   Evaluates |k * I_k(th_obs)| at a specified elevation angle th_obs (averaged over a
   narrow angular cone +/- delta_th to model finite room/mic aperture without artificial
   single-angle specular zeros), combined with the unbaffled dipole factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import jv

from .modes import ModalBank


SpatialRadiationModel = Literal[
    "cy1_empirical",
    "rayleigh_baffled",
    "rayleigh_unbaffled",
    "rayleigh_directional",
]


@dataclass
class AcousticRadiationConfig:
    """Configuration for CY2 spatial mode-shape acoustic radiation."""

    model: SpatialRadiationModel = "rayleigh_unbaffled"
    air_speed_m_s: float = 343.0
    outer_radius_m: float = 0.254
    observer_elevation_deg: float = 38.0  # Overhead/drummer mic angle from vertical axis
    observer_aperture_deg: float = 12.0  # Angular averaging cone for directional model
    unbaffled_ka_cutoff: float = 1.8  # Dipole edge short-circuiting transition ka
    high_freq_rolloff_hz: float = 16500.0  # Air absorption / finite contact area
    n_theta_quad: int = 36  # Gauss-Legendre quadrature order over elevation [0, pi/2]


def _compute_rayleigh_radial_integrals(
    freqs_hz: np.ndarray,
    nodal_n: np.ndarray,
    radial_profiles: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    ds_factor: np.ndarray,
    theta_vals: np.ndarray,
    air_speed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute |I_k(theta)|^2 for all modes k and elevation angles theta.

    Returns
    -------
    I_sq : (M, T) array of |I_k(theta)|^2
    w_norm_sq : (M,) array of integral W_k(r)^2 * r ds
    """
    M, G = radial_profiles.shape
    T = theta_vals.shape[0]
    k_arr = 2.0 * math.pi * freqs_hz / air_speed  # (M,)

    # Trapezoidal integration weights for integral (...) * r ds over radial grid
    dr_wts = np.zeros(G, dtype=np.float64)
    dr_wts[0] = 0.5 * (r_m[1] - r_m[0])
    dr_wts[-1] = 0.5 * (r_m[-1] - r_m[-2])
    dr_wts[1:-1] = 0.5 * (r_m[2:] - r_m[:-2])
    area_wts = dr_wts * r_m * ds_factor  # r * ds weights

    w_norm_sq = np.sum((radial_profiles * radial_profiles) * area_wts[None, :], axis=1)
    w_norm_sq = np.maximum(w_norm_sq, 1e-30)

    sin_th = np.sin(theta_vals)  # (T,)
    cos_th = np.cos(theta_vals)  # (T,)

    I_sq = np.empty((M, T), dtype=np.float64)
    has_z = bool(np.any(np.abs(z_m) > 1e-9))

    # Group by unique nodal diameter n so jv(n, ...) can be vectorized across modes with same n
    unique_ns = np.unique(nodal_n)
    for n_val in unique_ns:
        idx = np.where(nodal_n == n_val)[0]
        k_sub = k_arr[idx]  # (K,)
        w_sub = radial_profiles[idx] * area_wts[None, :]  # (K, G)

        # Evaluate per elevation angle t to keep memory small and cache-friendly
        for t_i in range(T):
            kr_sin = (k_sub * sin_th[t_i])[:, None] * r_m[None, :]  # (K, G)
            bessel = jv(int(n_val), kr_sin)  # (K, G)
            if has_z:
                phase = np.exp(1j * (k_sub * cos_th[t_i])[:, None] * z_m[None, :])
                integ = np.sum(w_sub * bessel * phase, axis=1)
                I_sq[idx, t_i] = (integ.real * integ.real) + (integ.imag * integ.imag)
            else:
                integ_r = np.sum(w_sub * bessel, axis=1)
                I_sq[idx, t_i] = integ_r * integ_r

    return I_sq, w_norm_sq


def compute_spatial_radiation_weights(
    bank: ModalBank,
    rad_cfg: AcousticRadiationConfig,
    r_m: np.ndarray | None = None,
    z_m: np.ndarray | None = None,
    ds_dr: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute offline mode-shape-dependent acoustic radiation weights for a ModalBank.

    Returns
    -------
    weights : (M,) radiation amplitude weights R_k (normalized to comparable RMS scale)
    diagnostics : dict with sigma_baffled, sigma_unbaffled, directivity_weight, ka
    """
    if rad_cfg.model == "cy1_empirical":
        return bank.radiation_weights.copy(), {
            "radiation_weights": bank.radiation_weights.copy()
        }

    if r_m is None:
        r_m = bank.radial_grid * rad_cfg.outer_radius_m
    if z_m is None:
        z_m = np.zeros_like(r_m)
    if ds_dr is None:
        ds_dr = np.ones_like(r_m)

    k_arr = 2.0 * math.pi * bank.frequencies_hz / rad_cfg.air_speed_m_s
    ka = k_arr * rad_cfg.outer_radius_m

    # Gauss-Legendre quadrature over theta in [0, pi/2]
    pts, wts = np.polynomial.legendre.leggauss(rad_cfg.n_theta_quad)
    th_quad = 0.25 * math.pi * (pts + 1.0)
    wt_quad = 0.25 * math.pi * wts

    I_sq, w_norm_sq = _compute_rayleigh_radial_integrals(
        freqs_hz=bank.frequencies_hz,
        nodal_n=bank.nodal_diameters,
        radial_profiles=bank.radial_profiles,
        r_m=r_m,
        z_m=z_m,
        ds_factor=ds_dr,
        theta_vals=th_quad,
        air_speed=rad_cfg.air_speed_m_s,
    )

    # Exact baffled Rayleigh radiation efficiency sigma_baffled(k)
    hemisphere_int = np.sum(I_sq * (np.sin(th_quad) * wt_quad)[None, :], axis=1)
    sigma_baffled = (k_arr * k_arr) * (hemisphere_int / w_norm_sq)

    # Unbaffled dipole edge short-circuiting factor
    ratio_u = ka / rad_cfg.unbaffled_ka_cutoff
    dipole_factor = (ratio_u * ratio_u) / (1.0 + ratio_u * ratio_u)
    sigma_unbaffled = sigma_baffled * dipole_factor

    # Directional far-field response around observer_elevation_deg
    th_center = math.radians(rad_cfg.observer_elevation_deg)
    half_ap = math.radians(0.5 * rad_cfg.observer_aperture_deg)
    th_dir = np.linspace(
        max(0.0, th_center - half_ap),
        min(0.5 * math.pi, th_center + half_ap),
        9,
        dtype=np.float64,
    )
    I_dir_sq, _ = _compute_rayleigh_radial_integrals(
        freqs_hz=bank.frequencies_hz,
        nodal_n=bank.nodal_diameters,
        radial_profiles=bank.radial_profiles,
        r_m=r_m,
        z_m=z_m,
        ds_factor=ds_dr,
        theta_vals=th_dir,
        air_speed=rad_cfg.air_speed_m_s,
    )
    # Directional power density normalized to the same scale as sigma
    sigma_dir = (k_arr * k_arr) * (np.mean(I_dir_sq, axis=1) / w_norm_sq) * dipole_factor

    # Gentle high-frequency air absorption / finite stick-tip rolloff
    hf_rolloff = 1.0 / np.sqrt(
        1.0 + np.power(bank.frequencies_hz / rad_cfg.high_freq_rolloff_hz, 4.0)
    )

    if rad_cfg.model == "rayleigh_baffled":
        raw_w = np.sqrt(np.maximum(sigma_baffled, 0.0)) * hf_rolloff
    elif rad_cfg.model == "rayleigh_unbaffled":
        raw_w = np.sqrt(np.maximum(sigma_unbaffled, 0.0)) * hf_rolloff
    elif rad_cfg.model == "rayleigh_directional":
        raw_w = np.sqrt(np.maximum(sigma_dir, 0.0)) * hf_rolloff
    else:
        raise ValueError(f"Unknown radiation model: {rad_cfg.model}")

    # Scale factor (0.42) aligns overall loudness with CY1 empirical radiation weights
    # (whose peak at f_c was ~0.37) while preserving exact relative mode-to-mode physics.
    weights = 0.42 * raw_w

    return weights, {
        "ka": ka,
        "sigma_baffled": sigma_baffled,
        "sigma_unbaffled": sigma_unbaffled,
        "sigma_directional": sigma_dir,
        "dipole_factor": dipole_factor,
        "radiation_weights": weights,
    }


def apply_radiation_model(
    bank: ModalBank,
    rad_cfg: AcousticRadiationConfig,
    r_m: np.ndarray | None = None,
    z_m: np.ndarray | None = None,
    ds_dr: np.ndarray | None = None,
) -> tuple[ModalBank, dict[str, np.ndarray]]:
    """Return a shallow-copied ModalBank with updated offline radiation weights."""
    from dataclasses import replace

    weights, diag = compute_spatial_radiation_weights(
        bank, rad_cfg, r_m=r_m, z_m=z_m, ds_dr=ds_dr
    )
    meta = dict(bank.metadata)
    meta["radiation_model"] = rad_cfg.model
    meta["observer_elevation_deg"] = rad_cfg.observer_elevation_deg
    new_bank = replace(bank, radiation_weights=weights, metadata=meta)
    return new_bank, diag
