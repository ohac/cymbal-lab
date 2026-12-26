"""Physical modal-subspace non-axisymmetric perturbation (virtual hammering, CY3 Section 8).

Explicit distinction from CY1/CY2 empirical frequency split:
- CY1/CY2 empirical split simply shifted cos/sin frequencies by +/- delta without changing
  mode shapes or coupling different circumferential wavenumbers n != n'.
- This module applies a VIRTUAL 2D localized thickness & stiffness perturbation field
  delta_h(r, theta) (representing virtual hammering dimples, NOT laser-measured hammering)
  directly to the modal mass and stiffness matrices within frequency blocks:
      (K_0 + delta_K) C = omega_tilde^2 (M_0 + delta_M) C
  producing:
    1. Physically determined degenerate pair splitting
    2. Genuine linear hybridization across DIFFERENT circumferential wavenumbers (n != n')
    3. Rotated and distorted 2D spatial mode shapes phi_tilde_m(r, theta) = sum_k C_{km} phi_k(r, theta)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import eigh

from .modes import ModalBank


@dataclass
class VirtualHammeringParams:
    """Parameters for virtual non-axisymmetric mass & stiffness perturbation."""

    num_dimples: int = 28
    thickness_perturb_std: float = 0.045  # +/-4.5% local thickness variation
    stiffness_prestress_std: float = 0.070  # +/-7.0% local work-hardening stiffness variation
    dimple_width_norm: float = 0.075  # Gaussian dimple width in normalized radius units
    block_size: int = 48  # Contiguous modes per frequency block for fast eigen-perturbation
    max_perturbed_modes: int = 256  # Apply physical 2D perturbation to lowest N modes (where beating is most audible)
    seed: int = 1337


@dataclass
class PerturbedModalBank(ModalBank):
    """ModalBank whose spatial_response evaluates true hybridized 2D mode shapes via C."""

    base_bank: ModalBank = field(default=None, repr=False)  # type: ignore[assignment]
    mixing_blocks: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list, repr=False)

    def spatial_response(self, radius_norm: float, angle_rad: float = 0.0) -> np.ndarray:
        """Evaluate true hybridized 2D mode shape phi_tilde_m(r_s, theta_s) = sum_k C_{km} phi_k(r_s, theta_s)."""
        base_resp = self.base_bank.spatial_response(radius_norm, angle_rad)
        out = base_resp.copy()
        for blk_idx, C_blk in self.mixing_blocks:
            # Columns of C_blk are eigenvectors in the base modal coordinates
            out[blk_idx] = C_blk.T @ base_resp[blk_idx]
        return out


def apply_virtual_hammering_perturbation(
    bank: ModalBank,
    params: VirtualHammeringParams | None = None,
) -> tuple[PerturbedModalBank, dict[str, Any]]:
    """Apply physical mass & stiffness perturbation to a ModalBank in frequency blocks.

    Returns (PerturbedModalBank, diagnostics_dict).
    """
    p = params if params is not None else VirtualHammeringParams()
    t0 = time.perf_counter()
    rng = np.random.default_rng(p.seed)

    # 1. Build virtual 2D hammering fields delta_m(r, theta) and delta_k(r, theta) on (r, theta) grid
    n_r, n_th = 32, 48
    r_grid = np.linspace(0.08, 0.98, n_r, dtype=np.float64)
    th_grid = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
    R_mesh, TH_mesh = np.meshgrid(r_grid, th_grid, indexing="ij")
    X_mesh = R_mesh * np.cos(TH_mesh)
    Y_mesh = R_mesh * np.sin(TH_mesh)

    # Place deterministic virtual hammer dimples across bow and outer bell
    dimple_r = rng.uniform(0.22, 0.92, size=p.num_dimples)
    dimple_th = rng.uniform(0.0, 2.0 * math.pi, size=p.num_dimples)
    dimple_dh = rng.normal(0.0, p.thickness_perturb_std, size=p.num_dimples)
    dimple_dk = rng.normal(0.0, p.stiffness_prestress_std, size=p.num_dimples)

    field_dh = np.zeros_like(R_mesh)
    field_dk = np.zeros_like(R_mesh)
    inv_2w2 = 1.0 / (2.0 * p.dimple_width_norm * p.dimple_width_norm)
    for d in range(p.num_dimples):
        xd = dimple_r[d] * math.cos(dimple_th[d])
        yd = dimple_r[d] * math.sin(dimple_th[d])
        g = np.exp(-((X_mesh - xd) ** 2 + (Y_mesh - yd) ** 2) * inv_2w2)
        field_dh += dimple_dh[d] * g
        field_dk += dimple_dk[d] * g

    # Bound perturbations safely so perturbed M and K remain strictly positive definite
    field_dh = np.clip(field_dh, -0.20, 0.20)
    # Bending stiffness D ~ h^3 => dD/D ~ 3*dh/h plus local work-hardening prestress
    field_stiff = np.clip(3.0 * field_dh + field_dk, -0.35, 0.45)

    # Area integration weights normalized to unit disk integral = 1
    dr = r_grid[1] - r_grid[0]
    dth = 2.0 * math.pi / n_th
    area_w = (R_mesh * dr * dth) / float(np.sum(R_mesh * dr * dth))

    # 2. Evaluate base 2D mode shapes on the (n_r, n_th) grid for modes 0..n_pert-1
    M_tot = bank.num_modes
    n_pert = min(p.max_perturbed_modes, M_tot)
    phi_2d = np.empty((n_pert, n_r * n_th), dtype=np.float64)
    for k in range(n_pert):
        w_r = np.interp(r_grid, bank.radial_grid, bank.radial_profiles[k])
        nk = int(bank.nodal_diameters[k])
        pk = int(bank.angular_parity[k])
        if pk == 0 or nk == 0:
            ang = np.ones(n_th, dtype=np.float64)
        elif pk == 1:
            ang = math.sqrt(2.0) * np.cos(nk * th_grid)
        else:
            ang = math.sqrt(2.0) * np.sin(nk * th_grid)
        phi_2d[k] = np.outer(w_r, ang).ravel()

    w_mass_flat = (area_w * field_dh).ravel()
    w_stiff_flat = (area_w * field_stiff).ravel()
    w_base_flat = area_w.ravel()

    # Normalize mode shapes on this quadrature grid so integral phi_i^2 dA = 1
    norms = np.sqrt(np.maximum(np.sum((phi_2d * phi_2d) * w_base_flat[None, :], axis=1), 1e-12))
    phi_2d_n = phi_2d / norms[:, None]

    # 3. Solve blockwise perturbed generalized eigenproblems (K0 + dK) C = w^2 (M0 + dM) C
    new_freqs = bank.frequencies_hz.copy()
    new_decay = bank.decay_rates.copy()
    new_t60 = bank.t60_seconds.copy()
    new_rad = bank.radiation_weights.copy()
    new_gains = bank.excitation_gains.copy()

    mixing_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    cross_n_fractions: list[float] = []
    rel_freq_shifts: list[float] = []

    for start in range(0, n_pert, p.block_size):
        end = min(start + p.block_size, n_pert)
        blk_idx = np.arange(start, end, dtype=np.int64)
        B = end - start
        Phi_b = phi_2d_n[start:end]  # (B, G2D)
        omega_b = 2.0 * math.pi * bank.frequencies_hz[blk_idx]

        # Symmetric physical perturbation matrices in the modal subspace
        dM = (Phi_b * w_mass_flat[None, :]) @ Phi_b.T
        dK_norm = (Phi_b * w_stiff_flat[None, :]) @ Phi_b.T
        dK = (omega_b[:, None] * omega_b[None, :]) * dK_norm

        M_blk = np.eye(B, dtype=np.float64) + 0.5 * (dM + dM.T)
        K_blk = np.diag(omega_b * omega_b) + 0.5 * (dK + dK.T)

        eigvals, C_blk = eigh(K_blk, M_blk)
        # Ensure strictly positive frequencies
        eigvals = np.maximum(eigvals, (2.0 * math.pi * 10.0) ** 2)
        f_new_blk = np.sqrt(eigvals) / (2.0 * math.pi)

        # Normalize C_blk columns so sum_k C_{km}^2 = 1 for consistent weighting
        col_norms = np.linalg.norm(C_blk, axis=0)
        C_unit = C_blk / np.maximum(col_norms[None, :], 1e-12)
        W_sq = C_unit * C_unit  # (B, B) energy weight of base mode k in hybridized mode m

        # Transform frequency-dependent properties via energy-weighted superposition
        new_freqs[blk_idx] = np.minimum(f_new_blk, 0.45 * 48000.0)
        new_decay[blk_idx] = W_sq.T @ bank.decay_rates[blk_idx]
        new_t60[blk_idx] = math.log(1000.0) / new_decay[blk_idx]
        # Radiation weight (RMS superposition of base radiation weights)
        new_rad[blk_idx] = np.sqrt(W_sq.T @ (bank.radiation_weights[blk_idx] ** 2))
        new_gains[blk_idx] = np.sqrt(W_sq.T @ (bank.excitation_gains[blk_idx] ** 2))

        mixing_blocks.append((blk_idx, C_blk))

        # Quantify cross-n hybridization (fraction of modal energy NOT in the dominant n)
        n_blk = bank.nodal_diameters[blk_idx]
        for m_loc in range(B):
            weights_m = W_sq[:, m_loc]
            n_energy: dict[int, float] = {}
            for k_loc in range(B):
                nk = int(n_blk[k_loc])
                n_energy[nk] = n_energy.get(nk, 0.0) + float(weights_m[k_loc])
            dom_frac = max(n_energy.values())
            cross_n_fractions.append(1.0 - dom_frac)
            rel_freq_shifts.append(
                abs(float(f_new_blk[m_loc] - bank.frequencies_hz[blk_idx[m_loc]]))
                / max(float(bank.frequencies_hz[blk_idx[m_loc]]), 1e-6)
            )

    elapsed = time.perf_counter() - t0
    diag = {
        "is_virtual_hammering": True,
        "num_dimples": p.num_dimples,
        "perturbed_mode_count": n_pert,
        "mean_cross_n_mixing_fraction": float(np.mean(cross_n_fractions)) if cross_n_fractions else 0.0,
        "max_cross_n_mixing_fraction": float(np.max(cross_n_fractions)) if cross_n_fractions else 0.0,
        "modes_with_gt10pct_cross_n_mixing": int(sum(1 for x in cross_n_fractions if x > 0.10)),
        "mean_rel_freq_shift_pct": float(100.0 * np.mean(rel_freq_shifts)) if rel_freq_shifts else 0.0,
        "max_rel_freq_shift_pct": float(100.0 * np.max(rel_freq_shifts)) if rel_freq_shifts else 0.0,
        "elapsed_s": elapsed,
    }

    meta = dict(bank.metadata)
    meta["asymmetry_perturbation"] = diag

    pert_bank = PerturbedModalBank(
        frequencies_hz=new_freqs,
        decay_rates=new_decay,
        t60_seconds=new_t60,
        excitation_gains=new_gains,
        initial_phases=bank.initial_phases.copy(),
        radiation_weights=new_rad,
        nodal_diameters=bank.nodal_diameters.copy(),
        nodal_circles=bank.nodal_circles.copy(),
        angular_parity=bank.angular_parity.copy(),
        radial_grid=bank.radial_grid.copy(),
        radial_profiles=bank.radial_profiles.copy(),
        model_type=f"{bank.model_type}_perturbed",
        metadata=meta,
        base_bank=bank,
        mixing_blocks=mixing_blocks,
    )
    return pert_bank, diag
