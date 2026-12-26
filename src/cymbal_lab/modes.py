"""Modal generators for CY1:
- Model A ("empirical_inharmonic"): Empirical inharmonic modal baseline.
- Model B ("kirchhoff_plate"): Physically derived free-edge circular Kirchhoff-Love
  thin plate eigenmodes computed via Bessel/modified-Bessel determinant root-finding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive, jv

from .config import CymbalConfig


LN_1000 = math.log(1000.0)


@dataclass
class ModalBank:
    """Explicit representation of a cymbal's vibration modes."""

    frequencies_hz: np.ndarray  # (M,) undamped natural frequencies f_k [Hz]
    decay_rates: np.ndarray  # (M,) exponential decay rates sigma_k [1/s]
    t60_seconds: np.ndarray  # (M,) 60 dB decay times [s]
    excitation_gains: np.ndarray  # (M,) base modal amplitude weights
    initial_phases: np.ndarray  # (M,) initial phase offsets [rad]
    radiation_weights: np.ndarray  # (M,) acoustic radiation weights
    nodal_diameters: np.ndarray  # (M,) integer n >= 0
    nodal_circles: np.ndarray  # (M,) integer s >= 0
    angular_parity: np.ndarray  # (M,) 0 (axisymmetric), +1 (cos), -1 (sin)
    radial_grid: np.ndarray  # (G,) normalized radius xi in [0, 1]
    radial_profiles: np.ndarray  # (M, G) normalized radial mode shape W_k(xi)
    model_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_modes(self) -> int:
        return int(self.frequencies_hz.shape[0])

    def spatial_response(self, radius_norm: float, angle_rad: float = 0.0) -> np.ndarray:
        """Evaluate modal spatial response phi_k(r_s, theta_s) at a strike point."""
        r = float(np.clip(radius_norm, 0.0, 1.0))
        # Vectorized linear interpolation along radial_grid
        grid = self.radial_grid
        idx_hi = int(np.searchsorted(grid, r, side="right"))
        idx_hi = min(max(idx_hi, 1), grid.shape[0] - 1)
        idx_lo = idx_hi - 1
        t = (r - grid[idx_lo]) / (grid[idx_hi] - grid[idx_lo])
        w_r = (1.0 - t) * self.radial_profiles[:, idx_lo] + t * self.radial_profiles[:, idx_hi]

        # Angular factor: 1 for n=0, sqrt(2)*cos(n*theta) for parity=+1, sqrt(2)*sin(n*theta) for -1
        # The sqrt(2) preserves equal spatial RMS energy across axisymmetric and degenerate pairs.
        n = self.nodal_diameters.astype(np.float64)
        angular = np.ones_like(w_r)
        cos_mask = self.angular_parity == 1
        sin_mask = self.angular_parity == -1
        if np.any(cos_mask):
            angular[cos_mask] = math.sqrt(2.0) * np.cos(n[cos_mask] * angle_rad)
        if np.any(sin_mask):
            angular[sin_mask] = math.sqrt(2.0) * np.sin(n[sin_mask] * angle_rad)

        return w_r * angular


# ---------------------------------------------------------------------------
# Kirchhoff-Love free circular plate solver (Model B)
# ---------------------------------------------------------------------------


def kirchhoff_free_plate_determinant(n: int, lam: float | np.ndarray, nu: float) -> float | np.ndarray:
    """Scaled Kirchhoff-Love free-edge characteristic determinant D_n(lambda; nu).

    Uses exponentially scaled modified Bessel functions ive(n, lam) = exp(-lam) * I_n(lam)
    to prevent floating-point overflow at large lambda. Zeros of this determinant are
    mathematically identical to zeros of the unscaled free-edge determinant (Leissa, 1969).
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    j_n = jv(n, lam_arr)
    j_np1 = jv(n + 1, lam_arr)
    ie_n = ive(n, lam_arr)
    ie_np1 = ive(n + 1, lam_arr)

    one_minus_nu = 1.0 - nu
    lam2 = lam_arr * lam_arr
    n2 = float(n * n)

    # M_r = 0 row (using lam*J_n' = n*J_n - lam*J_{n+1}, lam*I_n' = n*I_n + lam*I_{n+1})
    m_j = (one_minus_nu * n * (n - 1) - lam2) * j_n + (one_minus_nu * lam_arr) * j_np1
    m_i = (one_minus_nu * n * (n - 1) + lam2) * ie_n - (one_minus_nu * lam_arr) * ie_np1

    # V_r = 0 row (Kelvin-Kirchhoff effective shear)
    v_j = (one_minus_nu * n2 * (1 - n) - n * lam2) * j_n + (
        lam2 + one_minus_nu * n2
    ) * lam_arr * j_np1
    v_i = (one_minus_nu * n2 * (1 - n) + n * lam2) * ie_n + (
        lam2 - one_minus_nu * n2
    ) * lam_arr * ie_np1

    det = m_j * v_i - m_i * v_j
    if np.ndim(lam) == 0:
        return float(det)
    return det


def solve_kirchhoff_free_plate_eigenvalues(
    nu: float,
    lambda_max: float,
    scan_step: float = 0.08,
) -> list[tuple[int, int, float]]:
    """Find all elastic free-edge circular plate eigenvalues (n, s, lambda) <= lambda_max.

    Returns a list of (nodal_diameters n, nodal_circles s, dimensionless root lambda).
    Rigid-body zero modes (n=0, 1 at lambda=0) are excluded by starting above lambda=0.5.
    """
    roots: list[tuple[int, int, float]] = []
    # Conservative upper bound on n: for free circular plate, lowest root lambda_{n,0}
    # grows roughly like n + O(n^(1/3)) for large n, and specifically > 0.75 * n for n >= 4.
    n = 0
    while True:
        # Lower bound for first positive elastic root:
        # For n=0: first elastic root ~3.00; n=1: ~4.52; n=2: ~2.29; n>=3: grows monotonically.
        lam_lo = 0.5 if n <= 2 else max(0.5, 0.65 * n)
        if lam_lo >= lambda_max:
            break

        num_pts = max(16, int(math.ceil((lambda_max - lam_lo) / scan_step)) + 1)
        grid = np.linspace(lam_lo, lambda_max, num_pts)
        vals = kirchhoff_free_plate_determinant(n, grid, nu)

        # Find sign changes
        n_roots: list[float] = []
        for i in range(len(grid) - 1):
            v0 = vals[i]
            v1 = vals[i + 1]
            if v0 == 0.0:
                n_roots.append(float(grid[i]))
            elif v0 * v1 < 0.0:
                root = brentq(
                    lambda x: kirchhoff_free_plate_determinant(n, x, nu),
                    float(grid[i]),
                    float(grid[i + 1]),
                    xtol=1e-11,
                    rtol=1e-11,
                )
                n_roots.append(float(root))

        if not n_roots:
            # Once n >= 3 has no roots below lambda_max, higher n have strictly larger roots
            if n >= 3:
                break
        else:
            # Nodal circle index s:
            # For n=0 and n=1, s=0 is the rigid-body mode (lambda=0), so elastic roots start at s=1.
            # For n>=2, elastic roots start at s=0.
            s_start = 1 if n in (0, 1) else 0
            for idx, lam in enumerate(n_roots):
                roots.append((n, s_start + idx, lam))

        n += 1

    return roots


def compute_kirchhoff_radial_profile(
    n: int,
    lam: float,
    nu: float,
    radial_grid: np.ndarray,
) -> np.ndarray:
    """Compute mass-normalized radial mode shape W_{n,s}(xi) on xi in [0, 1].

    Normalized such that integral_0^1 W(xi)^2 * xi dxi = 1/2 (unit disk RMS = 1).
    Uses exponentially scaled modified Bessel function to avoid overflow.
    """
    one_minus_nu = 1.0 - nu
    lam2 = lam * lam
    j_n = float(jv(n, lam))
    j_np1 = float(jv(n + 1, lam))
    ie_n = float(ive(n, lam))
    ie_np1 = float(ive(n + 1, lam))

    m_j = (one_minus_nu * n * (n - 1) - lam2) * j_n + (one_minus_nu * lam) * j_np1
    m_i = (one_minus_nu * n * (n - 1) + lam2) * ie_n - (one_minus_nu * lam) * ie_np1

    # C_tilde = C * exp(lam) = -m_j / m_i (with A = 1)
    if abs(m_i) > 1e-14:
        c_tilde = -m_j / m_i
    else:
        # Fallback to V_r row if M_r row happens to be near-singular
        n2 = float(n * n)
        v_j = (one_minus_nu * n2 * (1 - n) - n * lam2) * j_n + (
            lam2 + one_minus_nu * n2
        ) * lam * j_np1
        v_i = (one_minus_nu * n2 * (1 - n) + n * lam2) * ie_n + (
            lam2 - one_minus_nu * n2
        ) * lam * ie_np1
        c_tilde = -v_j / v_i if abs(v_i) > 1e-14 else 0.0

    arg = lam * radial_grid
    # C * I_n(lam * xi) = c_tilde * exp(-lam * (1 - xi)) * ive(n, lam * xi)
    decay_factor = np.exp(-lam * (1.0 - radial_grid))
    w = jv(n, arg) + c_tilde * decay_factor * ive(n, arg)

    # Normalize so integral_0^1 w(xi)^2 * xi dxi = 0.5 (area average = 1.0)
    norm_sq = float(np.trapezoid((w * w) * radial_grid, radial_grid))
    if norm_sq > 1e-20:
        w = w / math.sqrt(2.0 * norm_sq)
    # Canonical sign convention: positive at outer edge xi = 1
    if w[-1] < 0.0:
        w = -w
    return w


# ---------------------------------------------------------------------------
# Shared damping and radiation helpers
# ---------------------------------------------------------------------------


def _compute_damping(
    freqs_hz: np.ndarray,
    config: CymbalConfig,
    rng: np.random.Generator,
    extra_damping: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    dp = config.damping
    sigma = dp.base_decay_rate + dp.freq_decay_slope * np.power(
        freqs_hz / dp.ref_freq_hz, dp.freq_decay_exponent
    )
    if extra_damping is not None:
        sigma = sigma + extra_damping

    if dp.mode_decay_variation > 0.0:
        # Deterministic zero-mean log-normal spread bounded safely
        spread = rng.normal(0.0, dp.mode_decay_variation, size=freqs_hz.shape[0])
        spread = np.clip(spread, -0.8, 0.8)
        sigma = sigma * np.exp(spread)

    # Guarantee strictly underdamped: sigma < 0.25 * omega_0
    omega_0 = 2.0 * math.pi * freqs_hz
    sigma = np.minimum(sigma, 0.25 * omega_0)
    sigma = np.maximum(sigma, 0.05)

    t60 = LN_1000 / sigma
    return sigma, t60


def _compute_radiation_weights(
    freqs_hz: np.ndarray,
    config: CymbalConfig,
    coincidence_freq_hz: float,
) -> np.ndarray:
    rp = config.radiation
    ratio = freqs_hz / coincidence_freq_hz
    # Smooth transition from low_freq_floor below f_c to ~1.0 at/above f_c
    eff = rp.low_freq_floor + (1.0 - rp.low_freq_floor) * (
        np.power(ratio, rp.rolloff_exponent)
        / (1.0 + np.power(ratio, rp.rolloff_exponent))
    )
    # Unbaffled finite-disk acoustic short-circuiting suppresses sub-180 Hz radiation
    # (critical for flat Kirchhoff plates whose gravest (2,0) mode lies well below 100 Hz)
    dipole_hp = np.power(freqs_hz / 180.0, 2.0) / (1.0 + np.power(freqs_hz / 180.0, 2.0))
    # Gentle high-frequency rolloff (air absorption / finite contact area)
    hf_rolloff = 1.0 / np.sqrt(1.0 + np.power(freqs_hz / rp.high_freq_rolloff_hz, 4.0))
    return eff * dipole_hp * hf_rolloff


def _select_mode_indices(
    total_available: int,
    requested: int,
    strategy: str,
) -> np.ndarray:
    if requested >= total_available:
        return np.arange(total_available, dtype=np.int64)
    if strategy == "lowest":
        return np.arange(requested, dtype=np.int64)
    # "full_band_subsample": preserve the lowest fundamental modes, then uniformly
    # subsample across the remaining sorted physical spectrum so mode-count comparisons
    # isolate modal density rather than artificially low-passing the cymbal.
    n_keep_low = min(8, requested // 4)
    low_idx = np.arange(n_keep_low, dtype=np.int64)
    remaining_needed = requested - n_keep_low
    hi_idx = np.round(
        np.linspace(n_keep_low, total_available - 1, remaining_needed)
    ).astype(np.int64)
    hi_idx = np.unique(hi_idx)
    # If rounding created duplicates (rare), fill deterministically
    combined = np.concatenate([low_idx, hi_idx])
    if combined.shape[0] < requested:
        missing = np.setdiff1d(np.arange(total_available, dtype=np.int64), combined)
        combined = np.sort(np.concatenate([combined, missing[: requested - combined.shape[0]]]))
    return combined[:requested]


# ---------------------------------------------------------------------------
# Public generators
# ---------------------------------------------------------------------------


def generate_kirchhoff_plate_modes(config: CymbalConfig) -> ModalBank:
    """Generate Model B: physically derived free circular Kirchhoff-Love plate modes."""
    assert config.plate_physical is not None
    assert config.plate_empirical is not None
    phys = config.plate_physical
    emp = config.plate_empirical
    syn = config.synthesis

    rng = np.random.default_rng(syn.seed)
    a = phys.radius_m
    D = phys.flexural_rigidity
    rho_h = phys.areal_density
    # f_{n,s} = kappa * lambda_{n,s}^2
    kappa = (1.0 / (2.0 * math.pi * a * a)) * math.sqrt(D / rho_h)

    f_max = syn.max_mode_freq_hz
    # Account for small asymmetry split so no split mode exceeds f_max
    f_solve_max = f_max / (1.0 + emp.asymmetry_split_ratio + 1e-4)
    lambda_max = math.sqrt(f_solve_max / kappa)

    raw_roots = solve_kirchhoff_free_plate_eigenvalues(
        nu=phys.poissons_ratio,
        lambda_max=lambda_max,
    )

    radial_grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)

    # Expand roots into physical modes (n=0 -> 1 mode; n>=1 -> cos/sin degenerate pair)
    records: list[tuple[float, int, int, int, float]] = []
    for n, s, lam in raw_roots:
        f_base = kappa * (lam * lam)
        if n == 0:
            records.append((f_base, n, s, 0, lam))
        else:
            if emp.asymmetry_split_ratio > 0.0:
                delta = emp.asymmetry_split_ratio * rng.uniform(0.3, 1.0)
                f_cos = f_base * (1.0 - delta)
                f_sin = f_base * (1.0 + delta)
            else:
                f_cos = f_base
                f_sin = f_base
            records.append((f_cos, n, s, 1, lam))
            records.append((f_sin, n, s, -1, lam))

    # Filter strictly below f_max and sort by frequency
    records = [rec for rec in records if 10.0 < rec[0] < f_max]
    records.sort(key=lambda r: r[0])

    total_physical = len(records)
    if total_physical == 0:
        raise RuntimeError(
            f"No Kirchhoff plate modes found below {f_max:.1f} Hz for given plate parameters."
        )

    selected_idx = _select_mode_indices(total_physical, syn.mode_count, syn.mode_selection)
    selected = [records[int(i)] for i in selected_idx]
    M = len(selected)

    freqs = np.array([r[0] for r in selected], dtype=np.float64)
    nodal_n = np.array([r[1] for r in selected], dtype=np.int32)
    nodal_s = np.array([r[2] for r in selected], dtype=np.int32)
    parity = np.array([r[3] for r in selected], dtype=np.int32)
    lambdas = np.array([r[4] for r in selected], dtype=np.float64)

    # Cache radial profile per unique (n, lam) so cos/sin pairs share computation
    profile_cache: dict[tuple[int, float], np.ndarray] = {}
    profiles = np.empty((M, radial_grid.shape[0]), dtype=np.float64)
    for idx in range(M):
        key = (int(nodal_n[idx]), float(lambdas[idx]))
        if key not in profile_cache:
            profile_cache[key] = compute_kirchhoff_radial_profile(
                key[0], key[1], phys.poissons_ratio, radial_grid
            )
        profiles[idx] = profile_cache[key]

    # Extra damping for modes with non-zero center displacement (stand felt contact at r=0)
    center_disp_sq = profiles[:, 0] ** 2
    extra_damping = emp.mount_center_damping * center_disp_sq

    decay_rates, t60 = _compute_damping(freqs, config, rng, extra_damping=extra_damping)
    f_c = phys.coincidence_freq_hz
    rad_weights = _compute_radiation_weights(freqs, config, coincidence_freq_hz=f_c)

    # Normalize overall modal excitation gain by 1 / sqrt(M) and physical plate mass
    # so changing mode count preserves comparable loudness without clipping.
    # Physical modal mass M_plate = rho * h * pi * a^2; we normalize relative to a 2.0 kg reference.
    mass_scale = 2.0 / phys.mass_kg
    excitation_gains = np.full(M, mass_scale / math.sqrt(M), dtype=np.float64)
    initial_phases = np.zeros(M, dtype=np.float64)

    metadata = {
        "model_type": "kirchhoff_plate",
        "requested_mode_count": syn.mode_count,
        "actual_mode_count": M,
        "total_physical_modes_below_fmax": total_physical,
        "f_max_hz": f_max,
        "fundamental_freq_hz": float(freqs[0]),
        "highest_freq_hz": float(freqs[-1]),
        "flexural_rigidity_nm": D,
        "plate_mass_kg": phys.mass_kg,
        "coincidence_freq_hz": f_c,
        "max_nodal_diameter": int(np.max(nodal_n)),
        "max_nodal_circle": int(np.max(nodal_s)),
        "mode_selection": syn.mode_selection,
    }

    return ModalBank(
        frequencies_hz=freqs,
        decay_rates=decay_rates,
        t60_seconds=t60,
        excitation_gains=excitation_gains,
        initial_phases=initial_phases,
        radiation_weights=rad_weights,
        nodal_diameters=nodal_n,
        nodal_circles=nodal_s,
        angular_parity=parity,
        radial_grid=radial_grid,
        radial_profiles=profiles,
        model_type="kirchhoff_plate",
        metadata=metadata,
    )


def generate_empirical_modes(config: CymbalConfig) -> ModalBank:
    """Generate Model A: empirical inharmonic modal baseline (non-PDE).

    Clearly distinguished from physical plate eigenmodes: frequencies are drawn from
    a deterministic quasi-uniform density law with inharmonic dispersion, and spatial
    radial responses are smooth empirical basis functions keyed to pseudo-indices (n, s).
    """
    assert config.empirical_modal is not None
    emp = config.empirical_modal
    syn = config.synthesis
    rng = np.random.default_rng(syn.seed)

    M = syn.mode_count
    f_min = emp.min_freq_hz
    f_max = min(emp.max_freq_hz, syn.max_mode_freq_hz)
    if f_max <= f_min:
        raise ValueError(f"Effective f_max ({f_max}) <= min_freq_hz ({f_min})")

    # Quasi-uniform spacing in u in [0, 1], warped by density_exponent, with jitter
    u_base = (np.arange(M, dtype=np.float64) + 0.5) / M
    step = 1.0 / M
    jitter = rng.uniform(-0.5 * emp.jitter_ratio, 0.5 * emp.jitter_ratio, size=M) * step
    u = np.clip(u_base + jitter, 1e-6, 1.0 - 1e-6)
    freqs = f_min + (f_max - f_min) * np.power(u, emp.density_exponent)
    freqs = np.sort(freqs)

    # Assign deterministic pseudo-modal indices (n, s) and empirical radial shapes
    # so Bell/Bow/Edge strike positioning produces consistent spatial selectivity.
    radial_grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    norm_f = (freqs - f_min) / max(f_max - f_min, 1.0)
    # Higher modes can support higher effective angular order n
    max_n_per_mode = np.maximum(2, np.round(2.0 + 18.0 * np.sqrt(norm_f)).astype(np.int32))
    nodal_n = np.array([int(rng.integers(0, int(mn) + 1)) for mn in max_n_per_mode], dtype=np.int32)
    nodal_s = np.maximum(0, np.round(1.0 + 8.0 * np.sqrt(norm_f) - 0.35 * nodal_n).astype(np.int32))
    parity = np.where(nodal_n == 0, 0, np.where((np.arange(M) % 2) == 0, 1, -1)).astype(np.int32)

    profiles = np.empty((M, radial_grid.shape[0]), dtype=np.float64)
    for k in range(M):
        n_k = int(nodal_n[k])
        s_k = int(nodal_s[k])
        # Empirical radial envelope: r^n concentrates higher-n modes toward the edge,
        # while cosine oscillations provide s_k radial nodes across the bow.
        envelope = np.power(np.maximum(radial_grid, 1e-4), 0.7 * min(n_k, 10))
        wave = np.cos((s_k + 0.35) * math.pi * radial_grid)
        w = envelope * wave
        norm_sq = float(np.trapezoid((w * w) * radial_grid, radial_grid))
        if norm_sq > 1e-20:
            w = w / math.sqrt(2.0 * norm_sq)
        profiles[k] = w

    decay_rates, t60 = _compute_damping(freqs, config, rng)
    assert config.radiation.coincidence_ref_hz is not None
    rad_weights = _compute_radiation_weights(
        freqs, config, coincidence_freq_hz=config.radiation.coincidence_ref_hz
    )
    excitation_gains = np.full(M, 1.0 / math.sqrt(M), dtype=np.float64)
    initial_phases = np.zeros(M, dtype=np.float64)

    metadata = {
        "model_type": "empirical_inharmonic",
        "requested_mode_count": M,
        "actual_mode_count": M,
        "f_max_hz": f_max,
        "fundamental_freq_hz": float(freqs[0]),
        "highest_freq_hz": float(freqs[-1]),
        "coincidence_ref_hz": config.radiation.coincidence_ref_hz,
    }

    return ModalBank(
        frequencies_hz=freqs,
        decay_rates=decay_rates,
        t60_seconds=t60,
        excitation_gains=excitation_gains,
        initial_phases=initial_phases,
        radiation_weights=rad_weights,
        nodal_diameters=nodal_n,
        nodal_circles=nodal_s,
        angular_parity=parity,
        radial_grid=radial_grid,
        radial_profiles=profiles,
        model_type="empirical_inharmonic",
        metadata=metadata,
    )


def generate_modes(config: CymbalConfig) -> ModalBank:
    """Dispatch to Model A or Model B based on config.synthesis.model_type."""
    if config.synthesis.model_type == "kirchhoff_plate":
        return generate_kirchhoff_plate_modes(config)
    if config.synthesis.model_type == "empirical_inharmonic":
        return generate_empirical_modes(config)
    raise ValueError(f"Unknown model_type: {config.synthesis.model_type}")
