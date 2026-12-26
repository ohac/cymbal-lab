"""CY2 Mode Selection, Damping Variants, and Shell-to-ModalBank Pipeline.

Keeps CY1's original functions untouched while providing:
1. Four comparable mode selection strategies on a shared deterministic physical pool:
   - A ("cy1_uniform"): CY1's original uniform index subsampling
   - B ("contribution_priority"): Rank all physical modes by physical excitation x radiation contribution
   - C ("band_stratified_contribution"): Preserve frequency-band density while prioritizing highest-contribution modes per band
   - D ("nested_pair_preserving"): Strict nested mode sets (32 subset 128 subset 512 subset 2048)
     preserving degenerate (cos, sin) pairs and identical per-mode T60/split parameters!
2. Independent damping experiments for Bow tail investigation:
   - "cy1_baseline": CY1 original frequency-dependent damping with 0.22 log-normal spread
   - "freq_tuned": Adjusted frequency-dependent damping (reduces low-frequency boom & outlier spread)
   - "mode_shape_strain": Physically inspired bending-vs-membrane + spatial strain damping
   - "mount_energy": Physically motivated center-mount energy concentration damping
   - "band_distribution": Tighter within-band decay distribution eliminating isolated long-tailed outliers
3. Bridge from ShellEigenResult (shell_fem.py) -> ModalBank (usable directly by CY1 ModalResonatorBank!).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Literal, Optional

import numpy as np

from .config import CymbalConfig
from .modes import LN_1000, ModalBank, _compute_radiation_weights, generate_kirchhoff_plate_modes
from .radiation import AcousticRadiationConfig, apply_radiation_model
from .shell_fem import ShellEigenResult, ShellGeometryParams, solve_axisymmetric_shell_eigenmodes
from .strike import POSITION_PRESETS, StrikeEvent, generate_strike_force


SelectionStrategyCY2 = Literal[
    "cy1_uniform",
    "contribution_priority",
    "band_stratified_contribution",
    "nested_pair_preserving",
]
DampingVariantCY2 = Literal[
    "cy1_baseline",
    "freq_tuned",
    "mode_shape_strain",
    "mount_energy",
    "band_distribution",
]


def _deterministic_unit_normal(seed: int, n: int, s: int, parity: int) -> float:
    """Mode-keyed deterministic standard normal draw invariant to mode-count selection."""
    key = f"{seed}:{n}:{s}:{parity}".encode("ascii")
    digest = hashlib.blake2b(key, digest_size=16).digest()
    u1 = (int.from_bytes(digest[:8], "little") + 1) / (float(1 << 64) + 1.0)
    u2 = int.from_bytes(digest[8:], "little") / float(1 << 64)
    # Box-Muller transform
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _deterministic_unit_uniform(seed: int, n: int, s: int, tag: int = 0) -> float:
    key = f"{seed}:{n}:{s}:{tag}".encode("ascii")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") / float(1 << 64)


@dataclass
class CY2DampingConfig:
    """Explicit damping experiment configuration (physical vs empirical labeled)."""

    variant: DampingVariantCY2 = "cy1_baseline"
    base_decay_rate: float = 0.85
    freq_decay_slope: float = 0.52
    freq_decay_exponent: float = 0.90
    ref_freq_hz: float = 1000.0
    mode_decay_variation: float = 0.22
    # Additional physically-motivated damping coefficients (active only for corresponding variants)
    low_freq_mount_boost: float = 0.0  # extra damping on low-freq global modes coupled to stand
    mount_energy_coeff: float = 0.0  # sigma_mount = coeff * mount_energy_fraction
    bending_strain_coeff: float = 0.0  # extra damping proportional to nodal order / curvature strain
    max_variation_sigma: float = 0.80  # clamp on log-normal spread


def compute_cy2_damping(
    freqs_hz: np.ndarray,
    nodal_n: np.ndarray,
    nodal_s: np.ndarray,
    parity: np.ndarray,
    radial_profiles: np.ndarray,
    radial_grid: np.ndarray,
    seed: int,
    dcfg: CY2DampingConfig,
    mount_energy_fraction: Optional[np.ndarray] = None,
    bending_energy_fraction: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute modal decay rates sigma_k and T60_k with mode-keyed deterministic variation."""
    M = freqs_hz.shape[0]
    sigma = dcfg.base_decay_rate + dcfg.freq_decay_slope * np.power(
        freqs_hz / dcfg.ref_freq_hz, dcfg.freq_decay_exponent
    )

    # Estimate center-mount energy concentration if not provided by FEM
    if mount_energy_fraction is None:
        collar_mask = radial_grid <= 0.12
        if np.any(collar_mask):
            r_sub = radial_grid[collar_mask]
            w_sub = radial_profiles[:, collar_mask]
            collar_int = np.trapezoid((w_sub * w_sub) * r_sub[None, :], r_sub, axis=1)
            tot_int = np.maximum(
                np.trapezoid((radial_profiles**2) * radial_grid[None, :], radial_grid, axis=1),
                1e-20,
            )
            mount_energy_fraction = collar_int / tot_int
        else:
            mount_energy_fraction = np.zeros(M, dtype=np.float64)

    if dcfg.variant == "freq_tuned":
        # Empirical: damp low-frequency sub-500 Hz modes faster so they don't dominate late tail,
        # and keep high-mid shimmer decaying smoothly.
        low_boost = dcfg.low_freq_mount_boost * (1.0 / (1.0 + (freqs_hz / 450.0) ** 2))
        sigma = sigma + low_boost
    elif dcfg.variant == "mode_shape_strain":
        # Physically motivated: flexural thermoelastic/internal strain scales with curvature;
        # modes with higher radial/circumferential bending strain experience higher internal loss,
        # while pure low-order edge flapping loses extra energy to air viscosity/mount.
        bend_w = (
            bending_energy_fraction
            if bending_energy_fraction is not None
            else np.ones(M, dtype=np.float64)
        )
        # Edge-concentrated displacement ratio proxy for aerodynamic viscous drag
        edge_amp = np.abs(radial_profiles[:, -1])
        sigma = (
            sigma * (0.85 + 0.30 * bend_w)
            + dcfg.bending_strain_coeff * (0.3 * edge_amp + 0.02 * nodal_s)
        )
    elif dcfg.variant == "mount_energy":
        # Physically motivated: energy dissipated in felt/stand mount is proportional to
        # the fraction of modal kinetic energy concentrated near the center hole/collar
        # plus low-frequency rigid-coupled mount loss.
        low_stand = dcfg.low_freq_mount_boost * (1.0 / (1.0 + (freqs_hz / 380.0) ** 2))
        sigma = sigma + dcfg.mount_energy_coeff * mount_energy_fraction + low_stand
    elif dcfg.variant == "band_distribution":
        # Tight, bounded within-band T60 distribution + gentle low-freq balance to prevent
        # a single lucky outlier mode from surviving 5+ seconds longer than its neighbors!
        low_boost = dcfg.low_freq_mount_boost * (1.0 / (1.0 + (freqs_hz / 420.0) ** 2))
        sigma = sigma + low_boost

    # Apply mode-keyed deterministic variation (identical for same (n,s,parity) regardless of M!)
    if dcfg.mode_decay_variation > 0.0:
        z_draws = np.array(
            [
                _deterministic_unit_normal(seed + 313, int(n), int(s), int(p))
                for n, s, p in zip(nodal_n, nodal_s, parity)
            ],
            dtype=np.float64,
        )
        spread = np.clip(
            z_draws * dcfg.mode_decay_variation,
            -dcfg.max_variation_sigma,
            dcfg.max_variation_sigma,
        )
        sigma = sigma * np.exp(spread)

    omega_0 = 2.0 * math.pi * freqs_hz
    sigma = np.minimum(sigma, 0.25 * omega_0)
    sigma = np.maximum(sigma, 0.08)
    t60 = LN_1000 / sigma
    return sigma, t60


def build_full_physical_plate_pool(
    plate_cfg: CymbalConfig,
    dcfg: Optional[CY2DampingConfig] = None,
    rad_cfg: Optional[AcousticRadiationConfig] = None,
) -> ModalBank:
    """Build the COMPLETE physical Kirchhoff-Love plate pool (all modes < f_max)
    with mode-keyed deterministic asymmetry split and damping so sub-selections are consistent.
    """
    import copy

    full_cfg = copy.deepcopy(plate_cfg)
    full_cfg.synthesis.mode_count = 100000  # grab ALL physical modes below f_max
    full_cfg.synthesis.mode_selection = "lowest"
    bank = generate_kirchhoff_plate_modes(full_cfg)

    # Replace damping with mode-keyed deterministic damping if requested
    if dcfg is not None:
        sigma, t60 = compute_cy2_damping(
            bank.frequencies_hz,
            bank.nodal_diameters,
            bank.nodal_circles,
            bank.angular_parity,
            bank.radial_profiles,
            bank.radial_grid,
            plate_cfg.synthesis.seed,
            dcfg,
        )
        bank = replace(bank, decay_rates=sigma, t60_seconds=t60)

    if rad_cfg is not None and rad_cfg.model != "cy1_empirical":
        assert plate_cfg.plate_physical is not None
        rad_cfg_local = replace(rad_cfg, outer_radius_m=plate_cfg.plate_physical.radius_m)
        bank, _ = apply_radiation_model(bank, rad_cfg_local)

    return bank


def build_shell_modal_bank(
    shell_res: ShellEigenResult,
    geom: ShellGeometryParams,
    sample_rate: int = 48000,
    seed: int = 42,
    asymmetry_split_ratio: float = 0.0025,
    dcfg: Optional[CY2DampingConfig] = None,
    rad_cfg: Optional[AcousticRadiationConfig] = None,
) -> ModalBank:
    """Convert a ShellEigenResult (unique (n, s) modes) into a full ModalBank (with cos/sin pairs)."""
    f_max = 0.45 * sample_rate
    records: list[tuple[float, int, int, int, int]] = []
    # Expand n=0 -> 1 mode, n>=1 -> cos (+1) and sin (-1) pair with deterministic split
    for idx in range(shell_res.frequencies_hz.shape[0]):
        f_base = float(shell_res.frequencies_hz[idx])
        n = int(shell_res.nodal_diameters[idx])
        s_ord = int(shell_res.nodal_circles[idx])
        if n == 0:
            if 10.0 < f_base < f_max:
                records.append((f_base, n, s_ord, 0, idx))
        else:
            if asymmetry_split_ratio > 0.0:
                u = _deterministic_unit_uniform(seed + 77, n, s_ord)
                delta = asymmetry_split_ratio * (0.3 + 0.7 * u)
                f_cos = f_base * (1.0 - delta)
                f_sin = f_base * (1.0 + delta)
            else:
                f_cos = f_base
                f_sin = f_base
            if 10.0 < f_cos < f_max:
                records.append((f_cos, n, s_ord, 1, idx))
            if 10.0 < f_sin < f_max:
                records.append((f_sin, n, s_ord, -1, idx))

    records.sort(key=lambda r: r[0])
    M = len(records)
    if M == 0:
        raise RuntimeError("No shell eigenmodes available below f_max.")

    freqs = np.array([r[0] for r in records], dtype=np.float64)
    nodal_n = np.array([r[1] for r in records], dtype=np.int32)
    nodal_s = np.array([r[2] for r in records], dtype=np.int32)
    parity = np.array([r[3] for r in records], dtype=np.int32)
    src_idx = np.array([r[4] for r in records], dtype=np.int64)

    profiles = shell_res.normal_shapes[src_idx]
    mount_frac = shell_res.mount_energy_fraction[src_idx]
    bend_frac = shell_res.bending_energy_fraction[src_idx]

    # Map normalized radial grid [r_in/r_out .. 1.0] onto full [0.0 .. 1.0] grid for ModalBank
    # (zero inside the center hole r < r_in)
    r_norm_src = shell_res.radial_grid_norm
    radial_grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    profiles_full = np.zeros((M, 256), dtype=np.float64)
    for k in range(M):
        profiles_full[k] = np.interp(
            radial_grid, r_norm_src, profiles[k], left=0.0, right=profiles[k, -1]
        )

    dcfg_eff = dcfg if dcfg is not None else CY2DampingConfig(variant="cy1_baseline")
    sigma, t60 = compute_cy2_damping(
        freqs,
        nodal_n,
        nodal_s,
        parity,
        profiles_full,
        radial_grid,
        seed,
        dcfg_eff,
        mount_energy_fraction=mount_frac,
        bending_energy_fraction=bend_frac,
    )

    # Default empirical radiation weights (replaced below if spatial radiation model selected)
    dummy_cfg = CymbalConfig()
    f_c = float(shell_res.metadata.get("coincidence_freq_approx_hz", 15000.0))
    rad_weights = _compute_radiation_weights(freqs, dummy_cfg, coincidence_freq_hz=f_c)

    mass_scale = 2.0 / shell_res.meridian.mass_kg
    excitation_gains = np.full(M, mass_scale / math.sqrt(M), dtype=np.float64)
    initial_phases = np.zeros(M, dtype=np.float64)

    meta = dict(shell_res.metadata)
    meta.update(
        {
            "model_type": f"shell_fem_{geom.profile_type}",
            "total_physical_modes_below_fmax": M,
            "actual_mode_count": M,
            "damping_variant": dcfg_eff.variant,
            "radiation_model": "cy1_empirical",
        }
    )

    bank = ModalBank(
        frequencies_hz=freqs,
        decay_rates=sigma,
        t60_seconds=t60,
        excitation_gains=excitation_gains,
        initial_phases=initial_phases,
        radiation_weights=rad_weights,
        nodal_diameters=nodal_n,
        nodal_circles=nodal_s,
        angular_parity=parity,
        radial_grid=radial_grid,
        radial_profiles=profiles_full,
        model_type=f"shell_fem_{geom.profile_type}",
        metadata=meta,
    )

    if rad_cfg is not None and rad_cfg.model != "cy1_empirical":
        # Compute spatial Rayleigh integral directly on the true shell meridian (r(s), z(s), ds/dr)!
        mer = shell_res.meridian
        dr = mer.r[1] - mer.r[0]
        ds_dr = np.sqrt(1.0 + np.gradient(mer.z, dr, edge_order=2) ** 2)
        temp_bank = replace(bank, radial_grid=r_norm_src, radial_profiles=profiles)
        rad_cfg_local = replace(rad_cfg, outer_radius_m=geom.r_out)
        updated, _ = apply_radiation_model(
            temp_bank, rad_cfg_local, r_m=mer.r, z_m=mer.z, ds_dr=ds_dr
        )
        bank = replace(
            bank,
            radiation_weights=updated.radiation_weights,
            metadata=updated.metadata,
        )

    return bank


# ---------------------------------------------------------------------------
# Mode Selection Strategies A, B, C, D with Energy-Preserving Weight Correction
# ---------------------------------------------------------------------------


def _compute_mode_contributions(
    full_bank: ModalBank,
    sample_rate: int = 48000,
    contact_time_ms_base: float = 0.18,
) -> np.ndarray:
    """Compute strike-zone-averaged physical radiated acoustic energy contribution per mode.

    Averages |phi_k(r, theta)|^2 over Bell, Bow, Edge and multiple angles so degenerate
    (cos, sin) pairs receive symmetric contribution scores, weighted by radiation_weight^2,
    strike force pulse spectrum |H(f)|^2, and modal decay integration 1 / (2*sigma_k).
    """
    ev_ref = StrikeEvent.at_zone("bow", velocity=0.68, stick_hardness=0.68)
    pulse = generate_strike_force(ev_ref, sample_rate, contact_time_ms_base)
    dt = 1.0 / sample_rate
    t = np.arange(pulse.shape[0], dtype=np.float64) * dt
    phase = -2.0 * math.pi * full_bank.frequencies_hz[:, None] * t[None, :]
    pulse_mag = np.abs(np.sum((pulse * dt)[None, :] * np.exp(1j * phase), axis=1))

    # Zone + angle averaged spatial response RMS^2 (ensures cos and sin pairs get equal score!)
    spatial_sq = np.zeros(full_bank.num_modes, dtype=np.float64)
    angles = (0.0, 0.37, 0.89, 1.41)
    zones = (POSITION_PRESETS["bell"], POSITION_PRESETS["bow"], POSITION_PRESETS["edge"])
    for r_z in zones:
        for ang in angles:
            sr_vec = full_bank.spatial_response(r_z, ang)
            spatial_sq += sr_vec * sr_vec
    spatial_sq /= len(zones) * len(angles)

    # Integrated radiated energy score: spatial_sq * R_k^2 * |H(f_k)|^2 / (2 * sigma_k)
    return (
        spatial_sq
        * (full_bank.radiation_weights**2)
        * (pulse_mag**2)
        / np.maximum(2.0 * full_bank.decay_rates, 0.1)
    )


def _group_into_physical_units(full_bank: ModalBank) -> list[list[int]]:
    """Group indices into intact physical units: [idx] for n=0, [idx_cos, idx_sin] for n>=1."""
    ns_map: dict[tuple[int, int], list[int]] = {}
    for idx in range(full_bank.num_modes):
        key = (int(full_bank.nodal_diameters[idx]), int(full_bank.nodal_circles[idx]))
        ns_map.setdefault(key, []).append(idx)
    # Sort units by mean frequency
    units = list(ns_map.values())
    units.sort(key=lambda idxs: float(np.mean(full_bank.frequencies_hz[idxs])))
    return units


def select_modes_cy2(
    full_bank: ModalBank,
    target_mode_count: int,
    strategy: SelectionStrategyCY2,
    sample_rate: int = 48000,
    contact_time_ms_base: float = 0.18,
    energy_preserve_correction: bool = True,
) -> ModalBank:
    """Select `target_mode_count` modes from `full_bank` using Strategy A, B, C, or D.

    Weight correction (when energy_preserve_correction=True):
    In a full physical pool of N_full modes, each mode has physical excitation gain g_full
    (scaled by 1/sqrt(N_full)). When selecting a subset S of M modes:
    - If we scaled uniformly by 1/sqrt(M), high-energy selected modes would be over-boosted
      while unselected low-energy modes are dropped.
    - Instead, per frequency band b, we compute the total full-pool radiated energy E_full(b)
      and selected-subset energy E_sel(b), and apply a bounded band energy-conservation factor:
        w_corr(b) = clip(sqrt(E_full(b) / E_sel(b)), 0.5, 2.5)
      (applied to excitation_gains relative to the full pool's physical gain!).
      This ensures total radiated energy per frequency band remains physically consistent
      across 32, 128, 512, and 2048 modes!
    """
    N_full = full_bank.num_modes
    M_req = min(target_mode_count, N_full)
    contrib = _compute_mode_contributions(full_bank, sample_rate, contact_time_ms_base)

    if M_req >= N_full:
        selected_idx = np.arange(N_full, dtype=np.int64)
    elif strategy == "cy1_uniform":
        # Strategy A: CY1's original uniform subsampling (keep lowest 8, subsample rest)
        n_keep_low = min(8, M_req // 4)
        low_idx = np.arange(n_keep_low, dtype=np.int64)
        hi_idx = np.unique(
            np.round(np.linspace(n_keep_low, N_full - 1, M_req - n_keep_low)).astype(np.int64)
        )
        selected_idx = np.concatenate([low_idx, hi_idx])
        if selected_idx.shape[0] < M_req:
            missing = np.setdiff1d(np.arange(N_full, dtype=np.int64), selected_idx)
            selected_idx = np.sort(
                np.concatenate([selected_idx, missing[: M_req - selected_idx.shape[0]]])
            )
        selected_idx = selected_idx[:M_req]
    elif strategy == "contribution_priority":
        # Strategy B: Pure top-M by physical excitation x radiation contribution (keeping pairs intact!)
        units = _group_into_physical_units(full_bank)
        unit_scores = [float(np.sum(contrib[u])) for u in units]
        order = np.argsort(unit_scores)[::-1]
        chosen: list[int] = []
        for u_i in order:
            u = units[int(u_i)]
            if len(chosen) + len(u) <= M_req:
                chosen.extend(u)
            if len(chosen) >= M_req:
                break
        selected_idx = np.sort(np.array(chosen, dtype=np.int64))
    elif strategy == "band_stratified_contribution":
        # Strategy C: Preserve logarithmic/perceptual frequency-band representation while
        # picking the highest-contribution intact physical pairs within each band!
        units = _group_into_physical_units(full_bank)
        unit_freqs = np.array([float(np.mean(full_bank.frequencies_hz[u])) for u in units])
        unit_scores = np.array([float(np.sum(contrib[u])) for u in units])

        # 12 log-spaced perceptual bands from 100 Hz to f_max
        f_lo = max(float(np.min(full_bank.frequencies_hz)), 80.0)
        f_hi = float(np.max(full_bank.frequencies_hz)) + 1.0
        band_edges = np.geomspace(f_lo, f_hi, 13)

        # Allocate mode quota proportional to sqrt(band_unit_count * band_energy_share)
        # so both low/mid structure and high shimmer wash stay well-represented.
        band_units: list[list[int]] = []
        band_weights = np.zeros(12, dtype=np.float64)
        for b_i in range(12):
            in_b = [
                u_i
                for u_i in range(len(units))
                if band_edges[b_i] <= unit_freqs[u_i] < band_edges[b_i + 1]
            ]
            band_units.append(in_b)
            if in_b:
                e_b = float(np.sum(unit_scores[in_b]))
                band_weights[b_i] = math.sqrt(len(in_b)) * (e_b**0.25)

        w_sum = float(np.sum(band_weights))
        chosen = []
        chosen_set: set[int] = set()
        if w_sum > 0.0:
            for b_i, in_b in enumerate(band_units):
                if not in_b:
                    continue
                quota = max(2, int(round(M_req * band_weights[b_i] / w_sum)))
                # Sort units in this band by contribution descending
                ranked = sorted(in_b, key=lambda ui: unit_scores[ui], reverse=True)
                added = 0
                for ui in ranked:
                    u = units[ui]
                    if added + len(u) <= quota and len(chosen) + len(u) <= M_req:
                        chosen.extend(u)
                        chosen_set.add(ui)
                        added += len(u)
        # Fill any remaining budget globally by highest contribution among unselected units
        rem_units = [ui for ui in range(len(units)) if ui not in chosen_set]
        rem_units.sort(key=lambda ui: unit_scores[ui], reverse=True)
        for ui in rem_units:
            u = units[ui]
            if len(chosen) + len(u) <= M_req:
                chosen.extend(u)
            if len(chosen) >= M_req:
                break
        selected_idx = np.sort(np.array(chosen, dtype=np.int64))
    elif strategy == "nested_pair_preserving":
        # Strategy D: Strict Nested Mode Set (M=32 subset M=128 subset M=512 subset M=2048)!
        # Uses a SINGLE fixed global ranking of intact physical (cos, sin) pairs across the full
        # pool combining perceptual log-band stratification (first pass interleaved across bands
        # so even small prefixes span the full spectrum!) and contribution ranking within each band.
        # Taking prefix [:M] guarantees strict nesting M1 < M2 => S(M1) subset S(M2) with
        # ZERO change to any existing mode's frequency, T60, or pair partner!
        units = _group_into_physical_units(full_bank)
        unit_freqs = np.array([float(np.mean(full_bank.frequencies_hz[u])) for u in units])
        unit_scores = np.array([float(np.sum(contrib[u])) for u in units])

        # 8 perceptual bands covering low to air
        band_edges = np.array([0.0, 400.0, 900.0, 1800.0, 3200.0, 5500.0, 9000.0, 14000.0, 25000.0])
        queues: list[list[int]] = []
        for b_i in range(len(band_edges) - 1):
            in_b = [
                ui
                for ui in range(len(units))
                if band_edges[b_i] <= unit_freqs[ui] < band_edges[b_i + 1]
            ]
            in_b.sort(key=lambda ui: unit_scores[ui], reverse=True)
            queues.append(in_b)

        # Round-robin weighted interleave across bands (more weight on Mid/High-Mid/Air for ride shimmer)
        band_round_weights = [1, 1, 2, 3, 4, 3, 2, 1]
        global_unit_order: list[int] = []
        cursors = [0] * len(queues)
        while True:
            progressed = False
            for b_i, q in enumerate(queues):
                take = band_round_weights[b_i]
                for _ in range(take):
                    if cursors[b_i] < len(q):
                        global_unit_order.append(q[cursors[b_i]])
                        cursors[b_i] += 1
                        progressed = True
            if not progressed:
                break

        chosen = []
        for ui in global_unit_order:
            u = units[ui]
            if len(chosen) + len(u) <= M_req:
                chosen.extend(u)
            if len(chosen) >= M_req:
                break
        selected_idx = np.sort(np.array(chosen, dtype=np.int64))
    else:
        raise ValueError(f"Unknown CY2 selection strategy: {strategy}")

    M_sel = selected_idx.shape[0]
    freqs = full_bank.frequencies_hz[selected_idx]
    gains = full_bank.excitation_gains[selected_idx].copy()

    weight_correction_desc = "none (full-pool physical gain retained)"
    if energy_preserve_correction and M_sel < N_full:
        # Band-wise RMS energy preservation so spectral balance stays consistent across M
        corr_edges = np.array([0.0, 400.0, 1200.0, 3500.0, 8000.0, 25000.0])
        band_factors: dict[str, float] = {}
        for b_i in range(len(corr_edges) - 1):
            lo, hi = corr_edges[b_i], corr_edges[b_i + 1]
            m_full = (full_bank.frequencies_hz >= lo) & (full_bank.frequencies_hz < hi)
            m_sel = (freqs >= lo) & (freqs < hi)
            if np.any(m_full) and np.any(m_sel):
                e_full = float(np.sum(contrib[m_full]))
                e_sel = float(np.sum(contrib[selected_idx[m_sel]]))
                if e_sel > 1e-30:
                    fac = float(np.clip(math.sqrt(e_full / e_sel), 0.7, 2.5))
                    gains[m_sel] *= fac
                    band_factors[f"{int(lo)}-{int(hi)}Hz"] = round(fac, 3)
        weight_correction_desc = f"band_energy_preservation({band_factors})"
    elif not energy_preserve_correction:
        # CY1-style uniform 1/sqrt(M) renormalization
        gains = gains * math.sqrt(N_full / max(M_sel, 1))
        weight_correction_desc = f"uniform_sqrt_N_over_M({math.sqrt(N_full / max(M_sel, 1)):.3f})"

    meta = dict(full_bank.metadata)
    meta.update(
        {
            "requested_mode_count": target_mode_count,
            "actual_mode_count": M_sel,
            "selection_strategy_cy2": strategy,
            "weight_correction": weight_correction_desc,
        }
    )

    return ModalBank(
        frequencies_hz=freqs,
        decay_rates=full_bank.decay_rates[selected_idx],
        t60_seconds=full_bank.t60_seconds[selected_idx],
        excitation_gains=gains,
        initial_phases=full_bank.initial_phases[selected_idx],
        radiation_weights=full_bank.radiation_weights[selected_idx],
        nodal_diameters=full_bank.nodal_diameters[selected_idx],
        nodal_circles=full_bank.nodal_circles[selected_idx],
        angular_parity=full_bank.angular_parity[selected_idx],
        radial_grid=full_bank.radial_grid,
        radial_profiles=full_bank.radial_profiles[selected_idx],
        model_type=full_bank.model_type,
        metadata=meta,
    )
