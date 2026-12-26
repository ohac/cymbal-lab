"""CY4 Physics Calibration, Fresnel Near-Field Radiation, Bell/Bow/Edge Diagnostics,
and Light / Standard / Full Synthesis Engine Configurations.

Explicitly separates:
- Physical calibration parameters (Fresnel mic geometry, rim diffraction path,
  thermoelastic/air/mount damping, virtual hammering, Hertz stick mass/stiffness/velocity,
  von Karman nonlinear relaxation).
- Optional musical tone-shaping controls (e.g. `bell_level_trim_db`, set to 0.0 dB
  for pure physical calibration).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from .asymmetry import PerturbedModalBank, VirtualHammeringParams, apply_virtual_hammering_perturbation
from .bidirectional_strike import (
    HertzStickParams,
    StrikeContactDiagnostic,
    render_bidirectional_linear_events,
    render_combined_nonlinear_bidirectional,
)
from .cache import load_or_solve_shell_eigenmodes
from .cy2_modes import (
    CY2DampingConfig,
    _deterministic_unit_normal,
    build_shell_modal_bank,
    select_modes_cy2,
)
from .modes import LN_1000, ModalBank
from .nonlinear_modal import (
    NonlinearCouplingConfig,
    SAVSimulationResult,
    build_or_load_physical_shell_coupling,
)
from .radiation import AcousticRadiationConfig
from .resonator import ModalResonatorBank
from .shell_fem import ShellEigenResult, ShellGeometryParams
from .strike import POSITION_PRESETS, StrikeEvent


EngineTierCY4 = Literal["light", "standard", "full"]


@dataclass
class CY4FresnelRadiationParams:
    """Physical finite-distance 3D Fresnel-Rayleigh radiation with free-rim diffraction bypass."""

    mic_distance_m: float = 0.62  # Overhead / drummer ear distance from cymbal center [m]
    mic_elevation_deg: float = 44.0  # Off-axis elevation from vertical axis [deg] (tames n=0 Bell)
    rim_bypass_path_scale: float = 1.65  # Acoustic path scale for lower-face diffraction around rim
    nearfield_weight: float = 1.0  # 1.0 = full finite-distance 3D Fresnel kernel
    high_freq_rolloff_hz: float = 13500.0  # Air absorption & finite mic diaphragm rolloff
    high_freq_order: float = 2.6  # Gentler rolloff slope matching real overhead mics
    air_speed_m_s: float = 343.0
    n_r_quad: int = 24
    n_th_quad: int = 36


@dataclass
class CY4DampingParams:
    """Physical + calibrated modal damping law matching real ride 1/3-octave T60 curves."""

    base_decay_rate: float = 0.58  # Baseline internal alloy loss [1/s]
    mid_decay_slope: float = 0.24  # Mid-band thermoelastic/radiation slope at 1 kHz [1/s]
    mid_decay_exponent: float = 0.95
    hf_decay_slope: float = 2.80  # High-frequency (>6 kHz) viscous air + thermoelastic loss at 10 kHz
    hf_decay_exponent: float = 2.10
    low_freq_stand_boost: float = 0.75  # Extra stand/felt coupling below ~300 Hz [1/s]
    low_freq_stand_hz: float = 280.0
    mount_energy_coeff: float = 6.5  # Center-hole felt dissipation proportional to mount energy fraction
    bell_collar_damping: float = 0.45  # Extra damping on Bell-localized modes (r < 0.28) from felt/bolt coupling
    bending_strain_coeff: float = 0.12  # Curvature/bending strain internal friction
    mode_decay_variation: float = 0.18  # Mode-keyed deterministic spatial/alloy spread
    max_variation_sigma: float = 0.42
    seed: int = 42


@dataclass
class CY4PresetConfig:
    """Complete CY4 cymbal preset distinguishing physical calibration vs musical tone shaping."""

    name: str = "cy4_natural_ride"
    description: str = ""
    base_shell_preset: str = "presets/cy2_shell_variable_thickness.json"
    mode_count: int = 512
    # Physical calibration blocks
    radiation: CY4FresnelRadiationParams = field(default_factory=CY4FresnelRadiationParams)
    damping: CY4DampingParams = field(default_factory=CY4DampingParams)
    hammering: VirtualHammeringParams = field(
        default_factory=lambda: VirtualHammeringParams(
            num_dimples=34,
            thickness_perturb_std=0.050,
            stiffness_prestress_std=0.080,
            dimple_width_norm=0.075,
            block_size=48,
            max_perturbed_modes=256,
            seed=1337,
        )
    )
    hertz_stick: HertzStickParams = field(
        default_factory=lambda: HertzStickParams(
            stick_mass_kg=0.019,  # Realistic effective rotational tip+shaft mass of jazz hickory stick (~19 g)
            contact_stiffness_base=5.5e7,  # Realistic wood-on-bronze Hertz stiffness [N/m^(3/2)]
            restitution_coeff=0.60,
            max_impact_velocity_m_s=5.8,
            velocity_exponent=1.18,
            substeps=4,
            max_contact_window_ms=8.0,
            clearance_m=2.5e-4,
        )
    )
    nonlinear: NonlinearCouplingConfig = field(
        default_factory=lambda: NonlinearCouplingConfig(
            n_coupled_modes=64,
            strain_rank=24,
            max_strain_harmonic=6,
            n_radial_basis=4,
            relaxation_factor=0.80,
            include_quadratic=True,
            include_cubic=True,
            oversample=2,
            physical_impulse_scale=0.16,
            sav_shift_c0=5.0,
        )
    )
    # Physical strike geometry defaults
    bell_radius_norm: float = 0.19  # Slightly off Bell apex toward shoulder (realistic jazz Bell hit)
    bow_radius_norm: float = 0.62
    edge_radius_norm: float = 0.94
    stick_hardness_scale: float = 1.0  # Scales event stick_hardness (e.g. <1 for darker wood tip, >1 for nylon/defined)
    bell_hardness_scale: float = 0.88  # Slight natural compliance difference when striking curved Bell shoulder
    # Unidirectional Light-mode contact calibration
    light_contact_time_ms: float = 0.28
    # Reference impulse scale for audio normalization (keeps Light/Standard/Full at comparable fixed gain)
    reference_impulse_scale: float = 0.115
    output_gain: float = 2.6
    # Explicitly labeled MUSICAL TONE CONTROL (0.0 dB = pure physical calibration)
    bell_level_trim_db: float = 0.0
    high_shelf_tilt_db_per_dec: float = 0.0  # 0.0 = pure physical; +/- dB/decade musical tilt above 2 kHz


def compute_cy4_damping(
    bank: ModalBank,
    shell_res: ShellEigenResult,
    dcfg: CY4DampingParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physically-calibrated modal decay rates sigma_k and T60_k."""
    freqs = bank.frequencies_hz
    M = freqs.shape[0]

    # Map each mode back to shell FEM mount & bending fractions if available
    ns_to_src = {
        (int(n), int(s)): idx
        for idx, (n, s) in enumerate(zip(shell_res.nodal_diameters, shell_res.nodal_circles))
    }
    mount_frac = np.zeros(M, dtype=np.float64)
    bend_frac = np.ones(M, dtype=np.float64)
    for k in range(M):
        src = ns_to_src.get((int(bank.nodal_diameters[k]), int(bank.nodal_circles[k])))
        if src is not None:
            mount_frac[k] = float(shell_res.mount_energy_fraction[src])
            bend_frac[k] = float(shell_res.bending_energy_fraction[src])

    # Bell-zone localized modal energy fraction (r <= 0.28): physically coupled to center felt/wingnut
    r_g = bank.radial_grid
    bell_mask = r_g <= 0.28
    w_sq = bank.radial_profiles * bank.radial_profiles
    bell_int = np.trapezoid(w_sq[:, bell_mask] * r_g[None, bell_mask], r_g[bell_mask], axis=1)
    tot_int = np.maximum(np.trapezoid(w_sq * r_g[None, :], r_g, axis=1), 1e-20)
    bell_frac = bell_int / tot_int

    sigma = (
        dcfg.base_decay_rate
        + dcfg.mid_decay_slope * np.power(freqs / 1000.0, dcfg.mid_decay_exponent)
        + dcfg.hf_decay_slope * np.power(freqs / 10000.0, dcfg.hf_decay_exponent)
        + dcfg.low_freq_stand_boost / (1.0 + np.power(freqs / dcfg.low_freq_stand_hz, 2.2))
        + dcfg.mount_energy_coeff * mount_frac
        + dcfg.bell_collar_damping * bell_frac
        + dcfg.bending_strain_coeff * bend_frac * np.sqrt(freqs / 2000.0)
    )

    # Mode-keyed deterministic spatial/alloy damping spread
    if dcfg.mode_decay_variation > 0.0:
        z_draws = np.array(
            [
                _deterministic_unit_normal(dcfg.seed + 509, int(n), int(s), int(p))
                for n, s, p in zip(bank.nodal_diameters, bank.nodal_circles, bank.angular_parity)
            ],
            dtype=np.float64,
        )
        spread = np.clip(z_draws * dcfg.mode_decay_variation, -dcfg.max_variation_sigma, dcfg.max_variation_sigma)
        sigma = sigma * np.exp(spread)

    omega_0 = 2.0 * math.pi * freqs
    sigma = np.clip(sigma, 0.08, 0.25 * omega_0)
    t60 = LN_1000 / sigma
    return sigma, t60


def compute_fresnel_nearfield_radiation(
    bank: ModalBank,
    shell_res: ShellEigenResult,
    geom: ShellGeometryParams,
    rcfg: CY4FresnelRadiationParams,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute finite-distance 3D Fresnel-Rayleigh radiation weights for every mode on the curved shell.

    Evaluates the 2D curved surface integral to a realistic overhead microphone ensemble at
    (mic_distance_m, mic_elevation_deg +/- aperture):
        p_k(x_mic) = (-j * k) * integral_S W_k(r, theta) * [exp(-j*k*R_+)/R_+
                       * (1 - alpha_diff(k*dL) * exp(-j*k*dL) * R_+/(R_+ + dL))] dS
    where:
      - R_+ = |x_mic - x_s| is the exact finite 3D distance from surface patch x_s to mic
      - dL(r) = rim_bypass_path_scale * (r_out - r) is the acoustic bypass path around the free edge
      - alpha_diff(k*dL) = 1 / (1 + (k*dL / pi)^2) models geometric shadowing of the rear face at high k
    This first-principles kernel naturally captures:
      1. Finite-distance Fresnel near-field radiation of 300-1600 Hz sub-coincidence modes
      2. Free-rim dipole acoustic short-circuiting at very low frequencies (< 180 Hz) and near r -> r_out
      3. Off-axis directional balance (taming n=0 Bell modes relative to Bow/Edge at 40-50 deg elevation)
      4. Coincidence efficiency and curved Bell/Bow geometry phase interference.
    """
    t0 = time.perf_counter()
    M = bank.num_modes
    mer = shell_res.meridian
    r_out = geom.r_out

    # Downsample meridian smoothly to n_r_quad points
    idx_r = np.linspace(0, mer.r.shape[0] - 1, rcfg.n_r_quad, dtype=np.int64)
    r_q = mer.r[idx_r]
    z_q = mer.z[idx_r]
    s_q = mer.s[idx_r]
    r_norm_q = r_q / r_out

    ds = np.zeros_like(s_q)
    ds[0] = 0.5 * (s_q[1] - s_q[0])
    ds[-1] = 0.5 * (s_q[-1] - s_q[-2])
    ds[1:-1] = 0.5 * (s_q[2:] - s_q[:-2])
    dth = 2.0 * math.pi / rcfg.n_th_quad
    th_q = np.linspace(0.0, 2.0 * math.pi, rcfg.n_th_quad, endpoint=False, dtype=np.float64)

    R_grid, TH_grid = np.meshgrid(r_q, th_q, indexing="ij")  # (Nr, Nth)
    Z_grid = np.broadcast_to(z_q[:, None], R_grid.shape)
    X_s = (R_grid * np.cos(TH_grid)).ravel()  # (G,)
    Y_s = (R_grid * np.sin(TH_grid)).ravel()
    Z_s = Z_grid.ravel()
    dS = (r_q[:, None] * ds[:, None] * dth * np.ones((1, rcfg.n_th_quad))).ravel()  # (G,)
    dL_rim = np.broadcast_to((rcfg.rim_bypass_path_scale * np.maximum(r_out - r_q, 0.002))[:, None], R_grid.shape).ravel()

    # Evaluate 2D mode shapes W_k(r, theta) on the surface grid (M, G)
    Phi = np.empty((M, X_s.shape[0]), dtype=np.float64)
    for k in range(M):
        w_r = np.interp(r_norm_q, bank.radial_grid, bank.radial_profiles[k])
        nk = int(bank.nodal_diameters[k])
        pk = int(bank.angular_parity[k])
        if pk == 0 or nk == 0:
            ang = np.ones(rcfg.n_th_quad, dtype=np.float64)
        elif pk == 1:
            ang = math.sqrt(2.0) * np.cos(nk * th_q)
        else:
            ang = math.sqrt(2.0) * np.sin(nk * th_q)
        Phi[k] = np.outer(w_r, ang).ravel()

    # Normalize each mode shape energy integral int W_k^2 dS for dimensionless radiation efficiency
    w_norm_sq = np.maximum(np.sum((Phi * Phi) * dS[None, :], axis=1), 1e-30)

    # Small microphone ensemble around (mic_distance_m, mic_elevation_deg): 3 elevations x 2 azimuths
    # (prevents single-point specular/nodal comb-filter zeros while keeping exact off-axis directivity)
    el_deg = rcfg.mic_elevation_deg
    el_list = [max(5.0, el_deg - 10.0), el_deg, min(80.0, el_deg + 10.0)]
    az_list = [0.19, 0.91]  # non-aligned azimuths so cos and sin pairs get symmetric radiation
    mic_pts = []
    for el in el_list:
        el_r = math.radians(el)
        for az in az_list:
            xm = rcfg.mic_distance_m * math.sin(el_r) * math.cos(az)
            ym = rcfg.mic_distance_m * math.sin(el_r) * math.sin(az)
            zm = rcfg.mic_distance_m * math.cos(el_r)
            mic_pts.append((xm, ym, zm))

    k_arr = 2.0 * math.pi * bank.frequencies_hz / rcfg.air_speed_m_s  # (M,)
    # Compute RMS radiated pressure squared across mic ensemble, normalized to far-field piston = 1
    p_sq_accum = np.zeros(M, dtype=np.float64)
    Phi_dS = Phi * dS[None, :]  # (M, G)

    for xm, ym, zm in mic_pts:
        R_plus = np.sqrt((xm - X_s) ** 2 + (ym - Y_s) ** 2 + (zm - Z_s) ** 2)  # (G,)
        R_plus = np.maximum(R_plus, 0.03)
        R_minus = R_plus + dL_rim
        ratio_R = R_plus / R_minus

        # Vectorized over modes in modest chunks to keep RAM tiny (<10 MB)
        chunk = 64
        for i0 in range(0, M, chunk):
            i1 = min(i0 + chunk, M)
            k_c = k_arr[i0:i1, None]  # (C, 1)
            kdL = k_c * dL_rim[None, :]
            alpha_diff = 1.0 / (1.0 + (kdL / math.pi) ** 2)
            # Finite-distance Fresnel kernel with rear-face rim diffraction bypass
            g_pos = np.exp(-1j * k_c * R_plus[None, :]) / R_plus[None, :]
            bypass = 1.0 - alpha_diff * np.exp(-1j * kdL) * ratio_R[None, :]
            kern = g_pos * bypass
            integ = np.sum(Phi_dS[i0:i1] * kern, axis=1)
            # Pressure amplitude scales as k * R_mic * |integ| (dimensionless efficiency)
            p_eff = (k_arr[i0:i1] * rcfg.mic_distance_m) * np.abs(integ)
            p_sq_accum[i0:i1] += (p_eff * p_eff) / w_norm_sq[i0:i1]

    sigma_fresnel = p_sq_accum / len(mic_pts)
    # Normalize by area_disk/(2*pi) scale so high-frequency limit ~ 1.0 like Rayleigh efficiency
    area_disk = float(np.sum(dS))
    sigma_eff = sigma_fresnel / max(area_disk * 0.65, 1e-6)

    # Smooth air absorption / finite mic capsule rolloff
    hf_roll = 1.0 / np.sqrt(1.0 + np.power(bank.frequencies_hz / rcfg.high_freq_rolloff_hz, 2.0 * rcfg.high_freq_order))
    raw_w = np.sqrt(np.maximum(sigma_eff, 0.0)) * hf_roll

    # Normalize RMS radiation weight across 300-8000 Hz to match CY2 reference scale (~0.24)
    ref_mask = (bank.frequencies_hz >= 300.0) & (bank.frequencies_hz <= 8000.0)
    rms_ref = float(np.sqrt(np.mean(raw_w[ref_mask] ** 2))) if np.any(ref_mask) else float(np.mean(raw_w))
    weights = raw_w * (0.24 / max(rms_ref, 1e-9))

    diag = {
        "model": "cy4_fresnel_nearfield",
        "mic_distance_m": rcfg.mic_distance_m,
        "mic_elevation_deg": rcfg.mic_elevation_deg,
        "rim_bypass_path_scale": rcfg.rim_bypass_path_scale,
        "mean_weight_300_1200hz": float(np.mean(weights[(bank.frequencies_hz >= 300) & (bank.frequencies_hz < 1200)])),
        "mean_weight_1200_4000hz": float(np.mean(weights[(bank.frequencies_hz >= 1200) & (bank.frequencies_hz < 4000)])),
        "mean_weight_4000_10000hz": float(np.mean(weights[(bank.frequencies_hz >= 4000) & (bank.frequencies_hz < 10000)])),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return weights, diag


def build_cy4_calibrated_system(
    preset: CY4PresetConfig,
    root: Path,
    sample_rate: int = 48000,
    apply_hammering: bool = True,
) -> dict[str, Any]:
    """Build the calibrated CY4 shell modal bank, virtual hammering bank, and sparse nonlinear coupling."""
    shell_json = json.loads((root / preset.base_shell_preset).read_text(encoding="utf-8"))
    geom = ShellGeometryParams(**shell_json["shell_geometry"])
    shell_res, fem_hit, fem_s = load_or_solve_shell_eigenmodes(
        geom, cache_dir=root / "outputs" / "cache" / "shell_fem"
    )

    # Build full physical shell bank first with placeholder damping/radiation
    full_bank = build_shell_modal_bank(
        shell_res,
        geom,
        sample_rate=sample_rate,
        seed=preset.damping.seed,
        asymmetry_split_ratio=0.0020,
        dcfg=CY2DampingConfig(variant="cy1_baseline"),
        rad_cfg=AcousticRadiationConfig(model="cy1_empirical"),
    )

    # Apply CY4 physically calibrated damping & 3D Fresnel near-field radiation on FULL pool
    sigma_full, t60_full = compute_cy4_damping(full_bank, shell_res, preset.damping)
    rad_full, rad_diag = compute_fresnel_nearfield_radiation(full_bank, shell_res, geom, preset.radiation)

    # Optional explicit musical spectral tilt (0.0 for pure physical Natural Ride)
    if abs(preset.high_shelf_tilt_db_per_dec) > 1e-6:
        decades = np.log10(np.maximum(full_bank.frequencies_hz, 200.0) / 2000.0)
        tilt_gain = np.power(10.0, (preset.high_shelf_tilt_db_per_dec * np.maximum(decades, -0.5)) / 20.0)
        rad_full = rad_full * tilt_gain

    full_bank = replace(
        full_bank,
        decay_rates=sigma_full,
        t60_seconds=t60_full,
        radiation_weights=rad_full,
    )

    # Select target mode count (512) using band-stratified contribution on the NEW Fresnel-weighted pool!
    # Because Fresnel radiation preserves 300-1600 Hz energy, low/mid modes now receive proper representation!
    bank_base = select_modes_cy2(
        full_bank,
        target_mode_count=preset.mode_count,
        strategy="band_stratified_contribution",
        sample_rate=sample_rate,
        contact_time_ms_base=preset.light_contact_time_ms,
    )

    # Apply virtual hammering non-axisymmetric perturbation
    if apply_hammering and preset.hammering.num_dimples > 0:
        bank_final, ham_diag = apply_virtual_hammering_perturbation(bank_base, preset.hammering)
    else:
        bank_final = bank_base
        ham_diag = {"is_virtual_hammering": False}

    # Build/load cached physical shell nonlinear coupling on bank_base (uses axisymmetric (n,s) basis,
    # then coupled indices & hybridized frequencies/damping/radiation are used in SAV)
    coupling, nl_hit, nl_build_s = build_or_load_physical_shell_coupling(
        shell_res,
        geom,
        bank_base,
        preset.nonlinear,
        cache_dir=root / "outputs" / "cache" / "nonlinear",
    )

    return {
        "geom": geom,
        "shell_res": shell_res,
        "bank_base": bank_base,
        "bank": bank_final,
        "coupling": coupling,
        "rad_diag": rad_diag,
        "hammering_diag": ham_diag,
        "fem_cache_hit": fem_hit,
        "fem_time_s": fem_s,
        "nl_cache_hit": nl_hit,
        "nl_build_s": nl_build_s,
    }


def _adapt_events_for_preset(
    events: list[StrikeEvent],
    preset: CY4PresetConfig,
) -> list[StrikeEvent]:
    """Apply preset strike geometry (Bell/Bow/Edge radius, stick tip hardness, optional musical Bell trim)."""
    out: list[StrikeEvent] = []
    bell_trim_lin = 10.0 ** (preset.bell_level_trim_db / 20.0)
    for ev in events:
        r_new = ev.radius_norm
        h_scale = preset.stick_hardness_scale
        v_new = ev.velocity
        if ev.position_name == "bell" or ev.radius_norm < 0.25:
            r_new = preset.bell_radius_norm
            h_scale = preset.stick_hardness_scale * preset.bell_hardness_scale
            # Musical Bell level trim (0 dB for pure physical calibration)
            if abs(preset.bell_level_trim_db) > 1e-6:
                v_new = float(np.clip(ev.velocity * bell_trim_lin, 0.02, 1.0))
        elif ev.position_name == "edge" or ev.radius_norm > 0.88:
            r_new = preset.edge_radius_norm
        elif ev.position_name == "bow":
            r_new = preset.bow_radius_norm

        out.append(
            StrikeEvent(
                time_s=ev.time_s,
                radius_norm=r_new,
                angle_rad=ev.angle_rad,
                velocity=v_new,
                stick_hardness=float(np.clip(ev.stick_hardness * h_scale, 0.05, 0.98)),
                position_name=ev.position_name,
            )
        )
    return out


def render_cy4_engine(
    sys_bundle: dict[str, Any],
    preset: CY4PresetConfig,
    events: list[StrikeEvent],
    duration_s: float,
    tier: EngineTierCY4 = "full",
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Render events using one of the 3 CY4 engine configurations:
      - 'light'    : Linear Shell + Fresnel Radiation + Virtual Hammering + Unidirectional Strike
      - 'standard' : Light + Bidirectional Hertz Stick Contact (no nonlinear coupling)
      - 'full'     : Standard + Conservative SAV Nonlinear Modal Coupling (with exact damped pre-warping)
    """
    bank = sys_bundle["bank"]
    shell_mass = float(sys_bundle["shell_res"].meridian.mass_kg)
    ev_eff = _adapt_events_for_preset(events, preset)
    n_samples = int(round(duration_s * sample_rate))

    t0 = time.perf_counter()
    if tier == "light":
        res = ModalResonatorBank(bank, sample_rate=sample_rate)
        audio = res.process_events(
            ev_eff, num_samples=n_samples, contact_time_ms_base=preset.light_contact_time_ms
        ) * preset.output_gain
        elapsed = time.perf_counter() - t0
        return {
            "tier": "light",
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": None,
            "sav_result": None,
        }

    if tier == "standard":
        audio, stick_diags, elapsed = render_bidirectional_linear_events(
            bank,
            ev_eff,
            duration_s=duration_s,
            sample_rate=sample_rate,
            output_gain=preset.output_gain,
            shell_mass_kg=shell_mass,
            stick_params=preset.hertz_stick,
            reference_impulse_scale=preset.reference_impulse_scale,
        )
        return {
            "tier": "standard",
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": stick_diags,
            "sav_result": None,
        }

    if tier == "full":
        # Note: pass preset.reference_impulse_scale via coupling config's physical_impulse_scale
        # ONLY for consistent audio scaling between Standard and Full; physical SI force is exact!
        coupling = sys_bundle["coupling"]
        from .nonlinear_modal import SparseNonlinearCoupling
        coup_eff = SparseNonlinearCoupling(
            coupled_indices=coupling.coupled_indices,
            L_mat=coupling.L_mat,
            S_tensor=coupling.S_tensor,
            config=replace(coupling.config, physical_impulse_scale=preset.reference_impulse_scale),
            metadata=coupling.metadata,
        )
        audio, stick_diags, sav_res = render_combined_nonlinear_bidirectional(
            bank,
            coup_eff,
            ev_eff,
            duration_s=duration_s,
            sample_rate=sample_rate,
            output_gain=preset.output_gain,
            shell_mass_kg=shell_mass,
            stick_params=preset.hertz_stick,
            exact_damped_prewarp=True,
        )
        elapsed = time.perf_counter() - t0
        return {
            "tier": "full",
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": stick_diags,
            "sav_result": sav_res,
        }

    raise ValueError(f"Unknown CY4 engine tier: {tier}")


def save_cy4_preset(preset: CY4PresetConfig, path: Path) -> None:
    """Serialize a CY4PresetConfig cleanly to JSON."""
    payload = asdict(preset)
    payload["phase"] = "CY4"
    payload["parameter_classification"] = {
        "physical_calibration": [
            "radiation (3D Fresnel near-field mic distance, off-axis elevation, rim bypass path)",
            "damping (internal loss, thermoelastic/viscous mid+HF slopes, mount & bell collar loss)",
            "hammering (virtual 2D thickness & prestress modal-subspace perturbation)",
            "hertz_stick (effective stick mass, Hertz contact stiffness, restitution, impact velocity curve)",
            "nonlinear (von Karman + curved shell sparse modal coupling, SAV exact damped pre-warp)",
        ],
        "musical_tone_shaping": [
            "bell_level_trim_db (0.0 dB for pure physical Natural Ride)",
            "high_shelf_tilt_db_per_dec (0.0 for pure physical Natural Ride)",
            "stick_hardness_scale / bell_hardness_scale",
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
