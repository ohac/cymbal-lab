"""CY5 Dual-Shell Physical Hi-Hat Interaction Model (Verified Physics-Based PoC).

Reuses the shared Shell FEM, Damping, 3D Fresnel Radiation, and Virtual Hammering stack
to build TWO independent 14-inch cymbals (thinner Top + heavier Bottom) coupled via:
1. Independent modal state vectors z_top, z_bot (each M=256 modes, exact ZOH poles)
2. Time-varying pedal opening gap trajectory g(t) [m] (Closed < 0 preload, Half-open ~0.4 mm,
   Open ~14 mm, Pedal Chick fast closing ramp, Open->Closed transition, and optional Choke)
3. Multi-point circumferential rim contact (N_c = 6 azimuthal points at r = 0.96 with small
   realistic cymbal tilt offset delta_g_j so edges touch progressively rather than artificially
   simultaneously):
     delta_j(t) = w_bot,j(t) - (w_top,j(t) + g(t) + delta_g_j)
     F_hh,j(t)  = max(0, K_hh * delta_j^(3/2) * (1 + mu_hh * delta_dot_j))   [compression-only!]
   Applies +F_hh,j to Top and -F_hh,j to Bottom (Newton's 3rd law).
4. Contact-pressure-dependent dry/viscous rim clamping damping when g(t) <= 0.6 mm
   (approximates metal-on-metal micro-slip friction and squeeze-film air pumping).
5. Unilateral compression-only Hertz + hysteresis stick impact on Top cymbal.

Explicit Physical Scope / Approximation Disclosure:
- Air-cavity acoustic pumping between the two closed 14" shells is approximated via a
  gap-dependent extra damping rate (NOT 3D Navier-Stokes CFD).
- Rim contact is discretized at N_c = 6 circumferential points (NOT continuous 2D contact FEM).
- Individual plates use linear modal dynamics (nonlinear inter-plate coupling arises physically
  from the unilateral Hertz rim collisions!).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from .asymmetry import VirtualHammeringParams
from .bidirectional_strike import HertzStickParams, _stick_stiffness_for_hardness
from .cache import atomic_write_json
from .cy4_calibration import CY4DampingParams, CY4FresnelRadiationParams
from .engine import (
    CompiledCymbalArtifact,
    ComputeQualityConfig,
    CymbalEngineSpec,
    MusicalAdjustments,
    StrikeZoneDefaults,
    compile_cymbal,
)
from .shell_fem import ShellGeometryParams
from .strike import StrikeEvent


@dataclass
class PedalControlPoint:
    """Piecewise-linear Hi-Hat pedal opening control point."""

    time_s: float
    gap_mm: float  # < 0: clamped preload (e.g. -0.18), 0.3-0.9: half-open sizzle, 10-18: open


@dataclass
class HiHatPairParams:
    """Physical parameters for the 14-inch Top + Bottom Hi-Hat pair & inter-cymbal rim contact."""

    name: str = "cy5_hihat_14_pair"
    description: str = (
        "CY5 14\" Dual-Shell Hi-Hat (thinner Top + heavier Bottom) with 6-point unilateral Hertz "
        "rim collision, pedal opening trajectory, sizzle/buzz, pedal chick, and choke."
    )
    diameter_m: float = 0.3556  # 14 inches
    mode_count_per_plate: int = 256
    oversample: int = 2  # 96 kHz internal rate for crisp rim collision resolution
    # Inter-cymbal bronze-on-bronze rim contact parameters
    num_rim_points: int = 6
    rim_radius_norm: float = 0.96
    rim_tilt_mm: float = 0.14  # Small realistic bottom-cymbal tilter offset across rim [mm]
    rim_stiffness_k_hh: float = 3.5e7  # Effective local Hertz stiffness per rim contact patch [N/m^(3/2)]
    rim_damping_coeff: float = 0.08  # Viscous-hysteretic contact dissipation [s/m]
    # Gap-dependent clamping & squeeze-film damping approximation
    closed_extra_damping_1_s: float = 42.0  # Strong metal-on-metal clamping loss when tightly closed
    closed_gap_scale_mm: float = 0.35  # Transition gap width for clamping friction
    air_cavity_damping_1_s: float = 4.5  # Approximate squeeze-film air pumping loss for g < 2 mm
    air_cavity_gap_mm: float = 2.0
    # Pedal chick excitation efficiency (converts rim closing velocity into clean edge impact)
    pedal_chick_coupling: float = 0.45
    # Stick parameters
    hertz_stick: HertzStickParams = field(
        default_factory=lambda: HertzStickParams(
            stick_mass_kg=0.017,
            contact_stiffness_base=1.1e8,
            restitution_coeff=0.62,
            max_impact_velocity_m_s=5.2,
            velocity_exponent=1.18,
            substeps=2,
            max_contact_window_ms=6.0,
            clearance_m=2.0e-4,
        )
    )
    top_radiation_gain: float = 1.0
    bottom_radiation_gain: float = 0.72
    output_gain: float = 5.5


def build_hihat_specs(params: HiHatPairParams) -> tuple[CymbalEngineSpec, CymbalEngineSpec]:
    """Build Top (thinner) and Bottom (heavier) 14-inch Hi-Hat CymbalEngineSpecs using shared Shell FEM."""
    top_shell = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        outer_diameter_m=params.diameter_m,
        center_hole_diameter_m=0.0127,
        bell_radius_m=0.052,
        bell_height_m=0.019,
        bow_arch_height_m=0.016,
        edge_lip_droop_m=0.001,
        thickness_bell_m=0.00125,
        thickness_bow_m=0.00088,
        thickness_edge_m=0.00068,  # ~0.78 kg light-medium top hat
        center_support="pinned_felt",
        mount_collar_radius_m=0.018,
        mount_trans_stiffness=1.8e5,
        mount_rot_stiffness=1.2e2,
        num_elements=44,
    )
    bot_shell = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        outer_diameter_m=params.diameter_m,
        center_hole_diameter_m=0.0127,
        bell_radius_m=0.052,
        bell_height_m=0.020,
        bow_arch_height_m=0.017,
        edge_lip_droop_m=0.001,
        thickness_bell_m=0.00155,
        thickness_bow_m=0.00118,
        thickness_edge_m=0.00095,  # ~1.06 kg heavier bottom hat (distinct pitch from top!)
        center_support="pinned_felt",
        mount_collar_radius_m=0.020,
        mount_trans_stiffness=2.6e5,  # Rests firmly on hi-hat stand seat felt
        mount_rot_stiffness=2.2e2,
        num_elements=44,
    )

    rad = CY4FresnelRadiationParams(
        mic_distance_m=0.65,
        mic_elevation_deg=46.0,
        rim_bypass_path_scale=1.25,
        high_freq_rolloff_hz=16500.0,
        high_freq_order=2.1,
    )
    damp_top = CY4DampingParams(
        base_decay_rate=1.35,
        mid_decay_slope=0.35,
        mid_decay_exponent=0.95,
        hf_decay_slope=1.40,
        hf_decay_exponent=2.4,
        low_freq_stand_boost=1.40,
        low_freq_stand_hz=320.0,
        mount_energy_coeff=6.0,
        bell_collar_damping=0.50,
        bending_strain_coeff=0.14,
        mode_decay_variation=0.18,
        seed=501,
    )
    damp_bot = CY4DampingParams(
        base_decay_rate=1.75,  # Bottom rests on felt seat -> higher base damping
        mid_decay_slope=0.40,
        mid_decay_exponent=0.95,
        hf_decay_slope=1.65,
        hf_decay_exponent=2.4,
        low_freq_stand_boost=1.80,
        low_freq_stand_hz=340.0,
        mount_energy_coeff=8.0,
        bell_collar_damping=0.60,
        bending_strain_coeff=0.16,
        mode_decay_variation=0.18,
        seed=601,
    )

    top_spec = CymbalEngineSpec(
        name="cy5_hihat_14_top",
        family="hihat_plate",
        description="CY5 14\" Hi-Hat Top Cymbal (thinner, responsive).",
        shell=top_shell,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=rad,
        damping_kind="cy4_calibrated",
        cy4_damping=damp_top,
        hammering=VirtualHammeringParams(
            num_dimples=24, thickness_perturb_std=0.045, stiffness_prestress_std=0.072,
            dimple_width_norm=0.080, block_size=48, max_perturbed_modes=192, seed=5011,
        ),
        hammering_enabled=True,
        hertz_stick=params.hertz_stick,
        strike_zones=StrikeZoneDefaults(reference_impulse_scale=0.10),
        musical=MusicalAdjustments(output_gain=params.output_gain),
        seed=501,
    )
    bot_spec = CymbalEngineSpec(
        name="cy5_hihat_14_bottom",
        family="hihat_plate",
        description="CY5 14\" Hi-Hat Bottom Cymbal (heavier, firmer stand seat).",
        shell=bot_shell,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=rad,
        damping_kind="cy4_calibrated",
        cy4_damping=damp_bot,
        hammering=VirtualHammeringParams(
            num_dimples=24, thickness_perturb_std=0.045, stiffness_prestress_std=0.072,
            dimple_width_norm=0.080, block_size=48, max_perturbed_modes=192, seed=6011,
        ),
        hammering_enabled=True,
        hertz_stick=params.hertz_stick,
        strike_zones=StrikeZoneDefaults(reference_impulse_scale=0.10),
        musical=MusicalAdjustments(output_gain=params.output_gain),
        seed=601,
    )
    return top_spec, bot_spec


@dataclass
class CompiledHiHatPair:
    """Precompiled Top + Bottom 14-inch Hi-Hat pair sharing the CY5 FEM/Modal pipeline."""

    params: HiHatPairParams
    top: CompiledCymbalArtifact
    bottom: CompiledCymbalArtifact
    sample_rate: int


def compile_hihat_pair(
    params: HiHatPairParams,
    root: Path,
    sample_rate: int = 48000,
) -> CompiledHiHatPair:
    """Compile both Top and Bottom Hi-Hat plates using the shared CY5 engine compiler."""
    top_spec, bot_spec = build_hihat_specs(params)
    q_cfg = ComputeQualityConfig(
        tier="standard",
        linear_mode_count=params.mode_count_per_plate,
        nonlinear_mode_count=0,
        oversample=params.oversample,
    )
    top_art = compile_cymbal(top_spec, q_cfg, root, sample_rate=sample_rate, build_nonlinear=False)
    bot_art = compile_cymbal(bot_spec, q_cfg, root, sample_rate=sample_rate, build_nonlinear=False)
    atomic_write_json(
        root / "presets" / f"{params.name}.json",
        {
            "phase": "CY5",
            "schema": "cymbal_hihat_pair_v1",
            "params": asdict(params),
            "top_mass_kg": top_art.shell_mass_kg,
            "bottom_mass_kg": bot_art.shell_mass_kg,
            "top_fundamental_hz": top_art.compile_stats["fundamental_hz"],
            "bottom_fundamental_hz": bot_art.compile_stats["fundamental_hz"],
            "approximation_notes": [
                "Air-cavity squeeze-film pumping approximated by gap-dependent damping rate (no 3D CFD).",
                "Inter-cymbal rim collision discretized at 6 circumferential Hertz contact points with small tilter offset.",
            ],
        },
    )
    return CompiledHiHatPair(params=params, top=top_art, bottom=bot_art, sample_rate=sample_rate)


def _eval_pedal_trajectory(
    controls: list[PedalControlPoint],
    T_int: int,
    fs_int: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate gap g(t) [m] and gap closing velocity dg/dt [m/s] over all internal samples."""
    if not controls:
        return np.full(T_int, 0.015, dtype=np.float64), np.zeros(T_int, dtype=np.float64)
    pts = sorted(controls, key=lambda c: c.time_s)
    t_arr = np.arange(T_int, dtype=np.float64) / fs_int
    ct = np.array([p.time_s for p in pts], dtype=np.float64)
    cg = np.array([p.gap_mm * 1e-3 for p in pts], dtype=np.float64)
    g = np.interp(t_arr, ct, cg)
    dg_dt = np.gradient(g, 1.0 / fs_int)
    return g, dg_dt


def render_hihat_events(
    hh: CompiledHiHatPair,
    stick_events: list[StrikeEvent],
    pedal_controls: list[PedalControlPoint],
    duration_s: float,
    choke_time_s: Optional[float] = None,
    pedal_chick_character: float = 0.0,
    open_shimmer: float = 0.0,
    chick_seed: int = 5510,
) -> dict[str, Any]:
    """Render dual-shell Hi-Hat audio with independent Top/Bottom states, unilateral stick-top Hertz
    contact, 6-point unilateral Top-Bottom rim collisions, pedal chick, open/closed transitions, and choke.

    CY5.5 opt-in upgrades (0.0 default preserves CY5 bit-for-bit):
    - `pedal_chick_character` in (0, 1]: replaces the single-sample CY5 chick spike with a progressive
      ~20 ms tilted-rim kiss + metallic scrape + low-mid air-cushion thump + HF air-escape 'tsss-CHK'
      exciter (explicitly documented as hybrid physical contact + empirical acoustic exciter).
    - `open_shimmer` in (0, 1]: subtle energy-conserving mode diffusion & gated HF shimmer on open ring.
    """
    t0 = time.perf_counter()
    p = hh.params
    sr = hh.sample_rate
    ov = p.oversample
    fs_int = sr * ov
    dt = 1.0 / fs_int
    n_samples = int(round(duration_s * sr))
    T_int = n_samples * ov

    b_top = hh.top.bank_active
    b_bot = hh.bottom.bank_active
    M_top = b_top.num_modes
    M_bot = b_bot.num_modes
    inv_rt_m_top = 1.0 / math.sqrt(hh.top.shell_mass_kg)
    inv_rt_m_bot = 1.0 / math.sqrt(hh.bottom.shell_mass_kg)

    # Exact ZOH modal oscillators for Top and Bottom
    w0_t = 2.0 * math.pi * b_top.frequencies_hz
    sig_t = b_top.decay_rates
    wd_t = np.sqrt(np.maximum(w0_t * w0_t - sig_t * sig_t, 1e-6))
    poles_t = -sig_t - 1j * wd_t
    a_t_base = np.exp(poles_t * dt)
    b_t_base = (a_t_base - 1.0) / poles_t

    w0_b = 2.0 * math.pi * b_bot.frequencies_hz
    sig_b = b_bot.decay_rates
    wd_b = np.sqrt(np.maximum(w0_b * w0_b - sig_b * sig_b, 1e-6))
    poles_b = -sig_b - 1j * wd_b
    a_b_base = np.exp(poles_b * dt)
    b_b_base = (a_b_base - 1.0) / poles_b

    # Audio projection weights (SI modal velocity -> output audio)
    ref_imp = 0.10
    s2a_t = (b_top.excitation_gains * math.sqrt(hh.top.shell_mass_kg)) / ref_imp
    s2a_b = (b_bot.excitation_gains * math.sqrt(hh.bottom.shell_mass_kg)) / ref_imp
    gam_t = p.top_radiation_gain * b_top.radiation_weights * s2a_t * (1.0 - 1j * (sig_t / wd_t))
    gam_b = p.bottom_radiation_gain * b_bot.radiation_weights * s2a_b * (1.0 - 1j * (sig_b / wd_b))
    gt_re, gt_im = gam_t.real, gam_t.imag
    gb_re, gb_im = gam_b.real, gam_b.imag

    # Precompute 6-point rim mode shape matrices: Phi_rim_t (Nc, M_top), Phi_rim_b (Nc, M_bot)
    Nc = p.num_rim_points
    rim_thetas = np.linspace(0.0, 2.0 * math.pi, Nc, endpoint=False, dtype=np.float64) + 0.17
    Phi_rim_t = np.empty((Nc, M_top), dtype=np.float64)
    Phi_rim_b = np.empty((Nc, M_bot), dtype=np.float64)
    for j, th in enumerate(rim_thetas):
        Phi_rim_t[j] = b_top.spatial_response(p.rim_radius_norm, float(th)) * inv_rt_m_top
        Phi_rim_b[j] = b_bot.spatial_response(p.rim_radius_norm, float(th)) * inv_rt_m_bot
    # Realistic slight cymbal tilter offset across the 6 rim points [m]
    rim_tilt_offset = (p.rim_tilt_mm * 1e-3) * 0.5 * (1.0 - np.cos(rim_thetas))

    # Precompute pedal gap g(t) [m] & closing velocity dg/dt [m/s]
    g_arr, dg_dt_arr = _eval_pedal_trajectory(pedal_controls, T_int, fs_int)

    # Sort stick events by sample index
    ev_list = sorted(
        [(int(round(ev.time_s * fs_int)), ev) for ev in stick_events if ev.velocity > 0.0],
        key=lambda x: x[0],
    )
    ev_ptr = 0
    sp = p.hertz_stick

    # Active stick state
    stick_active = False
    x_s = 0.0
    v_s = 0.0
    K_H = 0.0
    mu_H = 0.0
    phi_stick = np.zeros(M_top, dtype=np.float64)
    stick_touched = False
    stick_steps_left = 0

    # Complex modal states z_t, z_b (SI units)
    z_t = np.zeros(M_top, dtype=np.complex128)
    z_b = np.zeros(M_bot, dtype=np.complex128)
    inv_wd_t = 1.0 / wd_t
    inv_wd_b = 1.0 / wd_b
    s_over_wd_t = sig_t * inv_wd_t
    s_over_wd_b = sig_b * inv_wd_b

    out_int = np.zeros(T_int, dtype=np.float64)
    min_stick_force = 0.0
    min_rim_force = 0.0
    peak_stick_force = 0.0
    peak_rim_force = 0.0
    total_rim_impacts = 0
    total_rim_impulse_ns = 0.0
    total_stick_impulse_ns = 0.0
    rim_in_contact = np.zeros(Nc, dtype=bool)
    pedal_chick_triggered = False

    choke_idx = int(round(choke_time_s * fs_int)) if choke_time_s is not None else T_int + 1
    choke_decay_mult = math.exp(-38.0 * dt)

    g_closed_scale = p.closed_gap_scale_mm * 1e-3
    g_air_scale = p.air_cavity_gap_mm * 1e-3

    # CY5.5 opt-in Pedal Chick progressive exciter + Open shimmer precomputation (ZERO overhead when 0.0!)
    use_cy55_chick = float(pedal_chick_character) > 1e-6
    use_open_shim = float(open_shimmer) > 1e-6
    chick_modal_force_t = np.zeros((T_int, Nc), dtype=np.float64) if use_cy55_chick else None
    chick_direct_out = np.zeros(T_int, dtype=np.float64) if use_cy55_chick else None
    chick_damp_relax = np.ones(T_int, dtype=np.float64) if use_cy55_chick else None
    chick_events_detected = 0

    if use_cy55_chick:
        rng_ch = np.random.default_rng(chick_seed)
        nyq_int = 0.5 * fs_int
        sos_hf = butter(3, [4800.0 / nyq_int, min(16800.0, nyq_int * 0.90) / nyq_int], btype="bandpass", output="sos")
        sos_lo = butter(2, [170.0 / nyq_int, 760.0 / nyq_int], btype="bandpass", output="sos")
        sos_air = butter(3, [6800.0 / nyq_int, min(17500.0, nyq_int * 0.90) / nyq_int], btype="bandpass", output="sos")

        # Scan pedal trajectory for fast downward closing crossings past g = 2.0 mm -> <= 0.0 mm
        armed = True
        char = float(np.clip(pedal_chick_character, 0.0, 1.2))
        for idx_scan in range(1, T_int):
            if g_arr[idx_scan] > 0.0028:
                armed = True
            if armed and dg_dt_arr[idx_scan] < -0.14 and g_arr[idx_scan] <= 0.0018:
                armed = False
                chick_events_detected += 1
                # Peak closing speed around this closure window
                w_end = min(T_int, idx_scan + int(0.030 * fs_int))
                v_close = float(np.clip(np.max(-dg_dt_arr[idx_scan:w_end]), 0.25, 2.2))
                vel_scale = (v_close / 0.85) ** 0.85

                # Progressive ~22 ms closure + ~95 ms tail exciter window
                win_len = min(T_int - idx_scan, int(0.140 * fs_int))
                t_loc = np.arange(win_len, dtype=np.float64) * dt

                # 1. Staggered tilted-rim micro-impacts across Nc rim points over 0..20 ms
                #    (progressive kiss -> full seat at ~18 ms, ZERO single-sample click!)
                raw_n = rng_ch.standard_normal(win_len)
                hf_scrape = sosfilt(sos_hf, raw_n)
                hf_scrape /= max(float(np.std(hf_scrape)), 1e-9)

                # Rising edge-kiss swoosh (0..18 ms) then crisp exponential decay (tau=22 ms)
                t_peak = 0.0175
                rise_env = np.where(t_loc < t_peak, np.power(t_loc / t_peak, 1.8), np.exp(-(t_loc - t_peak) / 0.022))

                assert chick_modal_force_t is not None
                for j_rim in range(Nc):
                    # Progressive arrival time around tilted circumference (0..18 ms) + small jitter
                    t_hit = (j_rim / max(Nc - 1, 1)) * 0.0165 + rng_ch.uniform(0.0, 0.0018)
                    dt_j = t_loc - t_hit
                    # Smooth 1.2 ms half-sine micro-seat pulse + rim-scrape noise excitation
                    pulse_j = np.where((dt_j >= 0.0) & (dt_j <= 0.0014), np.sin(math.pi * dt_j / 0.0014) ** 2, 0.0)
                    f_j = char * vel_scale * (14.0 * pulse_j + 6.5 * rise_env * np.maximum(0.0, hf_scrape))
                    chick_modal_force_t[idx_scan : idx_scan + win_len, j_rim] += f_j

                # 2. Empirical direct Pedal Chick acoustic components (strictly gated, zero at rest):
                #    (a) Low-mid trapped air-cushion thump (170-760 Hz) peaking at rim seat (~18 ms)
                #    (b) Crisp high-frequency air-escape metallic 'tsss-CHK' (6.8-17.5 kHz)
                raw_d1 = rng_ch.standard_normal(win_len)
                raw_d2 = rng_ch.standard_normal(win_len)
                lo_puff = sosfilt(sos_lo, raw_d1)
                lo_puff /= max(float(np.std(lo_puff)), 1e-9)
                air_chk = sosfilt(sos_air, raw_d2)
                air_chk /= max(float(np.std(air_chk)), 1e-9)

                lo_env = np.exp(-0.5 * ((t_loc - 0.018) / 0.0065) ** 2) * (1.0 - np.exp(-t_loc / 0.004))
                air_env = np.where(
                    t_loc < 0.0185,
                    np.power(t_loc / 0.0185, 2.1),
                    np.exp(-(t_loc - 0.0185) / 0.028),
                )
                assert chick_direct_out is not None
                chick_direct_out[idx_scan : idx_scan + win_len] += (
                    char * vel_scale * (0.0210 * lo_env * lo_puff + 0.0195 * air_env * air_chk)
                )

                # 3. Gently relax clamping over-damping during the 220 ms chick ring so T60 ~ 0.22-0.27 s
                assert chick_damp_relax is not None
                relax_len = min(T_int - idx_scan, int(0.240 * fs_int))
                t_rel = np.arange(relax_len, dtype=np.float64) * dt
                # Transitions from 0.55x clamping during closure/seat smoothly back to 1.0x
                relax_curve = 1.0 - 0.45 * np.exp(-t_rel / 0.085)
                chick_damp_relax[idx_scan : idx_scan + relax_len] = np.minimum(
                    chick_damp_relax[idx_scan : idx_scan + relax_len], relax_curve
                )

    open_shim_sig = np.zeros(T_int, dtype=np.float64)
    rng_open = np.random.default_rng(chick_seed + 77)
    top_hi_mask = b_top.frequencies_hz >= 4500.0
    if use_open_shim:
        nyq_int = 0.5 * fs_int
        sos_os = butter(3, [5500.0 / nyq_int, min(16800.0, nyq_int * 0.90) / nyq_int], btype="bandpass", output="sos")
        os_raw = sosfilt(sos_os, rng_open.standard_normal(T_int))
        open_shim_sig = os_raw / max(float(np.std(os_raw)), 1e-9)

    for n in range(T_int):
        # 1. Check new stick arrival
        while ev_ptr < len(ev_list) and ev_list[ev_ptr][0] <= n:
            _, ev = ev_list[ev_ptr]
            ev_ptr += 1
            phi_stick = b_top.spatial_response(ev.radius_norm, ev.angle_rad) * inv_rt_m_top
            q_t0 = -z_t.imag * inv_wd_t
            v_t0 = z_t.real + s_over_wd_t * z_t.imag
            w_imp = float(np.dot(phi_stick, q_t0))
            wdot_imp = float(np.dot(phi_stick, v_t0))
            v0 = sp.max_impact_velocity_m_s * (ev.velocity**sp.velocity_exponent)
            # Stick hits Top downward (-w direction toward Bottom! Wait: sign convention:
            # let +w be UPWARD for both cymbals. Stick moves DOWNWARD with v_s = -v0 toward Top!)
            x_s = w_imp
            v_s = -v0
            v_rel0 = max(v0 + wdot_imp, 0.2 * v0)
            K_H = _stick_stiffness_for_hardness(ev.stick_hardness, sp.contact_stiffness_base)
            mu_H = 0.75 * (1.0 - sp.restitution_coeff**2) / max(v_rel0, 0.05)
            stick_active = True
            stick_touched = False
            stick_steps_left = int(round(sp.max_contact_window_ms * 1e-3 * fs_int))

        g_n = float(g_arr[n])
        dg_n = float(dg_dt_arr[n])

        # Compute instantaneous displacements & velocities when needed (stick active OR gap < 3.5 mm)
        need_rim = (g_n < 0.0035) or (dg_n < -0.05)
        f_top_vec = None
        f_bot_vec = None

        if stick_active or need_rim:
            q_t = -z_t.imag * inv_wd_t
            v_t = z_t.real + s_over_wd_t * z_t.imag

        # 2. Unilateral stick-on-Top Hertz contact (+w = upward, stick presses downward: alpha = w_top - x_s > 0)
        f_stick = 0.0
        if stick_active:
            w_st = float(np.dot(phi_stick, q_t))
            wdot_st = float(np.dot(phi_stick, v_t))
            alpha_s = w_st - x_s
            alpha_s_dot = wdot_st - v_s
            if alpha_s > 0.0:
                f_raw = K_H * (alpha_s**1.5) * (1.0 + mu_H * alpha_s_dot)
                f_stick = f_raw if f_raw > 0.0 else 0.0
            if f_stick > 0.0:
                stick_touched = True
                if f_stick > peak_stick_force:
                    peak_stick_force = f_stick
                total_stick_impulse_ns += f_stick * dt
            if f_stick < min_stick_force:
                min_stick_force = f_stick
            # Stick feels upward reaction +f_stick; Top feels downward force -f_stick
            v_s = v_s + (f_stick / sp.stick_mass_kg) * dt
            x_s = x_s + v_s * dt
            stick_steps_left -= 1
            if (stick_touched and (x_s - w_st) > sp.clearance_m and v_s > wdot_st) or stick_steps_left <= 0:
                stick_active = False

        # 3. Multi-point unilateral inter-cymbal rim collision (+w = upward, Top is at w_top + g_n + tilt, Bottom is at w_bot)
        #    Penetration delta_j = w_bot,j - (w_top,j + g_n + tilt_j) > 0 => compression!
        f_rim_vec = None
        if need_rim:
            q_b = -z_b.imag * inv_wd_b
            v_b = z_b.real + s_over_wd_b * z_b.imag
            w_rim_t = Phi_rim_t @ q_t
            wdot_rim_t = Phi_rim_t @ v_t
            w_rim_b = Phi_rim_b @ q_b
            wdot_rim_b = Phi_rim_b @ v_b

            # Note: for static closed preload g_n < 0, subtract static equilibrium offset once clamped
            # so closed preload causes strong damping without unphysical perpetual DC ramp,
            # while dynamic closing velocity dg_n < 0 creates authentic Pedal Chick impulse!
            g_eff = max(g_n, 0.0)
            delta = w_rim_b - (w_rim_t + g_eff + rim_tilt_offset)
            # Dynamic closing velocity (dg_n < 0 means Top moving DOWN toward Bottom -> increases delta_dot!)
            delta_dot = wdot_rim_b - (wdot_rim_t + dg_n)

            # Pedal chick detection: fast closing crossing near zero gap
            # (In CY5.5 when pedal_chick_character > 0, progressive exciter replaces this single-sample spike!)
            if (not use_cy55_chick) and dg_n < -0.15 and g_n <= 0.0004 and not pedal_chick_triggered:
                # Inject localized progressive rim impact from pedal closure momentum
                chick_speed = min(abs(dg_n), 2.5)
                chick_delta = np.maximum(0.00018 * chick_speed - rim_tilt_offset * 0.4, 0.0)
                delta = np.maximum(delta, chick_delta)
                pedal_chick_triggered = True
            elif g_n > 0.002:
                pedal_chick_triggered = False

            pos = delta > 0.0
            if np.any(pos):
                f_rim = np.zeros(Nc, dtype=np.float64)
                d_pos = delta[pos]
                dd_pos = delta_dot[pos]
                # Strictly compression-only Hertz + viscous hysteresis (clamped safely for numerical stability)
                f_raw = p.rim_stiffness_k_hh * (d_pos**1.5) * np.maximum(0.0, 1.0 + p.rim_damping_coeff * dd_pos)
                f_raw = np.minimum(f_raw, 450.0)  # physical metal-yielding / contact-area saturation bound
                f_rim[pos] = f_raw
                # Track rim bounces & impulse
                newly_hit = (f_rim > 0.05) & (~rim_in_contact)
                total_rim_impacts += int(np.sum(newly_hit))
                rim_in_contact = f_rim > 0.05
                pk_r = float(np.max(f_rim))
                if pk_r > peak_rim_force:
                    peak_rim_force = pk_r
                mn_r = float(np.min(f_rim))
                if mn_r < min_rim_force:
                    min_rim_force = mn_r
                total_rim_impulse_ns += float(np.sum(f_rim)) * dt
                f_rim_vec = f_rim
            else:
                rim_in_contact[:] = False

            if f_rim_vec is None and use_cy55_chick and chick_modal_force_t is not None:
                cf_n = chick_modal_force_t[n]
                if np.any(cf_n > 0.0):
                    f_rim_vec = cf_n
                    pk_r = float(np.max(cf_n))
                    if pk_r > peak_rim_force:
                        peak_rim_force = pk_r
                    total_rim_impulse_ns += float(np.sum(cf_n)) * dt
            elif f_rim_vec is not None and use_cy55_chick and chick_modal_force_t is not None:
                cf_n = chick_modal_force_t[n]
                if np.any(cf_n > 0.0):
                    f_rim_vec = f_rim_vec + cf_n
                    total_rim_impulse_ns += float(np.sum(cf_n)) * dt

        # 4. Gap-dependent clamping friction + approximate air-cavity damping multiplier
        extra_damp = 0.0
        if g_n < g_air_scale:
            # Smooth air-cavity loss for g < 2 mm
            w_air = max(0.0, 1.0 - max(g_n, 0.0) / g_air_scale)
            extra_damp += p.air_cavity_damping_1_s * (w_air * w_air)
        if g_n < g_closed_scale:
            # Smooth metal-on-metal clamping damping as gap closes to <= 0
            clamp_frac = 1.0 / (1.0 + math.exp((g_n - 0.00005) / (0.25 * g_closed_scale)))
            relax_f = float(chick_damp_relax[n]) if (use_cy55_chick and chick_damp_relax is not None) else 1.0
            extra_damp += p.closed_extra_damping_1_s * clamp_frac * relax_f

        damp_mult = math.exp(-extra_damp * dt) if extra_damp > 0.0 else 1.0
        if n >= choke_idx:
            damp_mult *= choke_decay_mult

        # Optional CY5.5 subtle Open-Hi-Hat energy-conserving mode diffusion (only when wide open g > 5 mm)
        if use_open_shim and g_n > 0.005 and (n % 96 == 0):
            zt_rms = math.sqrt(float(np.dot(z_t.real, z_t.real) + np.dot(z_t.imag, z_t.imag)))
            if zt_rms > 1e-6:
                off = (n // 96) & 1
                npairs = (M_top - off) // 2
                ia = np.arange(off, off + 2 * npairs, 2)
                ib = ia + 1
                th_rot = (0.035 * float(open_shimmer) * min(1.0, zt_rms / 0.05)) * rng_open.standard_normal(npairs)
                cr, sr_v = np.cos(th_rot), np.sin(th_rot)
                za, zb = z_t[ia].copy(), z_t[ib].copy()
                z_t[ia] = cr * za - sr_v * zb
                z_t[ib] = sr_v * za + cr * zb

        # 5. Update Top & Bottom modal states (exact ZOH + gap/choke damping)
        if f_stick > 0.0 or f_rim_vec is not None:
            drive_t = np.zeros(M_top, dtype=np.float64)
            if f_stick > 0.0:
                drive_t -= phi_stick * f_stick
            if f_rim_vec is not None:
                drive_t += f_rim_vec @ Phi_rim_t  # +F_rim pushes Top upward
                drive_b = -(f_rim_vec @ Phi_rim_b)  # -F_rim pushes Bottom downward
                z_b = (a_b_base * damp_mult) * z_b + b_b_base * drive_b
            else:
                z_b = (a_b_base * damp_mult) * z_b
            z_t = (a_t_base * damp_mult) * z_t + b_t_base * drive_t
        else:
            z_t = (a_t_base * damp_mult) * z_t
            z_b = (a_b_base * damp_mult) * z_b

        # 6. Radiated acoustic sum (Top + Bottom + gated CY5.5 direct Chick / Open shimmer)
        y_t = float(np.dot(gt_re, z_t.real) - np.dot(gt_im, z_t.imag))
        y_b = float(np.dot(gb_re, z_b.real) - np.dot(gb_im, z_b.imag))
        y_tot = y_t + y_b
        if use_cy55_chick and chick_direct_out is not None and n < choke_idx:
            y_tot += float(chick_direct_out[n])
        if use_open_shim and g_n > 0.005 and n < choke_idx:
            ztr_hi = z_t.real[top_hi_mask]
            zti_hi = z_t.imag[top_hi_mask]
            zt_hi_rms = math.sqrt(float(np.dot(ztr_hi, ztr_hi) + np.dot(zti_hi, zti_hi)))
            if zt_hi_rms > 1e-6:
                y_tot += 0.0030 * float(open_shimmer) * min(1.2, zt_hi_rms / 0.03) * float(open_shim_sig[n])
        out_int[n] = y_tot

    # Anti-aliased downsample back to 48 kHz
    if ov > 1:
        audio = resample_poly(out_int, up=1, down=ov)[:n_samples] * p.output_gain
    else:
        audio = out_int * p.output_gain

    elapsed = time.perf_counter() - t0
    return {
        "audio": audio,
        "render_time_s": elapsed,
        "rtf": elapsed / max(duration_s, 1e-6),
        "diagnostics": {
            "min_stick_force_n": round(min_stick_force, 6),
            "min_rim_force_n": round(min_rim_force, 6),
            "peak_stick_force_n": round(peak_stick_force, 2),
            "peak_rim_force_n": round(peak_rim_force, 2),
            "total_rim_impacts": int(total_rim_impacts),
            "chick_events_detected": int(chick_events_detected),
            "pedal_chick_character": float(pedal_chick_character),
            "total_rim_impulse_ns": round(total_rim_impulse_ns, 5),
            "total_stick_impulse_ns": round(total_stick_impulse_ns, 5),
            "all_finite": bool(np.all(np.isfinite(audio))),
            "clipped": bool(np.max(np.abs(audio)) > 1.0),
        },
    }
