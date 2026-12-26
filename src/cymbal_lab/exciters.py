"""CY5.5 Unified Exciter System: Stick, Mallet, Brush, External Audio & Stochastic Noise.

Design goals:
- Independent composition: any CompiledCymbalArtifact (Ride, Crash, Hi-Hat top/bottom)
  can be excited by Stick, Mallet, Brush, External Audio, or Stochastic Noise.
- Clearly distinguishes physically grounded approximations from empirical/stochastic DSP:
  * Physically grounded:
      - Bidirectional Hertz + Hunt-Crossley Mallet contact (low stiffness, heavier felt/rubber
        head, higher hysteresis loss)
      - Spatial contact-area averaging across a multi-point patch (naturally low-pass filters
        high-wavenumber shell modes whose spatial wavelength is smaller than the mallet head)
      - Moving multi-point generalized modal forces with C0 linear block interpolation
        (zero block-boundary clicks during continuous Brush Sweep/Swirl)
  * Empirical / stochastic DSP approximations:
      - Lightweight smooth raised-cosine pulse Mallet mode (for Hertz vs pulse comparison)
      - Stochastic bristle micro-impact trains & multi-point band-limited scrape noise
      - Strictly gated direct wire-on-lathe-grooves acoustic friction mix (exact 0.0 when
        pressure == 0, silent input, or choked)
- Strictly deterministic via explicit Seed (SplitMix64 + NumPy PCG64).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
from scipy.signal import butter, sosfilt

from .bidirectional_strike import StrikeContactDiagnostic, _stick_stiffness_for_hardness
from .engine import CompiledCymbalArtifact
from .hihat import CompiledHiHatPair, PedalControlPoint, _eval_pedal_trajectory
from .stochastic import NoiseColor, StochasticConfig, _event_uniform, _generate_colored_noise
from .strike import StrikeEvent

ExciterKind = Literal["stick", "mallet", "brush", "external_audio", "stochastic_noise"]
MalletMode = Literal["hertz", "smooth_pulse"]
BrushGestureKind = Literal["tap", "slap", "sweep", "scrape", "swirl"]


def _splitmix64_unit(seed: int, event_index: int, param_tag: int) -> float:
    """Deterministic portable SplitMix64 draw in [0, 1) (reuses stochastic._event_uniform)."""
    return 0.5 * (_event_uniform(seed, event_index, param_tag) + 1.0)


# ---------------------------------------------------------------------------
# 1. Mallet Parameters & Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MalletParams:
    """Parameters for soft/medium/hard percussion mallet excitation.

    Physical parameters:
      - effective_mass_kg, contact_stiffness_k_h, contact_loss_restitution,
        contact_area_radius_norm, max_impact_velocity_m_s
    Empirical / lightweight comparison parameters:
      - contact_time_ms (used only in mode='smooth_pulse'), hardness
    """

    name: str = "soft_felt"
    hardness: float = 0.12
    effective_mass_kg: float = 0.036
    contact_stiffness_k_h: float = 1.6e5
    contact_time_ms: float = 6.5
    contact_loss_restitution: float = 0.40
    contact_area_radius_norm: float = 0.080
    contact_area_points: int = 5
    max_impact_velocity_m_s: float = 4.2
    velocity_exponent: float = 1.15
    mode: MalletMode = "hertz"
    substeps: int = 4
    max_contact_window_ms: float = 28.0
    clearance_m: float = 2.0e-4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MALLET_PRESETS: dict[str, MalletParams] = {
    "soft_felt": MalletParams(
        name="soft_felt",
        hardness=0.12,
        effective_mass_kg=0.032,
        contact_stiffness_k_h=8.5e5,
        contact_time_ms=3.3,
        contact_loss_restitution=0.40,
        contact_area_radius_norm=0.068,
        contact_area_points=5,
        max_impact_velocity_m_s=4.5,
    ),
    "medium_felt": MalletParams(
        name="medium_felt",
        hardness=0.32,
        effective_mass_kg=0.025,
        contact_stiffness_k_h=3.2e6,
        contact_time_ms=2.0,
        contact_loss_restitution=0.52,
        contact_area_radius_norm=0.044,
        contact_area_points=5,
        max_impact_velocity_m_s=4.8,
    ),
    "hard_rubber": MalletParams(
        name="hard_rubber",
        hardness=0.66,
        effective_mass_kg=0.020,
        contact_stiffness_k_h=1.5e7,
        contact_time_ms=1.05,
        contact_loss_restitution=0.68,
        contact_area_radius_norm=0.024,
        contact_area_points=5,
        max_impact_velocity_m_s=5.2,
    ),
}


def get_mallet_preset(name: str, mode: MalletMode = "hertz") -> MalletParams:
    if name not in MALLET_PRESETS:
        raise ValueError(f"Unknown mallet preset '{name}'. Available: {sorted(MALLET_PRESETS)}")
    p = MALLET_PRESETS[name]
    if p.mode == mode:
        return p
    return MalletParams(**{**p.to_dict(), "mode": mode})


def _mallet_patch_spatial_response(
    bank: Any,
    radius_norm: float,
    angle_rad: float,
    area_radius_norm: float,
    num_points: int = 5,
) -> np.ndarray:
    """Spatial averaging of modal shapes over a finite mallet contact footprint.

    Physically grounded approximation: a wide felt head averages modal deflection
    over its contact patch, naturally attenuating short-wavelength (high-frequency /
    high-nodal-diameter) modes without ad-hoc EQ.
    """
    if area_radius_norm <= 1e-4 or num_points <= 1:
        return bank.spatial_response(radius_norm, angle_rad)

    dr = float(area_radius_norm)
    # Angular span matching arc length dr at current radius
    r_safe = max(radius_norm, 0.16)
    dth = dr / r_safe
    offsets = [
        (0.0, 0.0, 0.40),
        (dr * 0.72, 0.0, 0.15),
        (-dr * 0.72, 0.0, 0.15),
        (0.0, dth * 0.72, 0.15),
        (0.0, -dth * 0.72, 0.15),
    ]
    if num_points >= 9:
        offsets = [
            (0.0, 0.0, 0.28),
            (dr * 0.7, 0.0, 0.10), (-dr * 0.7, 0.0, 0.10),
            (0.0, dth * 0.7, 0.10), (0.0, -dth * 0.7, 0.10),
            (dr * 0.5, dth * 0.5, 0.08), (dr * 0.5, -dth * 0.5, 0.08),
            (-dr * 0.5, dth * 0.5, 0.08), (-dr * 0.5, -dth * 0.5, 0.08),
        ]
    acc = np.zeros(bank.num_modes, dtype=np.float64)
    w_sum = 0.0
    for ro, tho, wt in offsets[: max(1, num_points)]:
        rc = float(np.clip(radius_norm + ro, 0.06, 0.99))
        acc += wt * bank.spatial_response(rc, angle_rad + tho)
        w_sum += wt
    return acc / max(w_sum, 1e-12)


def generate_mallet_roll_events(
    start_s: float = 0.04,
    roll_duration_s: float = 2.6,
    peak_time_frac: float = 0.68,
    hits_per_sec: float = 16.5,
    min_velocity: float = 0.14,
    peak_velocity: float = 0.88,
    end_velocity: float = 0.10,
    radius_norm: float = 0.86,
    mallet_hardness: float = 0.12,
    seed: int = 5510,
) -> list[StrikeEvent]:
    """Generate alternating L/R Mallet Roll / Cymbal Swell events with deterministic micro-jitter."""
    n_hits = max(4, int(round(roll_duration_s * hits_per_sec)))
    dt_hit = roll_duration_s / n_hits
    events: list[StrikeEvent] = []
    for k in range(n_hits):
        u = k / max(n_hits - 1, 1)
        # Smooth swell envelope: gradual crescendo to peak_time_frac, then smooth fade
        if u <= peak_time_frac:
            env = (u / max(peak_time_frac, 1e-6)) ** 1.45
            vel = min_velocity + (peak_velocity - min_velocity) * env
        else:
            env = (1.0 - (u - peak_time_frac) / max(1.0 - peak_time_frac, 1e-6)) ** 1.25
            vel = end_velocity + (peak_velocity - end_velocity) * env

        # Alternating left/right hands on opposite sides of cymbal bow/edge + subtle human micro-jitter
        jt = (_splitmix64_unit(seed, k, 1) - 0.5) * 0.008
        jr = (_splitmix64_unit(seed, k, 2) - 0.5) * 0.04
        jth = (_splitmix64_unit(seed, k, 3) - 0.5) * 0.22
        jv = 1.0 + (_splitmix64_unit(seed, k, 4) - 0.5) * 0.12

        base_angle = 0.45 if (k % 2 == 0) else (math.pi - 0.45)
        t_k = max(0.005, start_s + k * dt_hit + jt)
        r_k = float(np.clip(radius_norm + jr, 0.50, 0.96))
        v_k = float(np.clip(vel * jv, 0.05, 1.0))
        events.append(StrikeEvent(t_k, r_k, base_angle + jth, v_k, mallet_hardness, "edge" if r_k >= 0.82 else "bow"))
    events.sort(key=lambda e: e.time_s)
    return events


# ---------------------------------------------------------------------------
# 2. Brush Parameters, Gestures & Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BrushParams:
    """Parameters for wire-brush excitation (Tap, Slap, Sweep, Scrape, Swirl)."""

    brush_density: float = 0.72       # [0..1] micro-bristle impact & grain density
    wire_stiffness: float = 0.52      # [0..1] wire snap / high-frequency crispness
    pressure: float = 0.55            # [0..1] normal contact pressure (0.0 -> silent!)
    sweep_speed: float = 0.55         # [0..1] tangential glide speed across lathe grooves
    contact_spread_norm: float = 0.10 # normalized radial/angular fan footprint
    noise_color: NoiseColor = "band_limited"
    direct_scrape_mix: float = 0.22   # empirical direct wire-on-bronze acoustic friction (gated!)
    num_fan_points: int = 4           # independent spatial sub-clusters in wire fan
    control_block_samples: int = 64   # 1.33 ms C0 interpolation block (click-free!)
    seed: int = 5530

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BrushGesture:
    """Single brush gesture (discrete Tap/Slap or continuous Sweep/Scrape/Swirl)."""

    kind: BrushGestureKind
    start_s: float
    duration_s: float = 0.03          # Tap/Slap: 0.015-0.03s; Sweep/Scrape/Swirl: 0.15-2.0s
    r_start: float = 0.66
    theta_start: float = 0.2
    r_end: float = 0.84
    theta_end: float = 1.6
    velocity: float = 0.70            # [0..1] intensity / impact velocity
    pressure: float = 0.60            # [0..1] normal force during gesture (0 -> silent)
    sweep_speed: float = 0.55         # [0..1] tangential speed during Sweep/Scrape/Swirl
    fade_s: float = 0.025             # click-free onset/release ramp for continuous gestures

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExciterSpec:
    """Unified Exciter specification composable with any CymbalPresetSpec."""

    kind: ExciterKind = "stick"
    mallet: Optional[MalletParams] = None
    brush: Optional[BrushParams] = None
    stochastic: Optional[StochasticConfig] = None
    seed: int = 5500

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "mallet": self.mallet.to_dict() if self.mallet else None,
            "brush": self.brush.to_dict() if self.brush else None,
            "stochastic": self.stochastic.to_dict() if self.stochastic else None,
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# 3. Mallet Renderer (Bidirectional Hertz vs Lightweight Smooth Pulse)
# ---------------------------------------------------------------------------


def render_mallet_cymbal(
    artifact: CompiledCymbalArtifact,
    strike_events: Sequence[StrikeEvent],
    duration_s: float,
    mallet: Optional[MalletParams] = None,
    stochastic: Optional[StochasticConfig] = None,
    choke_time_s: Optional[float] = None,
    seed: int = 5510,
    sizzle: Optional[Any] = None,
) -> dict[str, Any]:
    """Render cymbal excited by a Mallet (Hertz contact or smooth pulse + area averaging).

    Supports:
    - Single hits, continuous Mallet Rolls, and expressive Cymbal Swells
    - Spatial contact-area averaging across mallet patch (physical HF attenuation)
    - Optional CY5.5 stochastic diffusion/drift (disabled by default for clean isolation)
    - Choke attenuation & strict silence at zero events
    """
    t0 = time.perf_counter()
    mp = mallet or get_mallet_preset("soft_felt")
    bank = artifact.bank_active
    spec = artifact.spec
    sr = artifact.sample_rate
    dt = 1.0 / sr
    n_samples = int(round(duration_s * sr))
    M = bank.num_modes

    if not strike_events:
        return {
            "audio": np.zeros(n_samples, dtype=np.float64),
            "render_time_s": round(time.perf_counter() - t0, 4),
            "rtf": 0.0,
            "exciter": mp.to_dict(),
            "contact_diagnostics": [],
            "diagnostics": {"all_finite": True, "clipped": False, "num_events": 0},
        }

    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma_0 = bank.decay_rates
    omega_d = np.sqrt(np.maximum(omega_0 * omega_0 - sigma_0 * sigma_0, 1e-6))
    poles_0 = -sigma_0 - 1j * omega_d
    a_0 = np.exp(poles_0 * dt)
    b_0 = (a_0 - 1.0) / poles_0
    gam_0 = bank.radiation_weights * (1.0 - 1j * (sigma_0 / omega_d))
    gam_re, gam_im = gam_0.real, gam_0.imag

    inv_rt_m = 1.0 / math.sqrt(artifact.shell_mass_kg)
    ref_imp = spec.strike_zones.reference_impulse_scale

    sorted_evs = sorted(list(enumerate(strike_events)), key=lambda x: x[1].time_s)
    strike_segments: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    diags: list[StrikeContactDiagnostic] = []

    if mp.mode == "smooth_pulse":
        # Lightweight smooth raised-cosine mallet pulse (empirical/lightweight baseline)
        # Contact time stretches slightly for softer velocities (Hertz scaling T ~ v^(-0.2))
        for orig_i, ev in sorted_evs:
            s0 = int(round(ev.time_s * sr))
            if s0 >= n_samples:
                continue
            v_clamped = float(np.clip(ev.velocity, 0.03, 1.0))
            tc_s = (mp.contact_time_ms * 1e-3) * (v_clamped ** -0.18)
            n_p = max(6, int(round(tc_s * sr)))
            t_p = np.linspace(0.0, 1.0, n_p, dtype=np.float64)
            # Smooth Hann^1.5 bell pulse -> steep HF rolloff, warm mallet attack
            shape = np.sin(math.pi * t_p) ** 2.2
            # Match physical impulse scale ~ m_eff * v0 * (1 + e) / ref_imp
            v0 = mp.max_impact_velocity_m_s * (v_clamped ** mp.velocity_exponent)
            target_imp = mp.effective_mass_kg * v0 * (1.0 + mp.contact_loss_restitution) * 0.62
            area = float(np.sum(shape)) * dt
            f_n = shape * (target_imp / max(area, 1e-12))
            f_scaled = f_n / ref_imp
            e0 = min(s0 + n_p, n_samples)
            phi_avg = _mallet_patch_spatial_response(
                bank, ev.radius_norm, ev.angle_rad, mp.contact_area_radius_norm, mp.contact_area_points
            )
            drv = phi_avg * bank.excitation_gains
            strike_segments.append((s0, e0, f_scaled[: e0 - s0], drv))
            diags.append(
                StrikeContactDiagnostic(
                    strike_index=orig_i, time_s=ev.time_s, zone=ev.position_name, velocity_param=ev.velocity,
                    approach_speed_m_s=v0, cymbal_disp_at_impact_mm=0.0, cymbal_vel_at_impact_m_s=0.0,
                    effective_rel_speed_m_s=v0, contact_duration_ms=tc_s * 1000.0,
                    peak_force_n=float(np.max(f_n)), total_impulse_ns=target_imp, num_contact_bounces=1,
                    rebound_speed_m_s=v0 * mp.contact_loss_restitution, min_force_n=0.0,
                )
            )
    else:
        # Physically grounded Bidirectional Hertz + Hunt-Crossley Mallet Contact
        # with continuous cymbal state tracking & spatial contact-area averaging!
        z_track = np.zeros(M, dtype=np.complex128)
        cursor = 0
        for ev_k, (orig_i, ev) in enumerate(sorted_evs):
            s0 = int(round(ev.time_s * sr))
            if s0 >= n_samples:
                continue
            if s0 > cursor:
                z_track = z_track * np.exp(poles_0 * ((s0 - cursor) * dt))
                cursor = s0
            next_s0 = int(round(sorted_evs[ev_k + 1][1].time_s * sr)) if ev_k + 1 < len(sorted_evs) else n_samples
            max_win = int(round(mp.max_contact_window_ms * 1e-3 * sr))
            win_end = min(cursor + max_win, next_s0, n_samples)
            sub = mp.substeps
            dt_sub = dt / sub
            a_sub = np.exp(poles_0 * dt_sub)
            b_sub = (a_sub - 1.0) / poles_0

            phi_avg = _mallet_patch_spatial_response(
                bank, ev.radius_norm, ev.angle_rad, mp.contact_area_radius_norm, mp.contact_area_points
            )
            phi_si = phi_avg * inv_rt_m
            q_cur = -z_track.imag / omega_d
            v_cur = z_track.real + (sigma_0 / omega_d) * z_track.imag
            w_imp = float(np.dot(phi_si, q_cur))
            wdot_imp = float(np.dot(phi_si, v_cur))

            v_clamped = float(np.clip(ev.velocity, 0.03, 1.0))
            v0 = mp.max_impact_velocity_m_s * (v_clamped ** mp.velocity_exponent)
            x_s, v_s = w_imp, v0
            v_rel0 = max(v0 - wdot_imp, 0.2 * v0)
            # Modulate base mallet stiffness gently if event stick_hardness deviates
            K_H = mp.contact_stiffness_k_h * (0.75 + 0.5 * float(np.clip(ev.stick_hardness, 0.0, 1.0)))
            mu_H = 0.75 * (1.0 - mp.contact_loss_restitution**2) / max(v_rel0, 0.05)

            f_48 = np.zeros(win_end - cursor, dtype=np.float64)
            peak_f, min_f, tot_imp = 0.0, 0.0, 0.0
            c_sub, bounces = 0, 0
            in_c, touched = False, False
            n_used = 0

            for loc in range(win_end - cursor):
                f_avg = 0.0
                for _ in range(sub):
                    q_cur = -z_track.imag / omega_d
                    v_cur = z_track.real + (sigma_0 / omega_d) * z_track.imag
                    w_s = float(np.dot(phi_si, q_cur))
                    wdot_s = float(np.dot(phi_si, v_cur))
                    alpha = x_s - w_s
                    alpha_dot = v_s - wdot_s
                    if alpha > 0.0:
                        f_raw = K_H * (alpha**1.5) * (1.0 + mu_H * alpha_dot)
                        f_c = f_raw if f_raw > 0.0 else 0.0
                    else:
                        f_c = 0.0
                    if f_c > 0.0:
                        c_sub += 1
                        touched = True
                        if not in_c:
                            bounces += 1
                        in_c = True
                        if f_c > peak_f:
                            peak_f = f_c
                        tot_imp += f_c * dt_sub
                    else:
                        in_c = False
                    if f_c < min_f:
                        min_f = f_c
                    v_s -= (f_c / mp.effective_mass_kg) * dt_sub
                    x_s += v_s * dt_sub
                    z_track = a_sub * z_track + (b_sub * phi_si) * f_c
                    f_avg += f_c
                f_48[loc] = (f_avg / sub) / ref_imp
                n_used = loc + 1
                if touched and (x_s - w_s) < -mp.clearance_m and v_s < wdot_s:
                    break

            drv = phi_avg * bank.excitation_gains
            strike_segments.append((cursor, cursor + n_used, f_48[:n_used], drv))
            diags.append(
                StrikeContactDiagnostic(
                    strike_index=orig_i, time_s=ev.time_s, zone=ev.position_name, velocity_param=ev.velocity,
                    approach_speed_m_s=v0, cymbal_disp_at_impact_mm=w_imp * 1000.0, cymbal_vel_at_impact_m_s=wdot_imp,
                    effective_rel_speed_m_s=v0 - wdot_imp, contact_duration_ms=c_sub * dt_sub * 1000.0,
                    peak_force_n=peak_f, total_impulse_ns=tot_imp, num_contact_bounces=bounces,
                    rebound_speed_m_s=-v_s, min_force_n=min_f,
                )
            )
            cursor += n_used

    # Step modal bank (with optional CY5.5 energy-conserving Givens diffusion & subtle shimmer on swells!)
    choke_idx = int(round(choke_time_s * sr)) if choke_time_s is not None else n_samples + 1
    choke_mult_sample = math.exp(-38.0 * dt)
    use_stoch = stochastic is not None and stochastic.enabled and stochastic.randomness > 1e-6
    diff_amt = (stochastic.modal_diffusion * stochastic.randomness) if (use_stoch and stochastic) else 0.0
    drift_amt = (stochastic.modal_drift * stochastic.randomness) if (use_stoch and stochastic) else 0.0
    shim_amt = (stochastic.shimmer * stochastic.randomness) if (use_stoch and stochastic) else 0.0

    rng_s = np.random.default_rng(stochastic.noise_seed if stochastic else seed)
    rng_i = np.random.default_rng(stochastic.instrument_seed if stochastic else (seed + 17))

    direct_shim = np.zeros(n_samples, dtype=np.float64)
    if shim_amt > 1e-9:
        nyq = 0.5 * sr
        sos_sh = butter(3, [4800.0 / nyq, min(15500.0, nyq * 0.92) / nyq], btype="bandpass", output="sos")
        sh_raw = sosfilt(sos_sh, rng_s.standard_normal(n_samples))
        direct_shim = sh_raw / max(float(np.std(sh_raw)), 1e-9)

    blk = 64
    n_blocks = (n_samples + blk - 1) // blk
    dt_blk = blk * dt
    ou_alpha = math.exp(-dt_blk / 0.35)
    ou_sigma = math.sqrt(max(0.0, 1.0 - ou_alpha * ou_alpha))
    u_freq = np.zeros(M, dtype=np.float64)
    hi_mask = bank.frequencies_hz >= 4000.0

    z = np.zeros(M, dtype=np.complex128)
    out = np.zeros(n_samples, dtype=np.float64)
    out_sizzle = np.zeros(n_samples, dtype=np.float64)
    e_ref = 0.12

    sizzle_active = sizzle is not None and bool(getattr(sizzle, "enabled", False)) and float(getattr(sizzle, "sizzle_amount", 0.0)) > 1e-6
    sizzle_proc = None
    if sizzle_active:
        from .sizzle import SizzleProcessor
        sizzle_proc = SizzleProcessor(bank, sr, n_samples, sizzle)
    sizzle_damp_mult = sizzle_proc.passive_damp_mult_sample if sizzle_proc is not None else 1.0

    for b_idx in range(n_blocks):
        s0 = b_idx * blk
        s1 = min(s0 + blk, n_samples)
        B = s1 - s0

        z_norm_sq = float(np.dot(z.real, z.real) + np.dot(z.imag, z.imag))
        z_rms = math.sqrt(z_norm_sq)

        if drift_amt > 1e-9:
            u_freq = ou_alpha * u_freq + ou_sigma * rng_i.standard_normal(M)
            df_rel = np.clip(drift_amt * 0.0012 * u_freq, -0.003, 0.003)
            p_cur = -sigma_0 - 1j * (omega_d * (1.0 + df_rel))
            a_cur = np.exp(p_cur * dt)
            b_cur = (a_cur - 1.0) / p_cur
        else:
            a_cur = a_0
            b_cur = b_0

        if diff_amt > 1e-9 and z_rms > 1e-7:
            amp_f = min(1.0, math.sqrt(z_rms / e_ref))
            off = b_idx & 1
            n_pairs = (M - off) // 2
            if n_pairs > 0:
                ia = np.arange(off, off + 2 * n_pairs, 2)
                ib = ia + 1
                th = (diff_amt * 0.045 * amp_f) * rng_s.standard_normal(n_pairs)
                cr, sr_v = np.cos(th), np.sin(th)
                za, zb = z[ia].copy(), z[ib].copy()
                z[ia] = cr * za - sr_v * zb
                z[ib] = sr_v * za + cr * zb

        F_blk: Optional[np.ndarray] = None
        for seg_s, seg_e, f_seg, drv in strike_segments:
            ov_s = max(s0, seg_s)
            ov_e = min(s1, seg_e)
            if ov_s < ov_e:
                if F_blk is None:
                    F_blk = np.zeros((B, M), dtype=np.float64)
                chunk_f = f_seg[ov_s - seg_s : ov_e - seg_s]
                F_blk[ov_s - s0 : ov_e - s0] += chunk_f[:, None] * drv[None, :]

        if sizzle_proc is not None:
            sz_re, sz_dir = sizzle_proc.process_block(b_idx, s0, s1, z, choked=(s0 >= choke_idx))
            out_sizzle[s0:s1] = sz_dir
            if sz_re is not None:
                if F_blk is None:
                    F_blk = np.zeros((B, M), dtype=np.float64)
                F_blk += sz_re[None, :]

        a_step = a_cur * sizzle_damp_mult if sizzle_proc is not None else a_cur
        in_choke = s1 > choke_idx
        if F_blk is None and not in_choke:
            for i in range(B):
                z = a_step * z
                out[s0 + i] = float(np.dot(gam_re, z.real) - np.dot(gam_im, z.imag))
        else:
            for i in range(B):
                mult = choke_mult_sample if (s0 + i) >= choke_idx else 1.0
                if F_blk is not None:
                    z = (a_step * mult) * z + b_cur * F_blk[i]
                else:
                    z = (a_step * mult) * z
                out[s0 + i] = float(np.dot(gam_re, z.real) - np.dot(gam_im, z.imag))

        if shim_amt > 1e-9 and z_norm_sq > 1e-14 and s0 < choke_idx and np.any(hi_mask):
            zr_hi = z.real[hi_mask]
            zi_hi = z.imag[hi_mask]
            z_hi_rms = math.sqrt(float(np.dot(zr_hi, zr_hi) + np.dot(zi_hi, zi_hi)))
            if z_hi_rms > 1e-7:
                out[s0:s1] += (0.0022 * shim_amt * min(1.4, z_hi_rms / (0.35 * e_ref))) * direct_shim[s0:s1]

    modal_sc = out * spec.musical.output_gain
    sizzle_sc = out_sizzle * spec.musical.output_gain
    audio = modal_sc + sizzle_sc
    elapsed = time.perf_counter() - t0
    res_m: dict[str, Any] = {
        "audio": audio,
        "render_time_s": round(elapsed, 4),
        "rtf": round(elapsed / max(duration_s, 1e-6), 4),
        "exciter": mp.to_dict(),
        "contact_diagnostics": [asdict(d) for d in diags],
        "diagnostics": {
            "all_finite": bool(np.all(np.isfinite(audio))),
            "clipped": bool(np.max(np.abs(audio)) > 1.0),
            "num_events": len(diags),
            "mean_contact_ms": round(float(np.mean([d.contact_duration_ms for d in diags])), 3) if diags else 0.0,
            "mean_peak_force_n": round(float(np.mean([d.peak_force_n for d in diags])), 2) if diags else 0.0,
            "min_force_n": float(min(d.min_force_n for d in diags)) if diags else 0.0,
        },
    }
    if sizzle_proc is not None:
        res_m["sizzle_diagnostics"] = sizzle_proc.diagnostics(
            float(np.sqrt(np.mean(modal_sc * modal_sc))),
            float(np.sqrt(np.mean(sizzle_sc * sizzle_sc))),
        )
    return res_m


# ---------------------------------------------------------------------------
# 4. Brush Renderer (Tap, Slap, Sweep, Scrape, Swirl — Click-Free!)
# ---------------------------------------------------------------------------


def _eval_brush_gesture_state(
    g: BrushGesture, t: float, bp: BrushParams
) -> tuple[float, float, float, float]:
    """Return (active_env, r_center, theta_center, speed_eff) at time t (strictly C1 smooth ramps!)."""
    if t < g.start_s or t > g.start_s + g.duration_s:
        return 0.0, g.r_start, g.theta_start, 0.0
    dur = max(g.duration_s, 1e-4)
    u = float(np.clip((t - g.start_s) / dur, 0.0, 1.0))
    p_eff = float(np.clip(g.pressure * bp.pressure * 1.65, 0.0, 1.0))
    if p_eff <= 1e-6:
        return 0.0, g.r_start, g.theta_start, 0.0

    if g.kind in ("tap", "slap"):
        # Smooth bell envelope for discrete tap/slap friction burst
        env = max(0.0, math.sin(math.pi * u)) ** 1.4
        return env * p_eff * g.velocity, g.r_start, g.theta_start, 0.35 + 0.45 * g.velocity

    # Continuous gestures: Sweep, Scrape, Swirl with smooth raised-cosine onset/offset (ZERO clicks!)
    fade_u = min(0.42, max(g.fade_s, 0.012) / dur)
    if u < fade_u:
        env = 0.5 * (1.0 - math.cos(math.pi * u / fade_u))
    elif u > 1.0 - fade_u:
        env = 0.5 * (1.0 - math.cos(math.pi * (1.0 - u) / fade_u))
    else:
        env = 1.0

    if g.kind == "swirl":
        # Continuous elliptical motion across the cymbal bow
        r_mid = 0.5 * (g.r_start + g.r_end)
        r_amp = max(0.06, 0.5 * abs(g.r_end - g.r_start))
        n_turns = max(0.75, dur * (0.9 + 1.1 * g.sweep_speed))
        phi = 2.0 * math.pi * n_turns * u
        r_c = float(np.clip(r_mid + r_amp * math.cos(phi), 0.28, 0.94))
        th_c = g.theta_start + phi
        # Natural gentle speed undulation around each swirl cycle
        spd = float(np.clip(g.sweep_speed * bp.sweep_speed * 1.5 * (0.78 + 0.22 * abs(math.sin(phi))), 0.05, 1.0))
        return env * p_eff * g.velocity, r_c, th_c, spd

    # Sweep or Scrape: smooth S-curve trajectory from (r_start, theta_start) -> (r_end, theta_end)
    s_u = 0.5 * (1.0 - math.cos(math.pi * u))
    r_c = float(np.clip(g.r_start + (g.r_end - g.r_start) * s_u, 0.24, 0.96))
    th_c = g.theta_start + (g.theta_end - g.theta_start) * s_u
    # Instantaneous normalized tangential speed peaks mid-sweep (sin(pi*u))
    spd_mod = 0.45 + 0.55 * math.sin(math.pi * u)
    spd = float(np.clip(g.sweep_speed * bp.sweep_speed * 1.6 * spd_mod, 0.05, 1.0))
    return env * p_eff * g.velocity, r_c, th_c, spd


def _build_brush_micro_impacts(
    gestures: Sequence[BrushGesture],
    bp: BrushParams,
    sr: int,
    n_samples: int,
) -> list[tuple[int, int, np.ndarray, float, float]]:
    """Generate stochastic bristle micro-impact pulse trains for Tap/Slap and Sweep/Scrape catches.

    Returns list of (start_idx, end_idx, force_waveform_scaled, radius_norm, angle_rad).
    Strictly deterministic from bp.seed!
    """
    dt = 1.0 / sr
    impacts: list[tuple[int, int, np.ndarray, float, float]] = []
    if bp.pressure <= 1e-6 or bp.brush_density <= 1e-6:
        return impacts

    # Wire stiffness controls micro-impact contact duration (0.28 ms stiff -> 0.85 ms soft)
    stiff = float(np.clip(bp.wire_stiffness, 0.0, 1.0))
    dens = float(np.clip(bp.brush_density, 0.0, 1.0))
    spread = float(np.clip(bp.contact_spread_norm, 0.02, 0.20))

    for g_idx, g in enumerate(gestures):
        if g.pressure <= 1e-6 or g.velocity <= 1e-6:
            continue
        if g.kind in ("tap", "slap"):
            n_wires = int(round((5 + 7 * dens) if g.kind == "tap" else (9 + 10 * dens)))
            span_s = 0.0042 if g.kind == "tap" else 0.0085
            base_amp = (18.0 if g.kind == "tap" else 28.0) * (g.velocity**1.25) * math.sqrt(max(g.pressure * bp.pressure, 0.05))
            norm_w = 1.0 / math.sqrt(max(n_wires, 1))

            for w_k in range(n_wires):
                u_t = _splitmix64_unit(bp.seed, g_idx * 1000 + w_k, 11)
                u_r = (_splitmix64_unit(bp.seed, g_idx * 1000 + w_k, 12) - 0.5) * 2.0
                u_th = (_splitmix64_unit(bp.seed, g_idx * 1000 + w_k, 13) - 0.5) * 2.0
                u_a = 0.55 + 0.90 * _splitmix64_unit(bp.seed, g_idx * 1000 + w_k, 14)

                # Slight clustering toward onset for crisp Jazz brush attack
                t_hit = g.start_s + span_s * (u_t**1.35)
                s0 = int(round(t_hit * sr))
                if s0 < 0 or s0 >= n_samples:
                    continue
                tc_s = (0.00080 - 0.00048 * stiff) * (0.8 + 0.4 * _splitmix64_unit(bp.seed, g_idx * 1000 + w_k, 15))
                n_p = max(4, int(round(tc_s * sr)))
                e0 = min(s0 + n_p, n_samples)
                tp = np.linspace(0.0, 1.0, n_p, dtype=np.float64)
                pulse = (np.sin(math.pi * tp) ** 1.6) * (base_amp * norm_w * u_a)
                r_w = float(np.clip(g.r_start + u_r * spread * 0.65, 0.14, 0.97))
                th_w = g.theta_start + u_th * (spread / max(r_w, 0.25))
                impacts.append((s0, e0, pulse[: e0 - s0], r_w, th_w))

            # Slap adds a gentle low-frequency palm/fan-body thump
            if g.kind == "slap":
                s0 = int(round(g.start_s * sr))
                n_b = max(12, int(round(0.0032 * sr)))
                e0 = min(s0 + n_b, n_samples)
                if s0 < n_samples:
                    tp = np.linspace(0.0, 1.0, n_b, dtype=np.float64)
                    body = (np.sin(math.pi * tp) ** 2.0) * (14.0 * g.velocity * math.sqrt(g.pressure * bp.pressure))
                    impacts.append((s0, e0, body[: e0 - s0], g.r_start, g.theta_start))
        else:
            # Continuous Sweep / Scrape / Swirl: stochastic micro-bristle catches on concentric lathe grooves!
            # Rate ~ 45..160 micro-catches/sec scaled by density * speed
            rate_hz = (35.0 + 115.0 * dens) * (0.4 + 0.8 * g.sweep_speed * bp.sweep_speed)
            if g.kind == "scrape":
                rate_hz *= 1.35
            n_catches = max(3, int(round(g.duration_s * rate_hz)))
            catch_scale = (9.5 if g.kind != "scrape" else 14.0) * (0.45 + 0.55 * stiff) / math.sqrt(max(rate_hz / 60.0, 1.0))

            for c_k in range(n_catches):
                u_t = _splitmix64_unit(bp.seed, g_idx * 10000 + c_k, 21)
                t_c = g.start_s + u_t * g.duration_s
                env_c, r_c, th_c, spd_c = _eval_brush_gesture_state(g, t_c, bp)
                if env_c <= 1e-4:
                    continue
                s0 = int(round(t_c * sr))
                if s0 < 0 or s0 >= n_samples:
                    continue
                u_r = (_splitmix64_unit(bp.seed, g_idx * 10000 + c_k, 22) - 0.5) * 2.0
                u_th = (_splitmix64_unit(bp.seed, g_idx * 10000 + c_k, 23) - 0.5) * 2.0
                u_a = 0.40 + 1.20 * _splitmix64_unit(bp.seed, g_idx * 10000 + c_k, 24)
                tc_s = 0.00045 - 0.00022 * stiff
                n_p = max(4, int(round(tc_s * sr)))
                e0 = min(s0 + n_p, n_samples)
                tp = np.linspace(0.0, 1.0, n_p, dtype=np.float64)
                pulse = (np.sin(math.pi * tp) ** 1.5) * (catch_scale * env_c * (0.4 + 0.8 * spd_c) * u_a)
                r_w = float(np.clip(r_c + u_r * spread * 0.7, 0.20, 0.97))
                th_w = th_c + u_th * (spread / max(r_w, 0.25))
                impacts.append((s0, e0, pulse[: e0 - s0], r_w, th_w))

    return impacts


def render_brush_cymbal(
    artifact: CompiledCymbalArtifact,
    gestures: Sequence[BrushGesture],
    duration_s: float,
    brush: Optional[BrushParams] = None,
    choke_time_s: Optional[float] = None,
    sizzle: Optional[Any] = None,
    modal_drift: float = 0.0,
) -> dict[str, Any]:
    """Render cymbal excited by a Wire Brush (Tap, Slap, Sweep, Scrape, Swirl).

    Combines:
    1. Stochastic micro-bristle impact trains across the brush fan footprint
    2. Continuous multi-point band-limited friction noise driving the modal resonator
       with C0 linear interpolation of moving spatial mode vectors (zero clicks!)
    3. Subtle pressure- and speed-gated direct metallic wire-scrape noise (zero at rest/choke!)
    """
    t0 = time.perf_counter()
    bp = brush or BrushParams()
    bank = artifact.bank_active
    spec = artifact.spec
    sr = artifact.sample_rate
    dt = 1.0 / sr
    n_samples = int(round(duration_s * sr))
    M = bank.num_modes

    if (not gestures) or bp.pressure <= 1e-6:
        return {
            "audio": np.zeros(n_samples, dtype=np.float64),
            "render_time_s": round(time.perf_counter() - t0, 4),
            "rtf": 0.0,
            "exciter": bp.to_dict(),
            "diagnostics": {
                "all_finite": True,
                "clipped": False,
                "num_gestures": len(gestures),
                "num_micro_impacts": 0,
                "direct_scrape_rms_ratio": 0.0,
            },
        }

    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma_0 = bank.decay_rates
    omega_d = np.sqrt(np.maximum(omega_0 * omega_0 - sigma_0 * sigma_0, 1e-6))
    poles_0 = -sigma_0 - 1j * omega_d
    a_0 = np.exp(poles_0 * dt)
    b_0 = (a_0 - 1.0) / poles_0
    gam_0 = bank.radiation_weights * (1.0 - 1j * (sigma_0 / omega_d))
    gam_re, gam_im = gam_0.real, gam_0.imag

    # 1. Pre-build stochastic bristle micro-impact segments (Tap/Slap + Sweep/Scrape catches)
    raw_impacts = _build_brush_micro_impacts(gestures, bp, sr, n_samples)
    # Pre-compute modal drive vectors for micro-impacts
    impact_segs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for s0, e0, f_w, r_w, th_w in raw_impacts:
        drv = bank.spatial_response(r_w, th_w) * bank.excitation_gains
        impact_segs.append((s0, e0, f_w, drv))

    # 2. Pre-generate deterministic multi-point continuous friction noise streams
    rng = np.random.default_rng(bp.seed + 303)
    n_fan = max(1, min(6, int(bp.num_fan_points)))
    stiff = float(np.clip(bp.wire_stiffness, 0.0, 1.0))
    # Wire stiffness tilts band balance toward crisp high-frequency metallic sweep
    band_gains = (0.12 * (1.0 - 0.5 * stiff), 0.55, 0.70 + 0.60 * stiff)
    fan_noise = np.zeros((n_fan, n_samples), dtype=np.float64)
    fan_scale = 1.0 / math.sqrt(n_fan)
    for p_i in range(n_fan):
        fan_noise[p_i] = _generate_colored_noise(n_samples, sr, bp.noise_color, band_gains, rng) * fan_scale

    # Direct wire-on-lathe-grooves acoustic friction stream (empirical, strictly gated!)
    nyq = 0.5 * sr
    f_lo_sc = 2600.0 + 1800.0 * stiff
    f_hi_sc = min(14500.0 + 3000.0 * stiff, nyq * 0.92)
    sos_sc = butter(3, [f_lo_sc / nyq, f_hi_sc / nyq], btype="bandpass", output="sos")
    direct_scrape_raw = sosfilt(sos_sc, rng.standard_normal(n_samples))
    direct_scrape_raw /= max(float(np.std(direct_scrape_raw)), 1e-9)

    # Spatial fan offsets relative to gesture center
    spread = float(np.clip(bp.contact_spread_norm, 0.02, 0.20))
    fan_r_off = np.linspace(-0.7 * spread, 0.7 * spread, n_fan) if n_fan > 1 else np.array([0.0])
    fan_th_off = np.linspace(-0.8 * spread, 0.8 * spread, n_fan) if n_fan > 1 else np.array([0.0])

    # 3. Block-stepped exact ZOH resonator with C0-interpolated moving spatial basis!
    blk = max(16, int(bp.control_block_samples))
    n_blocks = (n_samples + blk - 1) // blk
    choke_idx = int(round(choke_time_s * sr)) if choke_time_s is not None else n_samples + 1
    choke_mult_sample = math.exp(-38.0 * dt)

    # Index micro-impacts by start block for fast sparse lookup
    block_impacts: dict[int, list[int]] = {}
    for seg_idx, (s_i, e_i, _, _) in enumerate(impact_segs):
        for b_i in range(s_i // blk, (e_i - 1) // blk + 1):
            block_impacts.setdefault(b_i, []).append(seg_idx)

    # Compute continuous gesture envelope/trajectory at block boundaries (n_blocks + 1)
    # so spatial basis & envelope are linearly interpolated inside every block -> ZERO clicks!
    z = np.zeros(M, dtype=np.complex128)
    out_modal = np.zeros(n_samples, dtype=np.float64)
    out_direct = np.zeros(n_samples, dtype=np.float64)
    out_sizzle = np.zeros(n_samples, dtype=np.float64)

    sizzle_active = sizzle is not None and bool(getattr(sizzle, "enabled", False)) and float(getattr(sizzle, "sizzle_amount", 0.0)) > 1e-6
    sizzle_proc = None
    if sizzle_active:
        from .sizzle import SizzleProcessor
        sizzle_proc = SizzleProcessor(bank, sr, n_samples, sizzle)
    sizzle_damp_mult = sizzle_proc.passive_damp_mult_sample if sizzle_proc is not None else 1.0

    # Optional independent OU modal drift (0.0 default -> bit-exact unchanged!)
    drift_amt = float(np.clip(modal_drift, 0.0, 1.5))
    ou_alpha = math.exp(-(blk * dt) / 0.24)
    ou_sigma = math.sqrt(max(0.0, 1.0 - ou_alpha * ou_alpha))
    u_freq = np.zeros(M, dtype=np.float64)
    rng_drift = np.random.default_rng(bp.seed + 909)

    def _active_fan_drives_at_time(t_eval: float) -> tuple[float, float, Optional[np.ndarray]]:
        """Sum active continuous friction envelope, speed-weighted direct gain, and (P, M) spatial drives."""
        env_sum = 0.0
        dir_sum = 0.0
        r_acc = 0.0
        th_acc = 0.0
        w_acc = 0.0
        for g in gestures:
            ev_g, r_g, th_g, spd_g = _eval_brush_gesture_state(g, t_eval, bp)
            if ev_g > 1e-6:
                g_mult = 1.35 if g.kind == "scrape" else (0.75 if g.kind in ("tap", "slap") else 1.0)
                w_g = ev_g * (0.35 + 0.75 * spd_g) * g_mult
                env_sum += w_g
                dir_sum += ev_g * (0.25 + 0.85 * spd_g) * (1.25 if g.kind == "scrape" else 1.0)
                r_acc += r_g * w_g
                th_acc += th_g * w_g
                w_acc += w_g
        if w_acc <= 1e-7:
            return 0.0, 0.0, None
        r_m = float(np.clip(r_acc / w_acc, 0.18, 0.96))
        th_m = th_acc / w_acc
        D_mat = np.empty((n_fan, M), dtype=np.float64)
        r_safe = max(r_m, 0.25)
        for p_i in range(n_fan):
            rp = float(np.clip(r_m + fan_r_off[p_i], 0.12, 0.98))
            thp = th_m + fan_th_off[p_i] / r_safe
            D_mat[p_i] = bank.spatial_response(rp, thp) * bank.excitation_gains
        return env_sum, dir_sum, D_mat

    env_prev, dir_prev, D_prev = _active_fan_drives_at_time(0.0)
    # Friction drive gain calibrated to modal force scale so bronze cymbal sings clearly with subtle wire scrape!
    friction_force_scale = 8.5 * (0.55 + 0.60 * bp.brush_density)

    for b_idx in range(n_blocks):
        s0 = b_idx * blk
        s1 = min(s0 + blk, n_samples)
        B = s1 - s0
        env_next, dir_next, D_next = _active_fan_drives_at_time(s1 * dt)

        F_blk: Optional[np.ndarray] = None

        # (A) Micro-bristle impacts overlapping this block
        seg_list = block_impacts.get(b_idx)
        if seg_list:
            F_blk = np.zeros((B, M), dtype=np.float64)
            for seg_idx in seg_list:
                seg_s, seg_e, f_seg, drv = impact_segs[seg_idx]
                ov_s = max(s0, seg_s)
                ov_e = min(s1, seg_e)
                if ov_s < ov_e:
                    cf = f_seg[ov_s - seg_s : ov_e - seg_s]
                    F_blk[ov_s - s0 : ov_e - s0] += cf[:, None] * drv[None, :]

        # (B) Continuous friction noise excitation with C0 linear interpolation of moving spatial basis!
        if (env_prev > 1e-7 or env_next > 1e-7) and s0 < choke_idx:
            if F_blk is None:
                F_blk = np.zeros((B, M), dtype=np.float64)
            alpha = np.linspace(0.0, 1.0, B, endpoint=False, dtype=np.float64)
            env_t = env_prev * (1.0 - alpha) + env_next * alpha
            n_chunk = fan_noise[:, s0:s1]  # (P, B)
            if D_prev is not None and D_next is not None:
                # Smooth C0 spatial crossfade across moving trajectory!
                f0 = ((1.0 - alpha)[None, :] * env_t[None, :] * n_chunk).T @ D_prev
                f1 = (alpha[None, :] * env_t[None, :] * n_chunk).T @ D_next
                F_blk += friction_force_scale * (f0 + f1)
            elif D_prev is not None:
                F_blk += friction_force_scale * ((env_t[None, :] * n_chunk).T @ D_prev)
            elif D_next is not None:
                F_blk += friction_force_scale * ((env_t[None, :] * n_chunk).T @ D_next)

            # (C) Subtle direct metallic wire-on-lathe-grooves acoustic friction (strictly gated!)
            if bp.direct_scrape_mix > 1e-6:
                dir_t = dir_prev * (1.0 - alpha) + dir_next * alpha
                # Direct wire swish stays subtle (~15-35% RMS of modal ring) and exact 0.0 when lifted/choked!
                out_direct[s0:s1] = (0.0022 * bp.direct_scrape_mix * dir_t) * direct_scrape_raw[s0:s1]

        if sizzle_proc is not None:
            sz_re, sz_dir = sizzle_proc.process_block(b_idx, s0, s1, z, choked=(s0 >= choke_idx))
            out_sizzle[s0:s1] = sz_dir
            if sz_re is not None:
                if F_blk is None:
                    F_blk = np.zeros((B, M), dtype=np.float64)
                F_blk += sz_re[None, :]

        if drift_amt > 1e-9:
            u_freq = ou_alpha * u_freq + ou_sigma * rng_drift.standard_normal(M)
            df_rel = np.clip(drift_amt * 0.0014 * u_freq, -0.004, 0.004)
            p_cur = -sigma_0 - 1j * (omega_d * (1.0 + df_rel))
            a_cur = np.exp(p_cur * dt)
            b_cur = (a_cur - 1.0) / p_cur
        else:
            a_cur = a_0
            b_cur = b_0

        # Step modal bank
        a_step = a_cur * sizzle_damp_mult if sizzle_proc is not None else a_cur
        in_choke = s1 > choke_idx
        if F_blk is None and not in_choke:
            for i in range(B):
                z = a_step * z
                out_modal[s0 + i] = float(np.dot(gam_re, z.real) - np.dot(gam_im, z.imag))
        else:
            for i in range(B):
                mult = choke_mult_sample if (s0 + i) >= choke_idx else 1.0
                if F_blk is not None:
                    z = (a_step * mult) * z + b_cur * F_blk[i]
                else:
                    z = (a_step * mult) * z
                out_modal[s0 + i] = float(np.dot(gam_re, z.real) - np.dot(gam_im, z.imag))
            if in_choke:
                c_start = max(0, choke_idx - s0)
                if c_start < B:
                    t_c = np.arange(B - c_start, dtype=np.float64) * dt
                    out_direct[s0 + c_start : s1] *= np.exp(-42.0 * t_c)

        env_prev, dir_prev, D_prev = env_next, dir_next, D_next

    modal_sc = out_modal * spec.musical.output_gain
    direct_sc = out_direct * spec.musical.output_gain
    sizzle_sc = out_sizzle * spec.musical.output_gain
    audio = modal_sc + direct_sc + sizzle_sc
    elapsed = time.perf_counter() - t0
    m_rms = float(np.sqrt(np.mean(modal_sc * modal_sc)))
    d_rms = float(np.sqrt(np.mean(direct_sc * direct_sc)))
    sz_rms = float(np.sqrt(np.mean(sizzle_sc * sizzle_sc)))

    res_b: dict[str, Any] = {
        "audio": audio,
        "render_time_s": round(elapsed, 4),
        "rtf": round(elapsed / max(duration_s, 1e-6), 4),
        "exciter": bp.to_dict(),
        "diagnostics": {
            "all_finite": bool(np.all(np.isfinite(audio))),
            "clipped": bool(np.max(np.abs(audio)) > 1.0),
            "num_gestures": len(gestures),
            "num_micro_impacts": len(impact_segs),
            "direct_scrape_rms_ratio": round(d_rms / max(m_rms, 1e-12), 5),
        },
    }
    if sizzle_proc is not None:
        res_b["sizzle_diagnostics"] = sizzle_proc.diagnostics(m_rms, sz_rms)
    return res_b


# ---------------------------------------------------------------------------
# 5. Hi-Hat Brush Renderer (Reuses Compiled HiHatPairArtifact!)
# ---------------------------------------------------------------------------


def render_brush_hihat(
    pair: CompiledHiHatPair,
    gestures: Sequence[BrushGesture],
    pedal_points: Sequence[PedalControlPoint],
    duration_s: float,
    brush: Optional[BrushParams] = None,
    choke_time_s: Optional[float] = None,
) -> dict[str, Any]:
    """Render 14" Hi-Hat played with Wire Brushes across Closed / Half-Open / Open pedal trajectories.

    Reuses the compiled Top + Bottom Dual-Shell ModalBanks, gap-dependent clamping damping,
    air-cavity damping, and subtle half-open rim sizzle so Closed -> Half-Open -> Closed brush
    grooves work seamlessly with click-free C0 interpolation!
    """
    t0 = time.perf_counter()
    bp = brush or BrushParams(brush_density=0.78, wire_stiffness=0.58, pressure=0.58, direct_scrape_mix=0.25)
    p = pair.params
    b_top = pair.top.bank_active
    b_bot = pair.bottom.bank_active
    sr = pair.sample_rate
    dt = 1.0 / sr
    n_samples = int(round(duration_s * sr))
    M_top = b_top.num_modes
    M_bot = b_bot.num_modes

    if (not gestures) or bp.pressure <= 1e-6:
        return {
            "audio": np.zeros(n_samples, dtype=np.float64),
            "render_time_s": round(time.perf_counter() - t0, 4),
            "rtf": 0.0,
            "exciter": bp.to_dict(),
            "diagnostics": {"all_finite": True, "clipped": False, "num_gestures": len(gestures)},
        }

    # Modal poles & radiation
    w_t = 2.0 * math.pi * b_top.frequencies_hz
    s_t = b_top.decay_rates
    wd_t = np.sqrt(np.maximum(w_t * w_t - s_t * s_t, 1e-6))
    poles_t = -s_t - 1j * wd_t
    a_t = np.exp(poles_t * dt)
    b_t = (a_t - 1.0) / poles_t
    gam_t = b_top.radiation_weights * (1.0 - 1j * (s_t / wd_t))
    gt_re, gt_im = gam_t.real, gam_t.imag

    w_b = 2.0 * math.pi * b_bot.frequencies_hz
    s_b = b_bot.decay_rates
    wd_b = np.sqrt(np.maximum(w_b * w_b - s_b * s_b, 1e-6))
    poles_b = -s_b - 1j * wd_b
    a_b = np.exp(poles_b * dt)
    b_b = (a_b - 1.0) / poles_b
    gam_b = b_bot.radiation_weights * (1.0 - 1j * (s_b / wd_b))
    gb_re, gb_im = gam_b.real, gam_b.imag

    g_arr, _ = _eval_pedal_trajectory(list(pedal_points), n_samples, sr)
    g_air_scale = 0.0020
    g_closed_scale = 0.0005

    # Micro-impacts & fan friction noise
    raw_impacts = _build_brush_micro_impacts(gestures, bp, sr, n_samples)
    impact_segs: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for s0, e0, f_w, r_w, th_w in raw_impacts:
        drv_t = b_top.spatial_response(r_w, th_w) * b_top.excitation_gains
        # Sympathetic rim coupling transfers a fraction to bottom cymbal when gap is small
        drv_b = b_bot.spatial_response(min(0.95, r_w + 0.05), th_w) * b_bot.excitation_gains
        impact_segs.append((s0, e0, f_w, drv_t, drv_b))

    rng = np.random.default_rng(bp.seed + 707)
    n_fan = max(1, min(4, int(bp.num_fan_points)))
    stiff = float(np.clip(bp.wire_stiffness, 0.0, 1.0))
    band_gains = (0.08, 0.50, 0.85 + 0.55 * stiff)
    fan_noise = np.zeros((n_fan, n_samples), dtype=np.float64)
    for p_i in range(n_fan):
        fan_noise[p_i] = _generate_colored_noise(n_samples, sr, bp.noise_color, band_gains, rng) / math.sqrt(n_fan)

    nyq = 0.5 * sr
    sos_sc = butter(3, [3400.0 / nyq, min(16500.0, nyq * 0.92) / nyq], btype="bandpass", output="sos")
    direct_scrape_raw = sosfilt(sos_sc, rng.standard_normal(n_samples))
    direct_scrape_raw /= max(float(np.std(direct_scrape_raw)), 1e-9)

    # Half-open sizzle noise (subtle rim buzz when 0.08 mm <= gap <= 2.2 mm and cymbal vibrates!)
    sos_sz = butter(3, [5500.0 / nyq, min(17000.0, nyq * 0.92) / nyq], btype="bandpass", output="sos")
    sizzle_raw = sosfilt(sos_sz, rng.standard_normal(n_samples))
    sizzle_raw /= max(float(np.std(sizzle_raw)), 1e-9)

    spread = float(np.clip(bp.contact_spread_norm, 0.02, 0.16))
    fan_r_off = np.linspace(-0.6 * spread, 0.6 * spread, n_fan) if n_fan > 1 else np.array([0.0])
    fan_th_off = np.linspace(-0.7 * spread, 0.7 * spread, n_fan) if n_fan > 1 else np.array([0.0])

    blk = max(16, int(bp.control_block_samples))
    n_blocks = (n_samples + blk - 1) // blk
    choke_idx = int(round(choke_time_s * sr)) if choke_time_s is not None else n_samples + 1
    choke_mult_sample = math.exp(-42.0 * dt)

    block_impacts: dict[int, list[int]] = {}
    for seg_idx, (s_i, e_i, _, _, _) in enumerate(impact_segs):
        for b_i in range(s_i // blk, (e_i - 1) // blk + 1):
            block_impacts.setdefault(b_i, []).append(seg_idx)

    def _active_fan_drives(t_eval: float) -> tuple[float, float, Optional[np.ndarray]]:
        env_s, dir_s, r_a, th_a, w_a = 0.0, 0.0, 0.0, 0.0, 0.0
        for g in gestures:
            ev_g, r_g, th_g, spd_g = _eval_brush_gesture_state(g, t_eval, bp)
            if ev_g > 1e-6:
                w_g = ev_g * (0.35 + 0.75 * spd_g)
                env_s += w_g
                dir_s += ev_g * (0.30 + 0.80 * spd_g)
                r_a += r_g * w_g
                th_a += th_g * w_g
                w_a += w_g
        if w_a <= 1e-7:
            return 0.0, 0.0, None
        r_m = float(np.clip(r_a / w_a, 0.25, 0.95))
        th_m = th_a / w_a
        D_m = np.empty((n_fan, M_top), dtype=np.float64)
        for p_i in range(n_fan):
            rp = float(np.clip(r_m + fan_r_off[p_i], 0.16, 0.98))
            D_m[p_i] = b_top.spatial_response(rp, th_m + fan_th_off[p_i] / max(r_m, 0.25)) * b_top.excitation_gains
        return env_s, dir_s, D_m

    z_t = np.zeros(M_top, dtype=np.complex128)
    z_b = np.zeros(M_bot, dtype=np.complex128)
    out = np.zeros(n_samples, dtype=np.float64)
    env_prev, dir_prev, D_prev = _active_fan_drives(0.0)
    friction_scale = 9.5 * (0.55 + 0.60 * bp.brush_density)

    for b_idx in range(n_blocks):
        s0 = b_idx * blk
        s1 = min(s0 + blk, n_samples)
        B = s1 - s0
        env_next, dir_next, D_next = _active_fan_drives(s1 * dt)
        g_mid = float(g_arr[min(s0 + B // 2, n_samples - 1)])

        # Gap-dependent clamping & air-cavity damping (identical physics to hihat.py!)
        extra_damp = 0.0
        if g_mid < g_air_scale:
            w_air = max(0.0, 1.0 - max(g_mid, 0.0) / g_air_scale)
            extra_damp += p.air_cavity_damping_1_s * (w_air * w_air)
        if g_mid < g_closed_scale:
            clamp_f = 1.0 / (1.0 + math.exp((g_mid - 0.00005) / (0.25 * g_closed_scale)))
            extra_damp += p.closed_extra_damping_1_s * clamp_f
        damp_mult = math.exp(-extra_damp * dt) if extra_damp > 0.0 else 1.0
        a_t_blk = a_t * damp_mult
        a_b_blk = a_b * damp_mult

        # Bottom cymbal sympathetic coupling ratio (strongest when rim-to-rim closed/half-open)
        bot_couple = 0.42 if g_mid < 0.0012 else (0.18 if g_mid < 0.003 else 0.02)

        F_t: Optional[np.ndarray] = None
        F_b: Optional[np.ndarray] = None
        seg_list = block_impacts.get(b_idx)
        if seg_list:
            F_t = np.zeros((B, M_top), dtype=np.float64)
            F_b = np.zeros((B, M_bot), dtype=np.float64)
            for seg_idx in seg_list:
                seg_s, seg_e, f_seg, drv_t, drv_b = impact_segs[seg_idx]
                ov_s, ov_e = max(s0, seg_s), min(s1, seg_e)
                if ov_s < ov_e:
                    cf = f_seg[ov_s - seg_s : ov_e - seg_s]
                    F_t[ov_s - s0 : ov_e - s0] += cf[:, None] * drv_t[None, :]
                    if bot_couple > 0.01:
                        F_b[ov_s - s0 : ov_e - s0] += (bot_couple * cf)[:, None] * drv_b[None, :]

        dir_chunk = np.zeros(B, dtype=np.float64)
        if (env_prev > 1e-7 or env_next > 1e-7) and s0 < choke_idx:
            if F_t is None:
                F_t = np.zeros((B, M_top), dtype=np.float64)
            alpha = np.linspace(0.0, 1.0, B, endpoint=False, dtype=np.float64)
            env_t = env_prev * (1.0 - alpha) + env_next * alpha
            n_chunk = fan_noise[:, s0:s1]
            if D_prev is not None and D_next is not None:
                F_t += friction_scale * (
                    (((1.0 - alpha)[None, :] * env_t[None, :] * n_chunk).T @ D_prev)
                    + ((alpha[None, :] * env_t[None, :] * n_chunk).T @ D_next)
                )
            elif D_prev is not None:
                F_t += friction_scale * ((env_t[None, :] * n_chunk).T @ D_prev)
            elif D_next is not None:
                F_t += friction_scale * ((env_t[None, :] * n_chunk).T @ D_next)
            if bp.direct_scrape_mix > 1e-6:
                dir_t = dir_prev * (1.0 - alpha) + dir_next * alpha
                dir_chunk = (0.0032 * bp.direct_scrape_mix * dir_t) * direct_scrape_raw[s0:s1]

        # Half-open rim sizzle factor (peaks around gap ~ 0.45 mm)
        sizzle_w = 0.0
        if 0.00005 <= g_mid <= 0.0022 and s0 < choke_idx:
            sizzle_w = math.exp(-0.5 * ((g_mid - 0.00055) / 0.00055) ** 2)

        in_choke = s1 > choke_idx
        for i in range(B):
            cm = choke_mult_sample if (s0 + i) >= choke_idx else 1.0
            if F_t is not None:
                z_t = (a_t_blk * cm) * z_t + b_t * F_t[i]
            else:
                z_t = (a_t_blk * cm) * z_t
            if F_b is not None:
                z_b = (a_b_blk * cm) * z_b + b_b * F_b[i]
            else:
                z_b = (a_b_blk * cm) * z_b
            y = float(np.dot(gt_re, z_t.real) - np.dot(gt_im, z_t.imag)) + float(np.dot(gb_re, z_b.real) - np.dot(gb_im, z_b.imag))
            out[s0 + i] = y + dir_chunk[i]

        if sizzle_w > 0.02:
            zt_rms = math.sqrt(float(np.dot(z_t.real, z_t.real) + np.dot(z_t.imag, z_t.imag)))
            if zt_rms > 1e-6:
                out[s0:s1] += (0.012 * sizzle_w * min(1.0, zt_rms / 0.04)) * sizzle_raw[s0:s1]

        env_prev, dir_prev, D_prev = env_next, dir_next, D_next

    audio = out * p.output_gain
    elapsed = time.perf_counter() - t0
    return {
        "audio": audio,
        "render_time_s": round(elapsed, 4),
        "rtf": round(elapsed / max(duration_s, 1e-6), 4),
        "exciter": bp.to_dict(),
        "diagnostics": {
            "all_finite": bool(np.all(np.isfinite(audio))),
            "clipped": bool(np.max(np.abs(audio)) > 1.0),
            "num_gestures": len(gestures),
            "num_micro_impacts": len(impact_segs),
        },
    }
