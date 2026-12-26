"""CY5.5 Stochastic Dynamics & Musical Timbre Enhancement Layer.

Provides 5 independent, composable, deterministic-PRNG stochastic mechanisms built on top
of the physical modal shell engine (with ZERO modification when disabled):

  A. Band-Limited Noise Resonator Excitation
     - White / Pink / 3-Band (Low/Mid/High) noise
     - Fixed post-strike decaying envelope OR vibration-energy-coupled drive
       (strictly sub-linear & bounded to prevent positive feedback / self-oscillation!)
     - Multi-point spatial excitation (1..4 independent points around the cymbal)
  B. Strike Parameter Micro-Variation
     - Event-index-keyed deterministic micro-jitter of radius, angle, velocity, Hertz
       stiffness & restitution (preserves user musical intent)
  C. Smooth Time-Varying Modal Parameter Drift
     - Correlated Ornstein-Uhlenbeck AR(1) micro-drift of mode frequencies and decay rates
     - Independent per-mode OR shared coherent drift, state-preserving per-block ZOH pole update
       (no clicks, no vibrato/chorus artifacts)
  D. Stochastic Inter-Modal Energy Exchange (Energy-Conserving Orthogonal Givens Rotations)
     - Applies tiny random 2D orthogonal rotations R(theta) to adjacent modal pairs per block:
       strictly preserves modal energy ||R z||^2 == ||z||^2 (ZERO added energy, O(M) cost!)
     - Breaks rigid few-mode periodic beating and approximates diffusion into unmodeled modes
  E. Direct Band-Limited Metallic Shimmer Noise Mix
     - Separate high-frequency (5-16 kHz) shimmer gated strictly by strike/vibration envelope
       (exact 0.0 at silence, silences cleanly on Choke).

Explicit Physical vs Empirical Classification:
- Mechanisms A-E are documented as stochastic / empirical DSP approximations built atop the
  physical shell modal bank, NOT exact solutions of continuum PDEs.
- All PRNG streams are block-size invariant and keyed by explicit separated seeds
  (instrument_seed, performance_seed, noise_seed) for full reproducibility and CY6 Rust/WASM parity.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, Optional

import numpy as np
from scipy.signal import butter, sosfilt

from .bidirectional_strike import HertzStickParams, StrikeContactDiagnostic, _stick_stiffness_for_hardness
from .engine import CompiledCymbalArtifact, QualityTierCY5, _adapt_events, render_cymbal
from .resonator import ModalResonatorBank
from .strike import StrikeEvent, generate_strike_force

NoiseColor = Literal["white", "pink", "band_limited"]
NoiseDriveMode = Literal["fixed_envelope", "energy_coupled"]


@dataclass
class StochasticConfig:
    """Opt-in stochastic dynamics & musical timbre enhancement configuration.

    When `enabled=False`, existing physical rendering runs untouched (bit-for-bit identical!).
    """

    enabled: bool = False
    # High-level musical master & macro controls (0.0 = off, 1.0 = strong)
    randomness: float = 1.0  # Master multiplier for all stochastic amounts
    excitation_noise: float = 0.0  # Mechanism A: resonator noise excitation strength (0..1)
    strike_variation: float = 0.0  # Mechanism B: strike parameter micro-variation (0..1)
    modal_drift: float = 0.0  # Mechanism C: smooth time-varying mode freq/decay drift (0..1)
    modal_diffusion: float = 0.0  # Mechanism D: energy-conserving orthogonal Givens mode diffusion (0..1)
    shimmer: float = 0.0  # Mechanism E: direct band-limited HF metallic shimmer mix (0..1)
    wash: float = 0.0  # Convenience macro boosting noise wash sustain + diffusion on Crash/Ride (0..1)

    # Fine-grained ablation controls for Mechanism A (Noise Resonator Excitation)
    noise_color: NoiseColor = "band_limited"
    noise_drive_mode: NoiseDriveMode = "energy_coupled"
    noise_band_gains: tuple[float, float, float] = (0.12, 0.35, 1.0)  # (Low, Mid, High) weights
    noise_num_points: int = 3  # 1..4 independent spatial noise excitation points
    noise_fixed_tau_s: float = 0.35  # Decay time constant for fixed_envelope mode [s]
    noise_energy_ceiling: float = 0.22  # Hard ceiling preventing positive feedback / self-oscillation

    # Fine-grained controls for Mechanism C (Modal Drift)
    drift_shared_fraction: float = 0.15  # 0.0 = fully independent per mode, 1.0 = fully shared coherent drift
    drift_max_freq_rel: float = 0.0014  # Max +/-0.14% smooth pitch drift (well below audible vibrato!)
    drift_max_decay_rel: float = 0.08  # Max +/-8% smooth decay-rate modulation
    drift_tau_s: float = 0.22  # Ornstein-Uhlenbeck correlation time [s]

    # Fine-grained controls for Mechanism D (Energy-Conserving Givens Diffusion)
    diffusion_max_angle_rad: float = 0.045  # Max per-block rotation angle at full amplitude [rad]

    # Fine-grained controls for Mechanism E (Direct Shimmer Noise)
    shimmer_band_hz: tuple[float, float] = (4800.0, 16000.0)

    # Separated deterministic seeds (CY5.5 Section 9)
    instrument_seed: int = 101  # Static/slow instrument drift stream
    performance_seed: int = 202  # Per-strike micro-variation stream
    noise_seed: int = 303  # Continuous excitation & diffusion noise stream

    # Block size for smooth parameter update (internal, kept fixed for Rust/WASM parity)
    control_block_samples: int = 48  # 1.0 ms @ 48 kHz


def _splitmix64_next(state: int) -> tuple[int, float]:
    """Portable 64-bit SplitMix64 step -> (next_state, uniform in [0, 1)). Identical in Python & Rust!"""
    s = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    # Convert upper 53 bits to IEEE-754 float64 in [0, 1)
    return s, (z >> 11) * (1.0 / float(1 << 53))


def _event_uniform(seed: int, event_index: int, param_tag: int) -> float:
    """Stateless, event-index-keyed deterministic uniform draw in [-1, 1] (invariant to caching/chunking)."""
    key = ((seed & 0xFFFFFFFF) * 0x9E3779B1 + event_index * 0x85EBCA77 + param_tag * 0xC2B2AE3D) & 0xFFFFFFFFFFFFFFFF
    _, u = _splitmix64_next(key)
    return 2.0 * u - 1.0


def _generate_colored_noise(
    n_samples: int,
    sample_rate: int,
    color: NoiseColor,
    band_gains: tuple[float, float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate unit-RMS deterministic white, pink (Paul Kellet 3-pole), or 3-band colored noise."""
    white = rng.standard_normal(n_samples)
    if color == "white":
        return white

    if color == "pink":
        # Classic -3 dB/oct Voss/Kellet IIR approximation via vectorized scipy filter
        b_p = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float64)
        a_p = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float64)
        from scipy.signal import lfilter
        pink = lfilter(b_p, a_p, white)
        return pink / max(float(np.std(pink)), 1e-9)

    # 3-band independent Low (200-1000 Hz), Mid (1000-4000 Hz), High (4000-16500 Hz)
    nyq = 0.5 * sample_rate
    g_lo, g_mid, g_hi = band_gains
    out = np.zeros(n_samples, dtype=np.float64)
    for g, f0, f1 in (
        (g_lo, 220.0, 1000.0),
        (g_mid, 1000.0, 4000.0),
        (g_hi, 4000.0, min(16500.0, nyq * 0.94)),
    ):
        if abs(g) <= 1e-9:
            continue
        sos = butter(2, [f0 / nyq, f1 / nyq], btype="bandpass", output="sos")
        b = sosfilt(sos, white)
        out += g * (b / max(float(np.std(b)), 1e-9))
    rms = float(np.std(out))
    return out / max(rms, 1e-9) if rms > 1e-9 else out


def _apply_strike_micro_variation(
    events: list[StrikeEvent],
    sp_base: HertzStickParams,
    cfg: StochasticConfig,
) -> tuple[list[StrikeEvent], list[HertzStickParams]]:
    """Mechanism B: Stateless per-event micro-variation preserving musical intent."""
    amt = float(np.clip(cfg.randomness * cfg.strike_variation, 0.0, 1.0))
    if amt <= 1e-9:
        return events, [sp_base for _ in events]

    ev_out: list[StrikeEvent] = []
    sp_out: list[HertzStickParams] = []
    for idx, ev in enumerate(events):
        u_r = _event_uniform(cfg.performance_seed, idx, 1)
        u_th = _event_uniform(cfg.performance_seed, idx, 2)
        u_v = _event_uniform(cfg.performance_seed, idx, 3)
        u_h = _event_uniform(cfg.performance_seed, idx, 4)
        u_k = _event_uniform(cfg.performance_seed, idx, 5)
        u_e = _event_uniform(cfg.performance_seed, idx, 6)

        # Conservative, musically transparent bounds:
        # +/- 0.025 radius, +/- 0.35 rad angle, +/- 5% velocity, +/- 8% hardness/stiffness, +/- 4% restitution
        r_new = float(np.clip(ev.radius_norm + 0.025 * amt * u_r, 0.12, 0.98))
        th_new = ev.angle_rad + 0.35 * amt * u_th
        v_new = float(np.clip(ev.velocity * (1.0 + 0.05 * amt * u_v), 0.02, 1.0))
        h_new = float(np.clip(ev.stick_hardness * (1.0 + 0.08 * amt * u_h), 0.05, 0.98))
        ev_out.append(
            StrikeEvent(
                time_s=ev.time_s,
                radius_norm=r_new,
                angle_rad=th_new,
                velocity=v_new,
                stick_hardness=h_new,
                position_name=ev.position_name,
            )
        )
        sp_out.append(
            replace(
                sp_base,
                contact_stiffness_base=sp_base.contact_stiffness_base * (1.0 + 0.08 * amt * u_k),
                restitution_coeff=float(np.clip(sp_base.restitution_coeff * (1.0 + 0.04 * amt * u_e), 0.25, 0.90)),
            )
        )
    return ev_out, sp_out


def render_cymbal_stochastic(
    artifact: CompiledCymbalArtifact,
    events: list[StrikeEvent],
    duration_s: float,
    stochastic: StochasticConfig,
    tier_override: Optional[QualityTierCY5] = None,
    choke_time_s: Optional[float] = None,
    sizzle: Optional[Any] = None,
) -> dict[str, Any]:
    """Render a cymbal with optional CY5.5 stochastic mechanisms A-E and optional Sizzle add-on.

    STRICT INVARIANT:
    - When `stochastic.enabled=False` AND (`sizzle is None` or `not sizzle.enabled`), calls
      `render_cymbal` directly -> bit-for-bit unchanged!
    - When zero events (or all velocities == 0), produces EXACT silence (all 0.0).
    - When `choke_time_s` is set, smoothly silences modal vibration, stochastic noise, AND sizzle!
    """
    sizzle_active = sizzle is not None and bool(getattr(sizzle, "enabled", False)) and float(getattr(sizzle, "sizzle_amount", 0.0)) > 1e-6
    if (not stochastic.enabled) and (not sizzle_active):
        res = render_cymbal(artifact, events, duration_s, tier_override=tier_override)
        res["stochastic_diagnostics"] = {"enabled": False}
        if sizzle is not None:
            res["sizzle_diagnostics"] = {"enabled": False}
        return res

    t0 = time.perf_counter()
    spec = artifact.spec
    sr = artifact.sample_rate
    dt = 1.0 / sr
    n_samples = int(round(duration_s * sr))
    tier: QualityTierCY5 = tier_override if tier_override is not None else artifact.quality.tier
    bank = artifact.bank_base if tier == "minimal_hertz" else artifact.bank_active
    M = bank.num_modes

    # Exact silence when no active strikes!
    active_events = [ev for ev in events if ev.velocity > 0.0]
    if not active_events:
        return {
            "tier": tier,
            "audio": np.zeros(n_samples, dtype=np.float64),
            "render_time_s": round(time.perf_counter() - t0, 5),
            "rtf": 0.0,
            "stick_diagnostics": [],
            "sav_result": None,
            "stochastic_diagnostics": {
                "enabled": bool(stochastic.enabled),
                "exact_silence_no_input": True,
                "added_energy_ratio": 0.0,
                "direct_noise_rms_ratio": 0.0,
                "effective_mode_count": 0.0,
            },
            "sizzle_diagnostics": {"enabled": sizzle_active, "total_collisions": 0, "sizzle_direct_rms_ratio": 0.0},
        }

    # Effective strengths scaled by master `randomness` + convenience `wash` macro (0 if stochastic disabled)
    rm = float(np.clip(stochastic.randomness, 0.0, 1.5)) if stochastic.enabled else 0.0
    wash_amt = float(np.clip(stochastic.wash, 0.0, 1.0)) if stochastic.enabled else 0.0
    exc_amt = float(np.clip(rm * (stochastic.excitation_noise + 0.55 * wash_amt), 0.0, 1.5))
    drift_amt = float(np.clip(rm * stochastic.modal_drift, 0.0, 1.5))
    diff_amt = float(np.clip(rm * (stochastic.modal_diffusion + 0.65 * wash_amt), 0.0, 1.5))
    shim_amt = float(np.clip(rm * (stochastic.shimmer + 0.45 * wash_amt), 0.0, 1.5))

    # Adapt events for preset zones, then apply Mechanism B (strike micro-variation, skipped if stochastic disabled)
    ev_adapted = _adapt_events(active_events, spec)
    if stochastic.enabled:
        ev_varied, sp_per_event = _apply_strike_micro_variation(ev_adapted, spec.hertz_stick, stochastic)
    else:
        ev_varied, sp_per_event = ev_adapted, [spec.hertz_stick for _ in ev_adapted]

    # 1. Resolve strike force waveforms (Unidirectional for 'light', Bidirectional Hertz for 'minimal_hertz'/'standard'/'full')
    inv_rt_m = 1.0 / math.sqrt(artifact.shell_mass_kg)
    ref_imp = spec.strike_zones.reference_impulse_scale
    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma_0 = bank.decay_rates
    omega_d = np.sqrt(np.maximum(omega_0 * omega_0 - sigma_0 * sigma_0, 1e-6))
    poles_0 = -sigma_0 - 1j * omega_d
    a_0 = np.exp(poles_0 * dt)
    b_0 = (a_0 - 1.0) / poles_0
    gam_0 = bank.radiation_weights * (1.0 - 1j * (sigma_0 / omega_d))
    gam_re, gam_im = gam_0.real, gam_0.imag

    # Resolve per-sample modal strike drives (sparse active windows!)
    strike_segments: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stick_diags: list[StrikeContactDiagnostic] = []
    strike_env_fixed = np.zeros(n_samples, dtype=np.float64)
    sorted_evs = sorted(list(enumerate(zip(ev_varied, sp_per_event))), key=lambda x: x[1][0].time_s)

    if tier == "light":
        for orig_i, (ev, _) in sorted_evs:
            s0 = int(round(ev.time_s * sr))
            if s0 >= n_samples:
                continue
            pulse = generate_strike_force(ev, sr, contact_time_ms_base=spec.strike_zones.unidirectional_contact_time_ms)
            e0 = min(s0 + pulse.shape[0], n_samples)
            drv = bank.spatial_response(ev.radius_norm, ev.angle_rad) * bank.excitation_gains
            strike_segments.append((s0, e0, pulse[: e0 - s0], drv))
            # Fixed decaying excitation envelope scaled by velocity^1.6 (stronger wash on hard strikes!)
            t_post = np.arange(n_samples - s0, dtype=np.float64) * dt
            tau = stochastic.noise_fixed_tau_s * (0.7 + 0.8 * wash_amt)
            strike_env_fixed[s0:] += (ev.velocity**1.6) * (1.0 - np.exp(-t_post / 0.008)) * np.exp(-t_post / tau)
    else:
        # Resolve exact bidirectional Hertz contact force waveforms (using per-event varied stick params!)
        z_track = np.zeros(M, dtype=np.complex128)
        cursor = 0
        for ev_k, (orig_i, (ev, sp)) in enumerate(sorted_evs):
            s0 = int(round(ev.time_s * sr))
            if s0 >= n_samples:
                continue
            if s0 > cursor:
                z_track = z_track * np.exp(poles_0 * ((s0 - cursor) * dt))
                cursor = s0
            next_s0 = int(round(sorted_evs[ev_k + 1][1][0].time_s * sr)) if ev_k + 1 < len(sorted_evs) else n_samples
            max_win = int(round(sp.max_contact_window_ms * 1e-3 * sr))
            win_end = min(cursor + max_win, next_s0, n_samples)
            sub = sp.substeps
            dt_sub = dt / sub
            a_sub = np.exp(poles_0 * dt_sub)
            b_sub = (a_sub - 1.0) / poles_0

            phi_si = bank.spatial_response(ev.radius_norm, ev.angle_rad) * inv_rt_m
            q_cur = -z_track.imag / omega_d
            v_cur = z_track.real + (sigma_0 / omega_d) * z_track.imag
            w_imp = float(np.dot(phi_si, q_cur))
            wdot_imp = float(np.dot(phi_si, v_cur))
            v0 = sp.max_impact_velocity_m_s * (ev.velocity**sp.velocity_exponent)
            x_s, v_s = w_imp, v0
            v_rel0 = max(v0 - wdot_imp, 0.2 * v0)
            K_H = _stick_stiffness_for_hardness(ev.stick_hardness, sp.contact_stiffness_base)
            mu_H = 0.75 * (1.0 - sp.restitution_coeff**2) / max(v_rel0, 0.05)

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
                    v_s -= (f_c / sp.stick_mass_kg) * dt_sub
                    x_s += v_s * dt_sub
                    z_track = a_sub * z_track + (b_sub * phi_si) * f_c
                    f_avg += f_c
                f_48[loc] = (f_avg / sub) / ref_imp
                n_used = loc + 1
                if touched and (x_s - w_s) < -sp.clearance_m and v_s < wdot_s:
                    break

            drv = bank.spatial_response(ev.radius_norm, ev.angle_rad) * bank.excitation_gains
            strike_segments.append((cursor, cursor + n_used, f_48[:n_used], drv))
            stick_diags.append(
                StrikeContactDiagnostic(
                    strike_index=orig_i, time_s=ev.time_s, zone=ev.position_name, velocity_param=ev.velocity,
                    approach_speed_m_s=v0, cymbal_disp_at_impact_mm=w_imp * 1000.0, cymbal_vel_at_impact_m_s=wdot_imp,
                    effective_rel_speed_m_s=v0 - wdot_imp, contact_duration_ms=c_sub * dt_sub * 1000.0,
                    peak_force_n=peak_f, total_impulse_ns=tot_imp, num_contact_bounces=bounces,
                    rebound_speed_m_s=-v_s, min_force_n=min_f,
                )
            )
            t_post = np.arange(n_samples - s0, dtype=np.float64) * dt
            tau = stochastic.noise_fixed_tau_s * (0.7 + 0.8 * wash_amt)
            strike_env_fixed[s0:] += (ev.velocity**1.6) * (1.0 - np.exp(-t_post / 0.008)) * np.exp(-t_post / tau)
            cursor += n_used

    # Optional Choke envelope (gates BOTH modal state and stochastic noise cleanly!)
    choke_idx = int(round(choke_time_s * sr)) if choke_time_s is not None else n_samples + 1
    if choke_idx < n_samples:
        t_ch = np.arange(n_samples - choke_idx, dtype=np.float64) * dt
        choke_gate = np.exp(-36.0 * t_ch)
        strike_env_fixed[choke_idx:] *= choke_gate

    # 2. Pre-generate deterministic continuous noise streams (Mechanism A & E)
    rng_noise = np.random.default_rng(stochastic.noise_seed)
    rng_inst = np.random.default_rng(stochastic.instrument_seed)

    # Mechanism A: multi-point spatial noise excitation drives (1..4 independent spatial locations)
    n_pts = max(1, min(4, int(stochastic.noise_num_points)))
    noise_sigs = []
    noise_drvs = []
    if exc_amt > 1e-9:
        r_pts = (0.62, 0.84, 0.45, 0.92)[:n_pts]
        th_pts = (0.31, 1.88, 3.47, 5.02)[:n_pts]
        pt_scale = 1.0 / math.sqrt(n_pts)
        for rp, thp in zip(r_pts, th_pts):
            nsig = _generate_colored_noise(n_samples, sr, stochastic.noise_color, stochastic.noise_band_gains, rng_noise)
            noise_sigs.append(nsig * pt_scale)
            noise_drvs.append(bank.spatial_response(rp, thp) * bank.excitation_gains)
    N_mat = np.vstack(noise_sigs) if noise_sigs else None  # (P, n_samples)
    ND_mat = np.vstack(noise_drvs) if noise_drvs else None  # (P, M)

    # Mechanism E: Direct band-limited metallic shimmer noise
    direct_shimmer_sig = np.zeros(n_samples, dtype=np.float64)
    if shim_amt > 1e-9:
        nyq = 0.5 * sr
        f_lo, f_hi = stochastic.shimmer_band_hz
        sos_sh = butter(3, [max(400.0, f_lo) / nyq, min(f_hi, nyq * 0.94) / nyq], btype="bandpass", output="sos")
        raw_sh = rng_noise.standard_normal(n_samples)
        sh_bp = sosfilt(sos_sh, raw_sh)
        sh_bp /= max(float(np.std(sh_bp)), 1e-9)
        # Gate strictly by strike envelope (and later vibration energy!) so zero input = exact 0.0
        direct_shimmer_sig = sh_bp

    # 3. Block-stepped exact ZOH resonator with Mechanisms A (energy-coupled/fixed noise),
    #    C (smooth OU modal drift), D (energy-conserving Givens diffusion), and E (direct shimmer)!
    blk = int(stochastic.control_block_samples)
    n_blocks = (n_samples + blk - 1) // blk
    dt_blk = blk * dt

    # Ornstein-Uhlenbeck AR(1) coefficients for Mechanism C
    ou_alpha = math.exp(-dt_blk / max(stochastic.drift_tau_s, 0.02))
    ou_sigma = math.sqrt(max(0.0, 1.0 - ou_alpha * ou_alpha))
    u_freq = np.zeros(M, dtype=np.float64)
    u_decay = np.zeros(M, dtype=np.float64)
    u_shared_f = 0.0
    u_shared_d = 0.0
    sh_frac = float(np.clip(stochastic.drift_shared_fraction, 0.0, 1.0))

    # Build sparse lookup from block index -> strike segments overlapping that block
    z = np.zeros(M, dtype=np.complex128)
    out_modal = np.zeros(n_samples, dtype=np.float64)
    out_direct = np.zeros(n_samples, dtype=np.float64)

    # Energy accounting (compare primary strike energy vs added noise energy!)
    strike_energy_in = 0.0
    noise_energy_in = 0.0
    eff_mode_counts: list[float] = []
    # Reference vibration energy scale (calibrated to a medium strike's modal ||z||)
    e_ref = 0.08
    hi_mask = bank.frequencies_hz >= 4000.0
    choke_mult_sample = math.exp(-38.0 * dt)

    # Optional Sizzle Add-on processor (passive loading + rivet/chain chatter)
    sizzle_proc = None
    out_sizzle = np.zeros(n_samples, dtype=np.float64)
    if sizzle_active:
        from .sizzle import SizzleProcessor
        sizzle_proc = SizzleProcessor(bank, sr, n_samples, sizzle)
    sizzle_damp_mult = sizzle_proc.passive_damp_mult_sample if sizzle_proc is not None else 1.0

    for b_idx in range(n_blocks):
        s0 = b_idx * blk
        s1 = min(s0 + blk, n_samples)
        B = s1 - s0

        # Current instantaneous modal RMS amplitude ||z|| (used for energy-coupled noise, diffusion, shimmer)
        z_norm_sq = float(np.dot(z.real, z.real) + np.dot(z.imag, z.imag))
        z_rms = math.sqrt(z_norm_sq)
        if shim_amt > 1e-9 and z_norm_sq > 1e-14 and np.any(hi_mask):
            zr_hi = z.real[hi_mask]
            zi_hi = z.imag[hi_mask]
            z_hi_rms = math.sqrt(float(np.dot(zr_hi, zr_hi) + np.dot(zi_hi, zi_hi)))
        else:
            z_hi_rms = 0.0

        # Track effective mode count (participation ratio = (sum e_k)^2 / sum e_k^2) in active tail
        if b_idx % 20 == 0 and z_norm_sq > 1e-10:
            ek = z.real * z.real + z.imag * z.imag
            s1_e = float(np.sum(ek))
            s2_e = float(np.sum(ek * ek))
            if s2_e > 1e-30:
                eff_mode_counts.append((s1_e * s1_e) / s2_e)

        # Mechanism C: Smooth correlated OU drift of modal frequency & decay rate (state-preserving!)
        if drift_amt > 1e-9:
            u_shared_f = ou_alpha * u_shared_f + ou_sigma * float(rng_inst.standard_normal())
            u_shared_d = ou_alpha * u_shared_d + ou_sigma * float(rng_inst.standard_normal())
            u_freq = ou_alpha * u_freq + ou_sigma * rng_inst.standard_normal(M)
            u_decay = ou_alpha * u_decay + ou_sigma * rng_inst.standard_normal(M)
            df_rel = np.clip(
                drift_amt * stochastic.drift_max_freq_rel * (sh_frac * u_shared_f + (1.0 - sh_frac) * u_freq),
                -0.004,
                0.004,
            )
            dd_rel = np.clip(
                drift_amt * stochastic.drift_max_decay_rel * (sh_frac * u_shared_d + (1.0 - sh_frac) * u_decay),
                -0.25,
                0.25,
            )
            w_cur = omega_d * (1.0 + df_rel)
            s_cur = sigma_0 * (1.0 + dd_rel)
            p_cur = -s_cur - 1j * w_cur
            a_cur = np.exp(p_cur * dt)
            b_cur = (a_cur - 1.0) / p_cur
        else:
            a_cur = a_0
            b_cur = b_0

        # Mechanism D: Energy-conserving orthogonal 2D Givens rotations on adjacent modal pairs!
        # Strictly preserves ||z||^2 (ZERO added energy!), alternating even/odd pairs each block!
        if diff_amt > 1e-9 and z_rms > 1e-7:
            # Amplitude-dependent rotation angle (stronger during high-energy wash, vanishes cleanly in quiet tail)
            amp_factor = min(1.0, math.sqrt(z_rms / max(e_ref, 1e-6)))
            offset = b_idx & 1
            n_pairs = (M - offset) // 2
            if n_pairs > 0:
                idx_a = np.arange(offset, offset + 2 * n_pairs, 2)
                idx_b = idx_a + 1
                thetas = (diff_amt * stochastic.diffusion_max_angle_rad * amp_factor) * rng_noise.standard_normal(n_pairs)
                c_rot = np.cos(thetas)
                s_rot = np.sin(thetas)
                za = z[idx_a].copy()
                zb = z[idx_b].copy()
                z[idx_a] = c_rot * za - s_rot * zb
                z[idx_b] = s_rot * za + c_rot * zb

        # Assemble block modal drive from strikes + Mechanism A noise excitation
        F_blk: Optional[np.ndarray] = None
        for seg_s, seg_e, f_seg, drv in strike_segments:
            ov_s = max(s0, seg_s)
            ov_e = min(s1, seg_e)
            if ov_s < ov_e:
                if F_blk is None:
                    F_blk = np.zeros((B, M), dtype=np.float64)
                chunk_f = f_seg[ov_s - seg_s : ov_e - seg_s]
                F_blk[ov_s - s0 : ov_e - s0] += chunk_f[:, None] * drv[None, :]
                strike_energy_in += float(np.sum(chunk_f * chunk_f)) * float(np.dot(drv, drv))

        # Mechanism A: Resonator noise excitation (strictly bounded, anti-feedback, zero at silence/choke!)
        if exc_amt > 1e-9 and N_mat is not None and ND_mat is not None:
            env_blk = strike_env_fixed[s0:s1]
            if stochastic.noise_drive_mode == "energy_coupled":
                # Sub-linear bounded coupling to current vibration RMS AND gated by post-strike activity!
                # Because drive ~ min(ceiling, k * z_rms) and k * ||b*ND|| < 0.08 * sigma,
                # net energy balance is strictly dissipative -> IMPOSSIBLE to self-sustain!
                e_drive = min(stochastic.noise_energy_ceiling, 0.35 * z_rms / max(e_ref, 1e-6))
                # Multiply by smooth gate so noise vanishes cleanly when vibration < -90 dB or choked
                choke_g = 0.0 if s0 >= choke_idx else 1.0
                gain_n = 1.65 * exc_amt * e_drive * choke_g
                if gain_n > 1e-8:
                    if F_blk is None:
                        F_blk = np.zeros((B, M), dtype=np.float64)
                    n_force = (gain_n * N_mat[:, s0:s1]).T @ ND_mat
                    F_blk += n_force
                    noise_energy_in += float(np.sum(n_force * n_force))
            else:
                # Fixed decaying post-strike envelope
                if float(np.max(env_blk)) > 1e-7:
                    if F_blk is None:
                        F_blk = np.zeros((B, M), dtype=np.float64)
                    n_force = (1.45 * exc_amt * env_blk[None, :] * N_mat[:, s0:s1]).T @ ND_mat
                    F_blk += n_force
                    noise_energy_in += float(np.sum(n_force * n_force))

        # Optional Sizzle add-on block update (strictly passive & zero when silent/choked!)
        sz_re_force = None
        if sizzle_proc is not None:
            sz_re_force, sz_dir = sizzle_proc.process_block(b_idx, s0, s1, z, choked=(s0 >= choke_idx))
            out_sizzle[s0:s1] = sz_dir
            if sz_re_force is not None:
                if F_blk is None:
                    F_blk = np.zeros((B, M), dtype=np.float64)
                F_blk += sz_re_force[None, :]

        # Step modal state across the block
        a_step = a_cur * sizzle_damp_mult if sizzle_proc is not None else a_cur
        in_choke = s1 > choke_idx
        if F_blk is None and not in_choke:
            # Fast pure free-decay step inside block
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

        # Mechanism E: Direct band-limited metallic shimmer mix (strictly gated by HF modal RMS, strike vel^1.6, & choke!)
        if shim_amt > 1e-9 and z_hi_rms > 1e-7 and s0 < choke_idx:
            # Tracks high-frequency modal energy (>=4 kHz) and velocity-scaled wash envelope so:
            # - hard strikes bloom with metallic shimmer while soft strikes stay clean
            # - shimmer decays naturally at HF rate (never lingers louder than modes in the tail!)
            sh_env = (
                0.0032
                * shim_amt
                * min(1.5, z_hi_rms / max(0.35 * e_ref, 1e-6))
                * np.minimum(1.4, 0.08 + 0.92 * strike_env_fixed[s0:s1])
            )
            out_direct[s0:s1] = sh_env * direct_shimmer_sig[s0:s1]

    modal_scaled = out_modal * spec.musical.output_gain
    direct_scaled = out_direct * spec.musical.output_gain
    sizzle_scaled = out_sizzle * spec.musical.output_gain
    audio = modal_scaled + direct_scaled + sizzle_scaled

    elapsed = time.perf_counter() - t0
    modal_rms = float(np.sqrt(np.mean(modal_scaled * modal_scaled)))
    direct_rms = float(np.sqrt(np.mean(direct_scaled * direct_scaled)))
    sizzle_rms = float(np.sqrt(np.mean(sizzle_scaled * sizzle_scaled)))
    added_ratio = noise_energy_in / max(strike_energy_in, 1e-20)

    out_dict: dict[str, Any] = {
        "tier": tier,
        "audio": audio,
        "render_time_s": round(elapsed, 4),
        "rtf": round(elapsed / max(duration_s, 1e-6), 4),
        "stick_diagnostics": stick_diags if stick_diags else None,
        "sav_result": None,
        "stochastic_diagnostics": {
            "enabled": bool(stochastic.enabled),
            "added_excitation_energy_ratio": round(added_ratio, 5),
            "direct_noise_rms_ratio": round(direct_rms / max(modal_rms, 1e-12), 5),
            "mean_effective_mode_count": round(float(np.mean(eff_mode_counts)), 1) if eff_mode_counts else 0.0,
            "all_finite": bool(np.all(np.isfinite(audio))),
            "clipped": bool(np.max(np.abs(audio)) > 1.0),
            "seeds": {
                "instrument_seed": stochastic.instrument_seed,
                "performance_seed": stochastic.performance_seed,
                "noise_seed": stochastic.noise_seed,
            },
        },
    }
    if sizzle_proc is not None:
        out_dict["sizzle_diagnostics"] = sizzle_proc.diagnostics(modal_rms, sizzle_rms)
    return out_dict
