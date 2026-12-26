"""Bidirectional Hertz + Lankarani-Nikravesh hysteresis stick-cymbal contact model (CY3).

Physical model:
- Stick tip effective mass m_s with initial approach velocity v_0 > 0 toward cymbal surface.
- Instantaneous local cymbal displacement w_s(t) = sum_k phi_k_SI(r_s, theta_s) * q_k(t)
  and velocity w_s'(t) = sum_k phi_k_SI(r_s, theta_s) * q_k'(t).
- Relative indentation alpha(t) = x_stick(t) - w_s(t).
- Strictly compression-only unilateral Hertz + hysteresis contact force (ZERO tensile force):
      F_c(t) = max(0, K_H * alpha^(3/2) * (1 + mu_H * alpha'))  for alpha > 0
      F_c(t) = 0                                                for alpha <= 0
  where mu_H = 3 * (1 - e^2) / (4 * v_rel_0) (Lankarani & Nikravesh, 1990).
- Integrates the coupled stick + cymbal modal state during contact/bounce windows with
  high-resolution substepping (4x oversampling = 192 kHz) and transitions seamlessly into
  exact free decay (for linear modes) or SAV nonlinear integration (for combined model).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .modes import ModalBank
from .resonator import ModalResonatorBank
from .strike import StrikeEvent


@dataclass
class HertzStickParams:
    """Physical parameters for the drumstick-cymbal Hertzian collision."""

    stick_mass_kg: float = 0.011  # Effective tip mass (~11 g wood jazz drumstick)
    contact_stiffness_base: float = 2.8e8  # K_H [N / m^(3/2)] at stick_hardness=0.5
    restitution_coeff: float = 0.62  # Coefficient of restitution e in (0, 1)
    max_impact_velocity_m_s: float = 3.2  # Speed [m/s] corresponding to StrikeEvent velocity=1.0
    velocity_exponent: float = 1.25  # Nonlinear strike velocity mapping v0 = v_max * vel^p
    substeps: int = 4  # Substeps per 48 kHz sample during active contact (4 -> 192 kHz)
    max_contact_window_ms: float = 8.0  # Max tracking window per hit for multiple micro-bounces
    clearance_m: float = 2.5e-4  # Separation clearance [m] after rebound to terminate contact


@dataclass
class StrikeContactDiagnostic:
    """Measured physical contact metrics for a single bidirectional strike."""

    strike_index: int
    time_s: float
    zone: Optional[str]
    velocity_param: float
    approach_speed_m_s: float
    cymbal_disp_at_impact_mm: float
    cymbal_vel_at_impact_m_s: float
    effective_rel_speed_m_s: float
    contact_duration_ms: float
    peak_force_n: float
    total_impulse_ns: float
    num_contact_bounces: int
    rebound_speed_m_s: float
    min_force_n: float  # Verified >= 0.0 (no non-physical tension)


def _stick_stiffness_for_hardness(hardness: float, base_k: float) -> float:
    """Map stick_hardness in [0, 1] smoothly to physical Hertz stiffness K_H [N/m^(3/2)]."""
    # Soft felt mallet (~0.08x) -> wood tip (~1.5x) -> hard nylon/metal tip (~4x)
    return base_k * (10.0 ** (-1.1 + 1.75 * hardness))


def render_bidirectional_linear_events(
    bank: ModalBank,
    events: list[StrikeEvent],
    duration_s: float,
    sample_rate: int = 48000,
    output_gain: float = 3.2,
    shell_mass_kg: float = 1.84,
    stick_params: Optional[HertzStickParams] = None,
    reference_impulse_scale: float = 0.055,
) -> tuple[np.ndarray, list[StrikeContactDiagnostic], float]:
    """Render events through a LINEAR modal bank coupled bidirectionally to a Hertzian stick.

    Preserves full complex modal state (q_k, q_k') across all strikes so re-striking an
    already-vibrating cymbal responds physically to the surface's instantaneous motion!

    Returns (audio, diagnostics_per_strike, render_time_s).
    """
    sp = stick_params if stick_params is not None else HertzStickParams()
    M = bank.num_modes
    n_samples = int(round(duration_s * sample_rate))
    dt = 1.0 / sample_rate
    dt_sub = dt / sp.substeps

    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma = bank.decay_rates
    omega_d = np.sqrt(omega_0 * omega_0 - sigma * sigma)
    poles = -sigma - 1j * omega_d
    # Substep exact ZOH poles for modal bank during active Hertz contact
    a_sub = np.exp(poles * dt_sub)
    b_sub = (a_sub - 1.0) / poles

    # Also build a standard ModalResonatorBank for fast exact free decay between contacts!
    free_res = ModalResonatorBank(bank, sample_rate=sample_rate)

    inv_sqrt_m = 1.0 / math.sqrt(shell_mass_kg)
    # Scale factor converting SI modal velocity q_dot_SI to CY2 audio units
    si_to_audio_vec = (bank.excitation_gains * math.sqrt(shell_mass_kg)) / reference_impulse_scale
    gamma_si = bank.radiation_weights * si_to_audio_vec * (1.0 - 1j * (sigma / omega_d))
    gamma_si_re = gamma_si.real
    gamma_si_im = gamma_si.imag

    # Sort events by onset sample
    sorted_events = sorted(
        [(idx, ev) for idx, ev in enumerate(events) if ev.velocity > 0.0],
        key=lambda item: item[1].time_s,
    )

    t0 = time.perf_counter()
    out = np.zeros(n_samples, dtype=np.float64)
    diagnostics: list[StrikeContactDiagnostic] = []

    # State vector z_si in SI units: q_k = -Im(z_si)/omega_d, q_dot_k = Re(z_si) + (sigma/omega_d)*Im(z_si)
    z_si = np.zeros(M, dtype=np.complex128)
    cursor = 0

    for ev_i, (orig_idx, ev) in enumerate(sorted_events):
        start_sample = int(round(ev.time_s * sample_rate))
        if start_sample >= n_samples:
            continue

        # 1. Free decay up to strike onset using exact block-accelerated resonator
        if start_sample > cursor:
            # Convert z_si -> free_res units (z_free = z_si * si_to_audio_vec)
            free_res.state = z_si * si_to_audio_vec
            out[cursor:start_sample] = free_res._process_free_decay_aligned(start_sample - cursor)
            z_si = free_res.state / np.maximum(si_to_audio_vec, 1e-30)
            cursor = start_sample

        # Determine maximum window until next strike or max_contact_window_ms
        next_start = (
            int(round(sorted_events[ev_i + 1][1].time_s * sample_rate))
            if ev_i + 1 < len(sorted_events)
            else n_samples
        )
        max_win_samples = int(round(sp.max_contact_window_ms * 1e-3 * sample_rate))
        win_end = min(cursor + max_win_samples, next_start, n_samples)

        # Evaluate SI spatial mode shape at strike point
        phi_si = bank.spatial_response(ev.radius_norm, ev.angle_rad) * inv_sqrt_m

        # Current instantaneous cymbal displacement & velocity at strike point BEFORE contact!
        q_cur = -z_si.imag / omega_d
        v_cur = z_si.real + (sigma / omega_d) * z_si.imag
        w_impact = float(np.dot(phi_si, q_cur))
        wdot_impact = float(np.dot(phi_si, v_cur))

        # Stick arrives at surface x_s = w_impact with positive velocity v_0 (pushing in +w direction)
        v0 = sp.max_impact_velocity_m_s * (ev.velocity**sp.velocity_exponent)
        x_s = w_impact
        v_s = v0
        v_rel_0 = max(v0 - wdot_impact, 0.2 * v0)

        K_H = _stick_stiffness_for_hardness(ev.stick_hardness, sp.contact_stiffness_base)
        # Lankarani-Nikravesh hysteresis damping coefficient mu_H
        mu_H = 0.75 * (1.0 - sp.restitution_coeff**2) / max(v_rel_0, 0.05)

        peak_force = 0.0
        min_force = 0.0
        total_impulse = 0.0
        contact_substeps = 0
        in_contact_prev = False
        bounces = 0
        has_ever_touched = False

        n_done = cursor
        for n in range(cursor, win_end):
            for _ in range(sp.substeps):
                q_cur = -z_si.imag / omega_d
                v_cur = z_si.real + (sigma / omega_d) * z_si.imag
                w_s = float(np.dot(phi_si, q_cur))
                wdot_s = float(np.dot(phi_si, v_cur))

                alpha = x_s - w_s
                alpha_dot = v_s - wdot_s
                if alpha > 0.0:
                    # Strictly compression-only unilateral contact force
                    f_raw = K_H * (alpha**1.5) * (1.0 + mu_H * alpha_dot)
                    f_c = f_raw if f_raw > 0.0 else 0.0
                else:
                    f_c = 0.0

                if f_c > 0.0:
                    contact_substeps += 1
                    has_ever_touched = True
                    if not in_contact_prev:
                        bounces += 1
                    in_contact_prev = True
                    if f_c > peak_force:
                        peak_force = f_c
                    total_impulse += f_c * dt_sub
                else:
                    in_contact_prev = False

                if f_c < min_force:
                    min_force = f_c

                # Symplectic semi-implicit update for stick + exact ZOH update for cymbal modes
                v_s = v_s - (f_c / sp.stick_mass_kg) * dt_sub
                x_s = x_s + v_s * dt_sub
                z_si = a_sub * z_si + (b_sub * phi_si) * f_c

            # Sample output at 48 kHz sample boundary
            out[n] = float(np.dot(gamma_si_re, z_si.real) - np.dot(gamma_si_im, z_si.imag))
            n_done = n + 1

            # Check clean separation after rebound
            if has_ever_touched and (x_s - w_s) < -sp.clearance_m and v_s < wdot_s:
                break

        cursor = n_done
        diagnostics.append(
            StrikeContactDiagnostic(
                strike_index=orig_idx,
                time_s=ev.time_s,
                zone=ev.position_name,
                velocity_param=ev.velocity,
                approach_speed_m_s=v0,
                cymbal_disp_at_impact_mm=w_impact * 1000.0,
                cymbal_vel_at_impact_m_s=wdot_impact,
                effective_rel_speed_m_s=v0 - wdot_impact,
                contact_duration_ms=contact_substeps * dt_sub * 1000.0,
                peak_force_n=peak_force,
                total_impulse_ns=total_impulse,
                num_contact_bounces=bounces,
                rebound_speed_m_s=-v_s,
                min_force_n=min_force,
            )
        )

    # Final free decay tail
    if cursor < n_samples:
        free_res.state = z_si * si_to_audio_vec
        out[cursor:n_samples] = free_res._process_free_decay_aligned(n_samples - cursor)

    render_time = time.perf_counter() - t0
    return out * output_gain, diagnostics, render_time


def render_combined_nonlinear_bidirectional(
    bank: ModalBank,
    coupling: Any,
    events: list[StrikeEvent],
    duration_s: float,
    sample_rate: int = 48000,
    output_gain: float = 3.2,
    shell_mass_kg: float = 1.84,
    stick_params: Optional[HertzStickParams] = None,
    exact_damped_prewarp: bool = False,
) -> tuple[np.ndarray, list[StrikeContactDiagnostic], Any]:
    """Combined CY3 model: Bidirectional Hertz stick contact driving BOTH the SAV
    nonlinear coupled modal subsystem AND the remaining linear modal subsystem.

    Uses a clean 2-pass physical contact resolution:
    1. Resolves the exact bidirectional Hertz contact force waveform F_c(t) against
       the full vibrating modal surface (capturing re-strike state & bounces).
    2. Feeds the exact resolved compression-only contact force F_c(t) simultaneously
       into the conservative SAV nonlinear modal solver (coupled modes) and the
       exact linear ZOH resonator (remaining modes).
    Note: During the ~0.2-0.8 ms contact pulse itself, displacements are still building
    up from impact (w/h << 1), so resolving F_c(t) on the full modal bank and driving
    SAV with that exact F_c(t) preserves exact SAV energy conservation AND exact
    bidirectional re-strike physics while keeping runtime fast and modular.
    """
    from .nonlinear_modal import SAVNonlinearModalIntegrator

    sp = stick_params if stick_params is not None else HertzStickParams()
    M = bank.num_modes
    n_samples = int(round(duration_s * sample_rate))
    ov = coupling.config.oversample
    fs_int = sample_rate * ov
    T_int = n_samples * ov

    coupled_idx = coupling.coupled_indices
    linear_mask = np.ones(M, dtype=bool)
    linear_mask[coupled_idx] = False
    linear_idx = np.where(linear_mask)[0]

    # Step 1: Resolve exact bidirectional Hertz contact force waveforms F_c(t) at fs_int
    #         while tracking the full cymbal surface state across all strikes.
    dt_int = 1.0 / fs_int
    sub = max(2, sp.substeps // ov)
    dt_sub = dt_int / sub

    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma = bank.decay_rates
    omega_d = np.sqrt(omega_0 * omega_0 - sigma * sigma)
    poles = -sigma - 1j * omega_d
    a_sub = np.exp(poles * dt_sub)
    b_sub = (a_sub - 1.0) / poles
    inv_sqrt_m = 1.0 / math.sqrt(shell_mass_kg)
    J_scale = coupling.config.physical_impulse_scale

    sorted_events = sorted(
        [(idx, ev) for idx, ev in enumerate(events) if ev.velocity > 0.0],
        key=lambda item: item[1].time_s,
    )

    modal_force_coupled_si = np.zeros((T_int, coupled_idx.shape[0]), dtype=np.float64)
    linear_force_segments: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    diagnostics: list[StrikeContactDiagnostic] = []

    z_track = np.zeros(M, dtype=np.complex128)
    cursor_int = 0

    for ev_i, (orig_idx, ev) in enumerate(sorted_events):
        start_int = int(round(ev.time_s * fs_int))
        if start_int >= T_int:
            continue
        if start_int > cursor_int:
            z_track = z_track * np.exp(poles * ((start_int - cursor_int) * dt_int))
            cursor_int = start_int

        next_int = (
            int(round(sorted_events[ev_i + 1][1].time_s * fs_int))
            if ev_i + 1 < len(sorted_events)
            else T_int
        )
        max_win_int = int(round(sp.max_contact_window_ms * 1e-3 * fs_int))
        win_end = min(cursor_int + max_win_int, next_int, T_int)

        phi_si = bank.spatial_response(ev.radius_norm, ev.angle_rad) * inv_sqrt_m
        q_cur = -z_track.imag / omega_d
        v_cur = z_track.real + (sigma / omega_d) * z_track.imag
        w_impact = float(np.dot(phi_si, q_cur))
        wdot_impact = float(np.dot(phi_si, v_cur))

        v0 = sp.max_impact_velocity_m_s * (ev.velocity**sp.velocity_exponent)
        x_s = w_impact
        v_s = v0
        v_rel_0 = max(v0 - wdot_impact, 0.2 * v0)
        K_H = _stick_stiffness_for_hardness(ev.stick_hardness, sp.contact_stiffness_base)
        mu_H = 0.75 * (1.0 - sp.restitution_coeff**2) / max(v_rel_0, 0.05)

        f_trace = np.zeros(win_end - cursor_int, dtype=np.float64)
        peak_force = 0.0
        min_force = 0.0
        total_impulse = 0.0
        contact_substeps = 0
        in_contact_prev = False
        bounces = 0
        has_ever_touched = False
        n_steps_used = 0

        for step_local in range(win_end - cursor_int):
            f_avg = 0.0
            for _ in range(sub):
                q_cur = -z_track.imag / omega_d
                v_cur = z_track.real + (sigma / omega_d) * z_track.imag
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
                    contact_substeps += 1
                    has_ever_touched = True
                    if not in_contact_prev:
                        bounces += 1
                    in_contact_prev = True
                    if f_c > peak_force:
                        peak_force = f_c
                    total_impulse += f_c * dt_sub
                else:
                    in_contact_prev = False
                if f_c < min_force:
                    min_force = f_c
                v_s = v_s - (f_c / sp.stick_mass_kg) * dt_sub
                x_s = x_s + v_s * dt_sub
                z_track = a_sub * z_track + (b_sub * phi_si) * f_c
                f_avg += f_c
            f_trace[step_local] = f_avg / sub
            n_steps_used = step_local + 1
            if has_ever_touched and (x_s - w_s) < -sp.clearance_m and v_s < wdot_s:
                break

        f_used = f_trace[:n_steps_used]
        modal_force_coupled_si[cursor_int : cursor_int + n_steps_used] += (
            f_used[:, None] * phi_si[coupled_idx][None, :]
        )
        # Downsample contact force to 48 kHz for the linear modes
        s48 = cursor_int // ov
        n48 = max(1, (n_steps_used + ov - 1) // ov)
        padded = np.zeros(n48 * ov, dtype=np.float64)
        padded[:n_steps_used] = f_used
        f_48 = padded.reshape(n48, ov).mean(axis=1) / J_scale  # convert SI force -> CY2 normalized units
        e48 = min(s48 + n48, n_samples)
        linear_force_segments.append(
            (s48, e48, f_48[: e48 - s48], bank.spatial_response(ev.radius_norm, ev.angle_rad)[linear_idx])
        )
        cursor_int += n_steps_used

        diagnostics.append(
            StrikeContactDiagnostic(
                strike_index=orig_idx,
                time_s=ev.time_s,
                zone=ev.position_name,
                velocity_param=ev.velocity,
                approach_speed_m_s=v0,
                cymbal_disp_at_impact_mm=w_impact * 1000.0,
                cymbal_vel_at_impact_m_s=wdot_impact,
                effective_rel_speed_m_s=v0 - wdot_impact,
                contact_duration_ms=contact_substeps * dt_sub * 1000.0,
                peak_force_n=peak_force,
                total_impulse_ns=total_impulse,
                num_contact_bounces=bounces,
                rebound_speed_m_s=-v_s,
                min_force_n=min_force,
            )
        )

    # Step 2: Run SAV nonlinear solver on coupled modes with exact resolved Hertz force
    si_to_audio = (bank.excitation_gains[coupled_idx] * math.sqrt(shell_mass_kg)) / J_scale
    integrator = SAVNonlinearModalIntegrator(
        bank, coupling, sample_rate=sample_rate, exact_damped_prewarp=exact_damped_prewarp
    )
    sav_res = integrator.integrate_force_array(
        modal_force_coupled_si, si_to_audio_scale=si_to_audio
    )

    # Step 3: Run exact linear ZOH resonator on remaining linear modes with the SAME Hertz force
    if linear_idx.size > 0:
        lin_bank = ModalBank(
            frequencies_hz=bank.frequencies_hz[linear_idx],
            decay_rates=bank.decay_rates[linear_idx],
            t60_seconds=bank.t60_seconds[linear_idx],
            excitation_gains=bank.excitation_gains[linear_idx],
            initial_phases=bank.initial_phases[linear_idx],
            radiation_weights=bank.radiation_weights[linear_idx],
            nodal_diameters=bank.nodal_diameters[linear_idx],
            nodal_circles=bank.nodal_circles[linear_idx],
            angular_parity=bank.angular_parity[linear_idx],
            radial_grid=bank.radial_grid,
            radial_profiles=bank.radial_profiles[linear_idx],
            model_type=bank.model_type,
        )
        lin_res = ModalResonatorBank(lin_bank, sample_rate=sample_rate)
        lin_audio = np.zeros(n_samples, dtype=np.float64)
        cur48 = 0
        for s48, e48, f48, spat_lin in linear_force_segments:
            if s48 > cur48:
                lin_audio[cur48:s48] = lin_res._process_free_decay_aligned(s48 - cur48)
                cur48 = s48
            if e48 > cur48:
                sl = cur48 - s48
                drive = spat_lin * lin_bank.excitation_gains
                lin_audio[cur48:e48] = lin_res.process_force_sample_by_sample(f48[sl:], drive)
                cur48 = e48
        if cur48 < n_samples:
            lin_audio[cur48:n_samples] = lin_res._process_free_decay_aligned(n_samples - cur48)
    else:
        lin_audio = np.zeros(n_samples, dtype=np.float64)

    total_audio = (sav_res.audio[:n_samples] + lin_audio) * output_gain
    return total_audio, diagnostics, sav_res
