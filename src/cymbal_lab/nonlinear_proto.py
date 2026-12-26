"""Experimental low-cost EMPIRICAL nonlinear approximation prototype (CY1 Section 8).

IMPORTANT DISTINCTION:
This module is an EMPIRICAL / PHENOMENOLOGICAL approximation kept strictly separate
from the CY1 linear Modal Synthesis baseline. It is NOT a physical Foppl-von Karman
PDE solver (which is planned for CY3). Its purpose in CY1 is solely to explore two
perceptual effects cheaply:
  1. Amplitude-dependent upward pitch glide (Duffing-like hardening proxy) driven by
     instantaneous low-frequency vibrational energy.
  2. Energy-dependent transfer (cascade proxy) from low/mid modes into high-frequency
     shimmer/wash modes on hard strikes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .config import CymbalConfig
from .modes import ModalBank, generate_modes
from .strike import StrikeEvent, generate_strike_force


@dataclass
class EmpiricalNonlinearParams:
    """Parameters for the phenomenological CY1 nonlinear experiment."""

    pitch_hardening_strength: float = 0.025  # Max relative freq shift proxy at high energy
    wash_transfer_strength: float = 0.35  # Low-to-high energy feed gain
    energy_ref: float = 0.025  # Reference low-band modal energy scale
    low_band_cutoff_hz: float = 2000.0  # Donor band upper cutoff
    high_band_start_hz: float = 4000.0  # Receiver wash band lower cutoff
    block_size: int = 32  # Control-rate update block (0.67 ms at 48 kHz)


def render_empirical_nonlinear_experiment(
    config: CymbalConfig,
    events: list[StrikeEvent],
    duration_s: float,
    nl_params: EmpiricalNonlinearParams | None = None,
    modes: ModalBank | None = None,
) -> tuple[np.ndarray, float]:
    """Run the isolated empirical nonlinear experiment on top of a CY1 modal bank.

    Uses control-rate block updates (default 32 samples = 0.67 ms) to keep runtime
    practical in pure Python/NumPy while preserving stability (|a_k| < 1 strictly).
    """
    params = nl_params if nl_params is not None else EmpiricalNonlinearParams()
    bank = modes if modes is not None else generate_modes(config)
    sr = config.synthesis.sample_rate
    dt = 1.0 / sr
    num_samples = int(round(duration_s * sr))

    M = bank.num_modes
    omega_0 = 2.0 * math.pi * bank.frequencies_hz
    sigma = bank.decay_rates
    omega_d = np.sqrt(omega_0 * omega_0 - sigma * sigma)
    gamma = bank.radiation_weights * (1.0 - 1j * (sigma / omega_d))
    gamma_re = gamma.real
    gamma_im = gamma.imag

    # Pre-build sparse timeline of strike impulses/forces
    active_pulses: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for ev in events:
        if ev.velocity <= 0.0:
            continue
        start = int(round(ev.time_s * sr))
        if start >= num_samples:
            continue
        pulse = generate_strike_force(
            ev, sr, contact_time_ms_base=config.strike_defaults.contact_time_ms_base
        )
        end = min(start + pulse.shape[0], num_samples)
        pulse = pulse[: end - start]
        drive = bank.spatial_response(ev.radius_norm, ev.angle_rad) * bank.excitation_gains
        active_pulses.append((start, end, pulse, drive))

    low_mask = bank.frequencies_hz <= params.low_band_cutoff_hz
    high_mask = bank.frequencies_hz >= params.high_band_start_hz
    # Deterministic coupling weights into high modes
    rng = np.random.default_rng(config.synthesis.seed + 999)
    high_weights = np.zeros(M, dtype=np.float64)
    if np.any(high_mask):
        n_hi = int(np.sum(high_mask))
        high_weights[high_mask] = (
            rng.uniform(0.5, 1.5, size=n_hi) / math.sqrt(max(n_hi, 1))
        )

    t0 = time.perf_counter()
    z = np.zeros(M, dtype=np.complex128)
    out = np.empty(num_samples, dtype=np.float64)

    B = params.block_size
    base_poles = -sigma - 1j * omega_d
    base_a = np.exp(base_poles * dt)
    base_b = (base_a - 1.0) / base_poles

    # Smooth instantaneous donor energy envelope
    low_energy_smooth = 0.0
    env_alpha = 1.0 - math.exp(-B * dt / 0.015)

    for block_start in range(0, num_samples, B):
        block_end = min(block_start + B, num_samples)

        # Compute instantaneous low-band kinetic energy proxy
        if np.any(low_mask):
            low_e = float(np.sum(np.abs(z[low_mask]) ** 2))
        else:
            low_e = 0.0
        low_energy_smooth += env_alpha * (low_e - low_energy_smooth)

        # Bounded saturating nonlinearity indicator in [0, 1)
        nl_level = low_energy_smooth / (low_energy_smooth + params.energy_ref)

        # 1. Empirical amplitude-dependent frequency hardening (clamped strictly < Nyquist)
        freq_mult = 1.0 + params.pitch_hardening_strength * nl_level
        omega_eff = np.minimum(omega_d * freq_mult, 0.48 * sr * 2.0 * math.pi)
        poles_eff = -sigma - 1j * omega_eff
        a_eff = np.exp(poles_eff * dt)

        # Check if any external strike pulse overlaps this block
        seg_pulses = [
            (ps, pe, p, drv)
            for ps, pe, p, drv in active_pulses
            if ps < block_end and pe > block_start
        ]

        # 2. Empirical low-to-high energy cascade drive (zero-mean modulated by low-band signal)
        has_cascade = params.wash_transfer_strength > 0.0 and nl_level > 1e-5 and np.any(low_mask)

        for n in range(block_start, block_end):
            z = a_eff * z
            if seg_pulses:
                for ps, pe, p, drv in seg_pulses:
                    if ps <= n < pe:
                        z = z + base_b * drv * float(p[n - ps])
            if has_cascade:
                # Nonlinear cubic-like drive from low-band vibration exciting high shimmer modes
                low_sig = float(np.sum(z[low_mask].real))
                cascade_drive = (
                    params.wash_transfer_strength
                    * nl_level
                    * math.tanh(low_sig * 2.5)
                    * 120.0
                )
                z = z + base_b * high_weights * cascade_drive
            out[n] = float(np.dot(gamma_re, z.real) - np.dot(gamma_im, z.imag))

    render_time = time.perf_counter() - t0
    return out * config.synthesis.output_gain, render_time
