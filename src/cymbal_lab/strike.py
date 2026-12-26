"""Strike excitation model for CY1.

Models strike position (radial + angular), strike velocity, stick hardness,
velocity/hardness-dependent contact duration, and an optional strictly separated
impact transient noise component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt


# Normalized radial positions r_s / a for standard cymbal strike zones
POSITION_PRESETS: dict[str, float] = {
    "bell": 0.18,
    "bow": 0.62,
    "edge": 0.96,
}


@dataclass(frozen=True)
class StrikeEvent:
    """A single cymbal strike event."""

    time_s: float
    radius_norm: float = 0.62
    angle_rad: float = 0.0
    velocity: float = 0.70
    stick_hardness: float = 0.65
    position_name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.time_s < 0.0:
            raise ValueError(f"time_s must be >= 0, got {self.time_s}")
        if not (0.0 <= self.radius_norm <= 1.0):
            raise ValueError(f"radius_norm must be in [0, 1], got {self.radius_norm}")
        if not (0.0 <= self.velocity <= 1.0):
            raise ValueError(f"velocity must be in [0, 1], got {self.velocity}")
        if not (0.0 <= self.stick_hardness <= 1.0):
            raise ValueError(
                f"stick_hardness must be in [0, 1], got {self.stick_hardness}"
            )

    @classmethod
    def at_zone(
        cls,
        zone: str,
        time_s: float = 0.0,
        velocity: float = 0.70,
        stick_hardness: float = 0.65,
        angle_rad: float = 0.0,
    ) -> "StrikeEvent":
        key = zone.lower()
        if key not in POSITION_PRESETS:
            raise ValueError(
                f"Unknown zone '{zone}'. Expected one of {sorted(POSITION_PRESETS.keys())}"
            )
        return cls(
            time_s=time_s,
            radius_norm=POSITION_PRESETS[key],
            angle_rad=angle_rad,
            velocity=velocity,
            stick_hardness=stick_hardness,
            position_name=key,
        )


def compute_contact_duration_s(
    velocity: float,
    stick_hardness: float,
    contact_time_ms_base: float = 0.18,
) -> float:
    """Compute effective stick-cymbal contact duration T_c [s].

    Harder sticks and higher strike velocities shorten contact time
    (inspired by Hertzian contact scaling T_c ~ v^(-1/5)), which naturally
    broadens the excitation force spectrum into higher frequencies.
    Typical wood drumstick on bronze: ~0.10-0.25 ms; soft mallet: ~0.4-0.8 ms.
    """
    v_eff = max(velocity, 0.05)
    hardness_factor = 2.20 - 1.70 * stick_hardness  # [0.50 (hard) .. 2.20 (soft)]
    velocity_factor = (0.50 / v_eff) ** 0.22
    t_c_ms = contact_time_ms_base * hardness_factor * velocity_factor
    return max(t_c_ms, 0.08) * 1e-3


def generate_strike_force(
    event: StrikeEvent,
    sample_rate: int,
    contact_time_ms_base: float = 0.18,
) -> np.ndarray:
    """Generate a smooth Hertz-inspired contact force pulse F(t) for a single strike.

    - Zero velocity returns an empty pulse.
    - Higher velocity increases both peak force and high-frequency bandwidth (shorter T_c).
    - Uses a skewed sin^1.5 pulse (approximating Hertzian alpha^(3/2) contact force
      profile with slightly faster compression than restitution), vanishing smoothly
      at t=0 and t=T_c.
    """
    if event.velocity <= 0.0:
        return np.zeros(0, dtype=np.float64)

    t_c = compute_contact_duration_s(
        velocity=event.velocity,
        stick_hardness=event.stick_hardness,
        contact_time_ms_base=contact_time_ms_base,
    )
    n_samples = max(4, int(round(t_c * sample_rate)))
    u = np.linspace(0.0, 1.0, n_samples, endpoint=False, dtype=np.float64) + (
        0.5 / n_samples
    )

    # Skewed phase warp: peak occurs slightly earlier (~40% of contact duration)
    skew = 0.72 + 0.20 * event.stick_hardness
    u_warped = np.power(u, skew)
    pulse = np.power(np.sin(math.pi * u_warped), 1.5)

    # Normalize pulse integral (impulse J = integral F(t) dt) to scale smoothly with velocity^1.35
    dt = 1.0 / sample_rate
    impulse = float(np.sum(pulse) * dt)
    target_impulse = (event.velocity**1.35) * 1.0
    if impulse > 0.0:
        pulse = pulse * (target_impulse / impulse)

    return pulse


def generate_strike_noise(
    events: list[StrikeEvent],
    num_samples: int,
    sample_rate: int,
    seed: int,
    noise_mix: float = 0.0,
) -> np.ndarray:
    """Generate optional, strictly separated stick-impact transient noise.

    Returns all zeros when noise_mix == 0.0 so the pure modal synthesis output
    can be evaluated without any noise masking.
    """
    out = np.zeros(num_samples, dtype=np.float64)
    if noise_mix <= 0.0 or not events:
        return out

    rng = np.random.default_rng(seed + 10007)
    nyq = 0.5 * sample_rate

    for ev in events:
        if ev.velocity <= 0.0:
            continue
        start = int(round(ev.time_s * sample_rate))
        if start >= num_samples:
            continue

        # Brief 3-8 ms filtered stick-tip click transient
        dur_s = 0.003 + 0.005 * (1.0 - ev.stick_hardness)
        n_len = min(int(round(dur_s * sample_rate)), num_samples - start)
        if n_len < 8:
            continue

        t = np.arange(n_len, dtype=np.float64) / sample_rate
        tau = 0.0006 + 0.0014 * (1.0 - ev.stick_hardness)
        env = (1.0 - np.exp(-t / 0.00012)) * np.exp(-t / tau)
        raw = rng.standard_normal(n_len) * env

        # Bandpass emphasize woody/metallic impact band based on hardness & zone
        lo_hz = np.clip(1800.0 + 2500.0 * ev.stick_hardness, 400.0, nyq * 0.7)
        hi_hz = np.clip(6500.0 + 7500.0 * ev.stick_hardness, lo_hz + 500.0, nyq * 0.9)
        sos = butter(2, [lo_hz / nyq, hi_hz / nyq], btype="bandpass", output="sos")
        shaped = sosfilt(sos, raw)

        # Normalize peak of burst and scale by velocity & noise_mix
        peak = float(np.max(np.abs(shaped)))
        if peak > 1e-12:
            shaped = shaped / peak
        amp = noise_mix * (ev.velocity**1.2) * (0.5 + 0.5 * ev.stick_hardness)
        out[start : start + n_len] += amp * shaped

    return out
