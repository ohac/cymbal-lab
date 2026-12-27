"""Physical & Calibrated Modal Synthesis for Metallic Bells & Percussion:
Boxing Ring Bell, Cowbell, Agogô, Triangle, and Tibetan Singing Bowl.

Explicit Physical vs Empirical Separation:
- **Physical elements**:
  - Exact ZOH stateful complex 1-pole modal resonator bank (`z[n+1] = a*z[n] + b*u[n]`),
    preserving continuous ringing phase across rapid overlapping strikes (e.g., boxing
    bell *ding-ding-ding* round start).
  - Doublet splitting (`Δf`) for azimuthal asymmetry / *unari* shimmer on singing bowl
    and steel ring bell.
  - Raised-cosine^1.5 hard steel-hammer vs wooden-stick contact force pulses.
- **Calibrated scalar partial tables** (analysis only, zero external audio embedded):
  - `singing_bowl`: Wikimedia `Small_tibetan_singing_bowl.ogg` (CC BY-SA 4.0) —
    exact Rayleigh ring ratios `1.000 : 2.825 : 5.315 : 8.341`.
  - `agogo_low` / `agogo_high`: Wikimedia `Agogo.ogg` (Public Domain).
  - `cowbell`: Wikimedia `Cowbell.ogg` (Public Domain).
  - `triangle`: Wikimedia `LatinTriangle.ogg` (Public Domain).
  - `boxing_bell`: Physics-based clamped steel dome bell (no Wikimedia reference found).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


LN_1000 = math.log(1000.0)


@dataclass(frozen=True)
class MetallicBellSpec:
    """Modal specification for a metallic bell or bar percussion instrument."""

    preset_id: str
    display_name: str
    # Tuple of (freq_hz, rel_db, t60_s, doublet_df_hz, doublet_amp_ratio)
    partials: Tuple[Tuple[float, float, float, float, float], ...]
    contact_ms: float = 0.18
    clack_level: float = 0.08
    clack_center_hz: float = 3400.0
    output_gain: float = 0.88
    seed: int = 20261227


def metallic_bell_presets() -> Dict[str, MetallicBellSpec]:
    """Return built-in metallic bell & percussion presets."""
    return {
        "boxing_bell": MetallicBellSpec(
            preset_id="boxing_bell",
            display_name="Boxing Ring Bell / Fight Gong (Steel Dome, ~705 Hz)",
            partials=(
                (705.0,   -3.5, 4.6, 2.2, 0.72),
                (1412.0,  -0.5, 3.8, 3.8, 0.78),
                (1795.0,  -1.8, 3.2, 4.6, 0.75),
                (2380.0,   0.0, 2.9, 5.4, 0.80),
                (2925.0,  -3.2, 2.4, 6.2, 0.74),
                (3690.0,  -5.5, 1.9, 7.8, 0.70),
                (4580.0,  -8.0, 1.5, 9.2, 0.66),
                (5720.0, -12.5, 1.0, 11.0, 0.60),
                (7150.0, -18.0, 0.65, 14.0, 0.55),
            ),
            contact_ms=0.14,
            clack_level=0.22,
            clack_center_hz=4200.0,
            seed=20260201,
        ),
        "cowbell": MetallicBellSpec(
            preset_id="cowbell",
            display_name="Latin Cowbell (PD Reference Calibrated)",
            partials=(
                (625.0,  -6.5, 0.52, 4.5, 0.62),
                (637.4,  -4.0, 0.50, 3.8, 0.58),
                (666.4,  -2.8, 0.48, 3.2, 0.65),
                (682.2,   0.0, 0.55, 4.0, 0.70),
                (1269.8, -10.5, 0.34, 6.5, 0.58),
                (1737.6,  -8.5, 0.28, 8.2, 0.60),
                (2059.4, -15.5, 0.22, 9.0, 0.52),
                (2910.0, -21.0, 0.14, 12.0, 0.45),
            ),
            contact_ms=0.22,
            clack_level=0.18,
            clack_center_hz=2800.0,
            seed=20260202,
        ),
        "agogo_low": MetallicBellSpec(
            preset_id="agogo_low",
            display_name="Agogô Low Bell (PD Reference Calibrated, 1016 Hz)",
            partials=(
                (1015.9,   0.0, 1.35, 3.2, 0.66),
                (2095.0, -14.0, 0.90, 5.1, 0.55),
                (4175.6, -15.5, 0.55, 8.4, 0.60),
                (5411.4, -16.5, 0.42, 10.2, 0.56),
            ),
            contact_ms=0.16,
            clack_level=0.14,
            clack_center_hz=3800.0,
            seed=20260203,
        ),
        "agogo_high": MetallicBellSpec(
            preset_id="agogo_high",
            display_name="Agogô High Bell (PD Reference Calibrated, 1424 Hz)",
            partials=(
                (1424.1,   0.0, 1.15, 3.8, 0.68),
                (2920.0, -15.0, 0.78, 6.2, 0.56),
                (7528.0, -17.0, 0.36, 12.5, 0.54),
                (8355.6, -19.5, 0.30, 14.0, 0.50),
            ),
            contact_ms=0.14,
            clack_level=0.15,
            clack_center_hz=4500.0,
            seed=20260204,
        ),
        "triangle": MetallicBellSpec(
            preset_id="triangle",
            display_name="Latin Triangle (PD Reference Calibrated)",
            partials=(
                (4751.9, -15.0, 5.2, 4.2, 0.72),
                (5212.0,  -9.5, 4.8, 4.8, 0.76),
                (6542.1,   0.0, 4.4, 5.6, 0.80),
                (8515.9, -14.5, 3.6, 7.2, 0.70),
                (10820.0, -19.5, 2.7, 9.0, 0.65),
                (13240.0, -24.0, 1.9, 11.5, 0.60),
            ),
            contact_ms=0.10,
            clack_level=0.10,
            clack_center_hz=7200.0,
            seed=20260205,
        ),
        "singing_bowl": MetallicBellSpec(
            preset_id="singing_bowl",
            display_name="Small Tibetan Singing Bowl (CC BY-SA 4.0 Calibrated, 352.4 Hz)",
            partials=(
                (352.4,   0.0, 26.0, 0.78, 0.82),
                (995.7,  -3.0, 17.5, 1.65, 0.80),
                (1872.9, -7.4, 11.5, 2.90, 0.76),
                (2939.3, -18.0, 7.2, 4.40, 0.72),
                (4190.0, -28.0, 4.5, 6.10, 0.66),
            ),
            contact_ms=1.65,
            clack_level=0.04,
            clack_center_hz=1900.0,
            seed=20260206,
        ),
    }


def _make_pulse(velocity: float, contact_ms: float, sr: int) -> np.ndarray:
    v = float(np.clip(velocity, 0.01, 1.0))
    tc = (contact_ms * 1e-3) * (1.14 - 0.24 * v)
    n_len = max(4, int(round(tc * sr)))
    u = (np.arange(n_len, dtype=np.float64) + 0.5) / n_len
    pulse = np.power(np.sin(math.pi * u), 1.5)
    area = float(np.sum(pulse)) / sr
    if area > 0.0:
        pulse *= (v ** 1.18) / area
    return pulse


def _make_clack(velocity: float, center_hz: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    n_len = int(round(0.018 * sr))
    raw = rng.standard_normal(n_len)
    sp = np.fft.rfft(raw)
    fr = np.fft.rfftfreq(n_len, d=1.0 / sr)
    bw = max(500.0, 0.55 * center_hz)
    mask = np.exp(-0.5 * ((fr - center_hz) / bw) ** 2)
    y = np.fft.irfft(sp * mask, n=n_len)
    t = np.arange(n_len, dtype=np.float64) / sr
    y *= np.exp(-t / 0.0022) * (velocity ** 1.15)
    pk = float(np.max(np.abs(y)))
    if pk > 1e-12:
        y /= pk
    return y


def _render_free_decay_span(
    z: np.ndarray,
    a: np.ndarray,
    gam: np.ndarray,
    out: np.ndarray,
    chunk: int = 512,
) -> None:
    n = out.shape[0]
    if n == 0 or not np.any(z):
        return
    t_idx = np.arange(1, min(chunk, n) + 1, dtype=np.float64)[:, None]
    log_a = np.log(a)[None, :]
    v_full = np.exp(t_idx * log_a)
    a_chunk = a ** chunk
    pos = 0
    while pos < n:
        c = min(chunk, n - pos)
        w = gam * z
        v = v_full[:c, :]
        out[pos : pos + c] = v.real @ w.real - v.imag @ w.imag
        z *= a_chunk if c == chunk else (a ** c)
        pos += c


def render_metallic_bell(
    spec: MetallicBellSpec,
    events: List[Tuple[float, float]],  # (time_s, velocity)
    duration_s: float,
    sample_rate: int = 48_000,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render metallic bell events with exact stateful ZOH complex modal resonators."""
    n_samples = int(round(duration_s * sample_rate))
    dt = 1.0 / sample_rate
    nyq = 0.48 * sample_rate

    freqs_l: List[float] = []
    sigmas_l: List[float] = []
    weights_l: List[float] = []

    for fc, rel_db, t60_s, df_hz, pair_mul in spec.partials:
        amp = 10.0 ** (rel_db / 20.0)
        sig = LN_1000 / max(t60_s, 0.08)
        for f_p, s_mul, w_mul in ((fc, 1.0, 1.0), (fc + df_hz, 1.02, pair_mul)):
            if 15.0 < f_p < nyq:
                freqs_l.append(f_p)
                sigmas_l.append(sig * s_mul)
                weights_l.append(amp * w_mul)

    freqs = np.asarray(freqs_l, dtype=np.float64)
    sigmas = np.asarray(sigmas_l, dtype=np.float64)
    weights = np.asarray(weights_l, dtype=np.float64)

    w0 = 2.0 * math.pi * freqs
    wd = np.sqrt(np.maximum(w0 * w0 - sigmas * sigmas, 1.0))
    p = -sigmas - 1j * wd
    a = np.exp(p * dt)
    b = (a - 1.0) / p
    gam = weights * (1.0 - 1j * (sigmas / wd))

    bell_out = np.zeros(n_samples, dtype=np.float64)
    clack_out = np.zeros(n_samples, dtype=np.float64)
    z = np.zeros(freqs.shape[0], dtype=np.complex128)
    rng = np.random.default_rng(spec.seed + 313)

    scheduled = []
    for t_s, vel in sorted(events, key=lambda e: e[0]):
        s0 = int(round(t_s * sample_rate))
        if s0 < 0 or s0 >= n_samples:
            continue
        pulse = _make_pulse(vel, spec.contact_ms, sample_rate)
        scheduled.append((s0, pulse))
        if spec.clack_level > 0.0:
            cl = _make_clack(vel, spec.clack_center_hz, sample_rate, rng)
            end = min(n_samples, s0 + cl.shape[0])
            clack_out[s0:end] += spec.clack_level * cl[: end - s0]

    cur = 0
    for idx, (s0, pulse) in enumerate(scheduled):
        if s0 > cur:
            _render_free_decay_span(z, a, gam, bell_out[cur:s0])
            cur = s0
        p_end = min(n_samples, s0 + pulse.shape[0])
        for n in range(s0, p_end):
            z = a * z + b * pulse[n - s0]
            bell_out[n] = float(np.sum(gam.real * z.real - gam.imag * z.imag))
        cur = p_end
        if idx + 1 < len(scheduled) and scheduled[idx + 1][0] < cur:
            cur = scheduled[idx + 1][0]
    if cur < n_samples:
        _render_free_decay_span(z, a, gam, bell_out[cur:n_samples])

    pk_b = float(np.max(np.abs(bell_out))) if bell_out.size else 0.0
    if pk_b > 1e-12:
        bell_out *= 0.72 / pk_b
    bell_out *= spec.output_gain
    clack_out *= spec.output_gain

    mixed = bell_out + clack_out
    pk = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if pk > 0.96:
        sc = 0.96 / pk
        mixed *= sc
        bell_out *= sc
        clack_out *= sc

    return mixed, {"bell": bell_out, "clack": clack_out}
