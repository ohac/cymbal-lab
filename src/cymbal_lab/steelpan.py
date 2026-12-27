"""Physical Modal Synthesis model of a Steelpan (Steel Drum / スティールパン).

Acoustics summary (Rossing et al.):
- Each hammered note region on the concave steel bowl behaves like a locally tuned
  shallow curved shell whose lowest 3 eigenmodes are intentionally tuned near
  **1 : 2 : 3** (fundamental `f0`, octave `2*f0`, compound fifth `3*f0`).
- Higher un-tuned shell modes (`~4.1..7.8 * f0`) decay much faster, giving the
  crisp metallic ping right on the rubber-mallet attack.
- Struck notes also excite faint **sympathetic crosstalk** from neighboring notes
  sharing the same steel drum skirt (toggleable via `sympathetic_level`).
- Exciter: soft rubber-tipped steelpan mallet contact pulse (`1.1–2.0 ms`).

NOTE: Self-contained research module inside `cymbal-lab`; does NOT modify
CY1–CY5.5, `bonsho.py`, `specialty_cymbals.py`, `metallic_bells.py`, `cymbalium`,
or `functone`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


LN_1000 = math.log(1000.0)


@dataclass(frozen=True)
class SteelpanSpec:
    """Physical and musical parameters for a steelpan drum."""

    preset_id: str
    display_name: str
    # Typical tuned note partials: (ratio_to_f0, rel_db, t60_s, doublet_ratio)
    partials: Tuple[Tuple[float, float, float, float], ...]
    contact_ms: float = 1.45
    harmonic_bloom: float = 0.08     # Subtle quadratic-style 2f/3f shimmer
    sympathetic_level: float = 0.055 # Neighboring note crosstalk on same drum
    mallet_thump_level: float = 0.06
    overtone_complexity: float = 0.0 # 0.0 = clean 1:2:3, 1.0 = high, 2.0 = ultra oil-drum
    output_gain: float = 0.88
    seed: int = 20261227


def steelpan_presets() -> Dict[str, SteelpanSpec]:
    """Return built-in steelpan presets (Lead Tenor, Double Second, Complex)."""
    return {
        "tenor_lead": SteelpanSpec(
            preset_id="tenor_lead",
            display_name="Tenor Lead Steelpan (Clean 1:2:3)",
            partials=(
                (1.000,   0.0, 2.35, 0.0022),  # Tuned fundamental
                (2.002,  -4.2, 1.85, 0.0030),  # Tuned octave (+tiny warmth detune)
                (3.005, -10.5, 1.32, 0.0036),  # Tuned compound fifth
                (4.060, -21.0, 0.55, 0.0050),  # Untuned shell ping
                (5.230, -25.5, 0.36, 0.0062),
                (6.810, -31.0, 0.22, 0.0075),
            ),
            contact_ms=1.25,
            harmonic_bloom=0.10,
            sympathetic_level=0.055,
            mallet_thump_level=0.06,
            overtone_complexity=0.0,
            seed=20260301,
        ),
        "tenor_rich_complex": SteelpanSpec(
            preset_id="tenor_rich_complex",
            display_name="Tenor Lead Steelpan (Rich Complex Hammered)",
            partials=(
                (1.000,   0.0, 2.45, 0.0028),
                (2.003,  -3.2, 1.95, 0.0038),
                (3.008,  -7.5, 1.50, 0.0046),
                (4.090, -13.0, 0.92, 0.0062),
                (5.190, -16.5, 0.68, 0.0075),
                (6.480, -19.5, 0.52, 0.0088),
            ),
            contact_ms=0.95,
            harmonic_bloom=0.16,
            sympathetic_level=0.11,
            mallet_thump_level=0.08,
            overtone_complexity=0.65,
            seed=20260303,
        ),
        "tenor_wild_drum": SteelpanSpec(
            preset_id="tenor_wild_drum",
            display_name="Oil-Drum Steelpan (High Overtone Complexity)",
            partials=(
                (1.000,   0.0, 2.55, 0.0036),
                (2.005,  -2.5, 2.05, 0.0048),
                (3.012,  -5.8, 1.60, 0.0060),
                (4.140,  -9.5, 1.10, 0.0080),
                (5.280, -12.5, 0.85, 0.0095),
                (6.620, -15.5, 0.65, 0.0110),
            ),
            contact_ms=0.78,
            harmonic_bloom=0.22,
            sympathetic_level=0.15,
            mallet_thump_level=0.09,
            overtone_complexity=1.0,
            seed=20260304,
        ),
        "tenor_ultra_complex": SteelpanSpec(
            preset_id="tenor_ultra_complex",
            display_name="Oil-Drum Steelpan (Ultra Complex Hammered)",
            partials=(
                (1.000,   0.0, 2.75, 0.0048),
                (2.009,  -1.8, 2.25, 0.0062),
                (3.020,  -4.4, 1.78, 0.0076),
                (4.170,  -7.2, 1.28, 0.0098),
                (5.360,  -9.8, 1.02, 0.0118),
                (6.790, -12.0, 0.82, 0.0138),
            ),
            contact_ms=0.62,
            harmonic_bloom=0.28,
            sympathetic_level=0.21,
            mallet_thump_level=0.11,
            overtone_complexity=1.45,
            seed=20260305,
        ),
        "tenor_full_oil_drum": SteelpanSpec(
            preset_id="tenor_full_oil_drum",
            display_name="Oil-Drum Steelpan (Maximum Shimmering Complexity)",
            partials=(
                (1.000,   0.0, 2.95, 0.0060),
                (2.014,  -1.2, 2.45, 0.0078),
                (3.031,  -3.2, 1.98, 0.0094),
                (4.210,  -5.6, 1.48, 0.0120),
                (5.480,  -7.8, 1.22, 0.0145),
                (6.950,  -9.8, 1.00, 0.0168),
            ),
            contact_ms=0.48,
            harmonic_bloom=0.35,
            sympathetic_level=0.28,
            mallet_thump_level=0.13,
            overtone_complexity=2.0,
            seed=20260306,
        ),
        "double_second": SteelpanSpec(
            preset_id="double_second",
            display_name="Double Second Steelpan (Warm Mellow)",
            partials=(
                (1.000,   0.0, 2.85, 0.0018),
                (2.001,  -6.0, 2.15, 0.0026),
                (2.998, -12.5, 1.48, 0.0032),
                (4.110, -24.0, 0.52, 0.0046),
                (5.380, -29.0, 0.32, 0.0058),
            ),
            contact_ms=1.75,
            harmonic_bloom=0.07,
            sympathetic_level=0.065,
            mallet_thump_level=0.07,
            seed=20260302,
        ),
    }


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _make_rubber_mallet_pulse(velocity: float, contact_ms: float, sr: int) -> np.ndarray:
    v = float(np.clip(velocity, 0.01, 1.0))
    tc = (contact_ms * 1e-3) * (1.22 - 0.34 * v)
    n_len = max(6, int(round(tc * sr)))
    u = (np.arange(n_len, dtype=np.float64) + 0.5) / n_len
    pulse = np.power(np.sin(math.pi * u), 1.65)
    area = float(np.sum(pulse)) / sr
    if area > 0.0:
        pulse *= (v ** 1.15) / area
    return pulse


def _make_mallet_thump(velocity: float, f0: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    n_len = int(round(0.022 * sr))
    t = np.arange(n_len, dtype=np.float64) / sr
    raw = rng.standard_normal(n_len)
    sp = np.fft.rfft(raw)
    fr = np.fft.rfftfreq(n_len, d=1.0 / sr)
    fc = min(3800.0, max(900.0, 2.4 * f0))
    mask = np.exp(-0.5 * ((fr - fc) / (0.55 * fc)) ** 2)
    y = np.fft.irfft(sp * mask, n=n_len)
    y *= np.exp(-t / 0.0030) * (velocity ** 1.15)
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


def render_steelpan_note(
    spec: SteelpanSpec,
    midi_note: float,
    velocity: float,
    duration_s: float,
    sample_rate: int = 48_000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a single tuned steelpan note with 1:2:3 shell modes + sympathetic crosstalk."""
    if rng is None:
        rng = np.random.default_rng(spec.seed + int(round(midi_note * 13)))
    n_samples = int(round(duration_s * sample_rate))
    dt = 1.0 / sample_rate
    nyq = 0.48 * sample_rate
    f0 = midi_to_hz(midi_note)

    freqs_l: List[float] = []
    sigmas_l: List[float] = []
    weights_l: List[float] = []

    # Main tuned note dimple (doublet split for lively steel shimmer)
    cx = float(np.clip(spec.overtone_complexity, 0.0, 2.0))
    for ratio, rel_db, t60_s, df_r in spec.partials:
        fc = f0 * ratio
        if fc >= nyq:
            continue
        # Higher velocities boost 2f/3f slightly (mimics quadratic shell coupling!)
        vel_boost = 1.0 + spec.harmonic_bloom * (velocity ** 1.3) * max(0.0, min(ratio - 1.0, 2.0))
        amp = (10.0 ** (rel_db / 20.0)) * vel_boost
        sig = LN_1000 / max(t60_s, 0.1)
        df = max(0.35, fc * df_r * (1.0 + 0.55 * cx))
        for f_p, s_mul, w_mul in ((fc, 1.0, 1.0), (fc + df, 1.04, min(0.95, 0.72 + 0.12 * cx))):
            if f_p < nyq:
                freqs_l.append(f_p)
                sigmas_l.append(sig * s_mul)
                weights_l.append(amp * w_mul)

    # Extra hammered-shell inharmonic overtone cluster scaled by `overtone_complexity`
    if cx > 1e-4:
        # At cx=1.0 -> 18 pairs (unchanged ST06); at cx=2.0 -> 52 dense skirt/rim pairs!
        extra_count = int(round(18 * cx)) if cx <= 1.0 else int(round(18 + 34 * (cx - 1.0)))
        r_lo = 2.35 if cx <= 1.0 else (2.35 - 0.85 * min(cx - 1.0, 1.0))
        r_hi = 13.5 if cx <= 1.0 else (13.5 + 4.5 * min(cx - 1.0, 1.0))
        amp_scale = cx if cx <= 1.0 else (1.0 + 0.65 * (cx - 1.0))
        for _ in range(extra_count):
            ratio = float(rng.uniform(r_lo, r_hi))
            fc = f0 * ratio
            if fc >= nyq:
                continue
            amp = amp_scale * float(rng.uniform(0.035, 0.14)) / (1.0 + 0.07 * ratio)
            t60 = float(rng.uniform(0.35, 1.35 + 0.45 * max(0.0, cx - 1.0))) * (1.15 - 0.04 * min(ratio, 14.0))
            sig = LN_1000 / max(t60, 0.12)
            df = max(0.8, fc * float(rng.uniform(0.004, 0.014 + 0.006 * max(0.0, cx - 1.0))))
            freqs_l.extend([fc, fc + df])
            sigmas_l.extend([sig, sig * 1.05])
            weights_l.extend([amp, amp * 0.78])

    # Faint sympathetic crosstalk from neighboring note regions on the same drum
    if spec.sympathetic_level > 0.0:
        sym_notes = [(7, 1.0), (12, 0.85), (-5, 0.70), (4, 0.55)]
        if cx > 1.0:
            sym_notes.extend([(10, 0.48), (14, 0.42), (-7, 0.52), (19, 0.36)])
        for semi_off, lvl in sym_notes:
            fn = midi_to_hz(midi_note + semi_off)
            if fn < nyq:
                freqs_l.append(fn)
                sigmas_l.append(LN_1000 / (2.0 + 0.6 * max(0.0, cx - 1.0)))
                weights_l.append(spec.sympathetic_level * lvl)

    freqs = np.asarray(freqs_l, dtype=np.float64)
    sigmas = np.asarray(sigmas_l, dtype=np.float64)
    weights = np.asarray(weights_l, dtype=np.float64)

    w0 = 2.0 * math.pi * freqs
    wd = np.sqrt(np.maximum(w0 * w0 - sigmas * sigmas, 1.0))
    p = -sigmas - 1j * wd
    a = np.exp(p * dt)
    b = (a - 1.0) / p
    gam = weights * (1.0 - 1j * (sigmas / wd))

    out = np.zeros(n_samples, dtype=np.float64)
    z = np.zeros(freqs.shape[0], dtype=np.complex128)
    pulse = _make_rubber_mallet_pulse(velocity, spec.contact_ms, sample_rate)
    p_end = min(n_samples, pulse.shape[0])
    for n in range(p_end):
        z = a * z + b * pulse[n]
        out[n] = float(np.sum(gam.real * z.real - gam.imag * z.imag))
    if p_end < n_samples:
        _render_free_decay_span(z, a, gam, out[p_end:])

    pk = float(np.max(np.abs(out))) if out.size else 0.0
    if pk > 1e-12:
        out *= (0.72 * (velocity ** 0.85)) / pk

    # Subtle gentle nonlinear tanh warmth on strong hits (mimics shallow-shell bloom)
    drive = 1.0 + 0.55 * (velocity ** 1.4)
    out = np.tanh(drive * out) / math.tanh(drive)

    if spec.mallet_thump_level > 0.0:
        th = _make_mallet_thump(velocity, f0, sample_rate, rng)
        end = min(n_samples, th.shape[0])
        out[:end] += spec.mallet_thump_level * th[:end]

    return out * spec.output_gain


def render_steelpan_sequence(
    spec: SteelpanSpec,
    notes: List[Tuple[float, float, float]],  # (time_s, midi_note, velocity)
    duration_s: float,
    sample_rate: int = 48_000,
) -> np.ndarray:
    """Render a multi-note steelpan phrase (overlapping ringing decay)."""
    n_samples = int(round(duration_s * sample_rate))
    mix = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(spec.seed)
    for t_s, midi, vel in sorted(notes, key=lambda e: e[0]):
        s0 = int(round(t_s * sample_rate))
        if s0 < 0 or s0 >= n_samples:
            continue
        tail = min(duration_s - t_s, 3.6)
        seg = render_steelpan_note(spec, midi, vel, tail, sample_rate=sample_rate, rng=rng)
        end = min(n_samples, s0 + seg.shape[0])
        mix[s0:end] += seg[: end - s0]
    pk = float(np.max(np.abs(mix))) if mix.size else 0.0
    if pk > 0.94:
        mix *= 0.94 / pk
    return mix
