"""Physical & Calibrated Modal Synthesis for Specialty Cymbals:
Splash, China, Meditative Gong, and 6" Accent Bell Chime.

Explicit Physical vs Empirical Separation:
- **Physical elements**:
  - Exact ZOH stateful complex 1-pole modal resonator bank (`z[n+1] = a*z[n] + b*u[n]`),
    supporting overlapping restrikes with continuous ringing phase.
  - Circular thin-shell frequency scaling (`m >= 2, n >= 0`) with geometry-dependent
    aspect ratios for small thin Splash plates, thick small Accent domes, and large
    dark Gongs.
  - Inverted-flange China cymbal mode-clustering + hollow `250–800 Hz` suppression
    inspired by the upturned rim geometry and calibrated against scalar band statistics
    of `File:China_cymbal_music.ogg` (CC BY-SA 4.0; analysis only, zero samples embedded).
  - Soft-felt mallet vs crisp wooden-stick raised-cosine^1.5 contact force pulse.
- **Empirical / musical layers (cleanly separated & toggleable)**:
  - High-frequency splash/china "trash wash" decaying band-limited noise (`trash_noise_level`).
  - Subtle stereo micro-width decorrelation for natural listening preview.

NOTE: Self-contained research module inside `cymbal-lab`; does NOT modify
CY1–CY5.5 cymbal models, `bonsho.py`, `cymbalium`, or `functone`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


LN_1000 = math.log(1000.0)


@dataclass(frozen=True)
class SpecialtySpec:
    """Parameters for a specialty cymbal or gong preset."""

    preset_id: str
    display_name: str
    kind: str  # "splash", "china", "gong", "accent_bell"
    diameter_in: float
    base_freq_hz: float
    mode_count: int
    t60_low_s: float
    t60_high_s: float
    contact_ms: float
    # Spectral shaping weights (physical radiation + flange/dome response)
    low_cut_hz: float
    band_focus_hz: float
    band_focus_q: float
    high_roll_hz: float
    # Doublet splitting / beating
    doublet_ratio: float
    # Cleanly separated empirical trash/wash noise transient
    trash_noise_level: float
    trash_noise_lo_hz: float
    trash_noise_hi_hz: float
    trash_noise_decay_s: float
    output_gain: float = 0.88
    seed: int = 20261227


def specialty_presets() -> Dict[str, SpecialtySpec]:
    """Return built-in specialty cymbal / gong presets."""
    return {
        "splash_8_thin": SpecialtySpec(
            preset_id="splash_8_thin",
            display_name='8" Thin Splash (Fast Bright)',
            kind="splash",
            diameter_in=8.0,
            base_freq_hz=410.0,
            mode_count=160,
            t60_low_s=1.45,
            t60_high_s=0.68,
            contact_ms=0.22,
            low_cut_hz=550.0,
            band_focus_hz=4200.0,
            band_focus_q=1.1,
            high_roll_hz=11500.0,
            doublet_ratio=0.0045,
            trash_noise_level=0.28,
            trash_noise_lo_hz=2800.0,
            trash_noise_hi_hz=13500.0,
            trash_noise_decay_s=0.14,
            seed=20260101,
        ),
        "splash_10_dark": SpecialtySpec(
            preset_id="splash_10_dark",
            display_name='10" Medium-Thin Splash (Warm Crisp)',
            kind="splash",
            diameter_in=10.0,
            base_freq_hz=315.0,
            mode_count=190,
            t60_low_s=2.05,
            t60_high_s=0.92,
            contact_ms=0.26,
            low_cut_hz=420.0,
            band_focus_hz=3100.0,
            band_focus_q=1.0,
            high_roll_hz=10200.0,
            doublet_ratio=0.0040,
            trash_noise_level=0.24,
            trash_noise_lo_hz=2200.0,
            trash_noise_hi_hz=12000.0,
            trash_noise_decay_s=0.19,
            seed=20260102,
        ),
        "china_18_trash": SpecialtySpec(
            preset_id="china_18_trash",
            display_name='18" Trash China (Calibrated Band Profile)',
            kind="china",
            diameter_in=18.0,
            base_freq_hz=185.0,
            mode_count=220,
            t60_low_s=3.60,
            t60_high_s=1.85,
            contact_ms=0.24,
            # Matches measured China_cymbal_music.ogg: hollow 250-800 Hz,
            # dominant 800-2000 Hz cluster (60-75%), strong 2-5 kHz sizzle (22-35%).
            low_cut_hz=820.0,
            band_focus_hz=1450.0,
            band_focus_q=1.9,
            high_roll_hz=5400.0,
            doublet_ratio=0.0085,
            trash_noise_level=0.42,
            trash_noise_lo_hz=1050.0,
            trash_noise_hi_hz=6800.0,
            trash_noise_decay_s=0.28,
            seed=20260103,
        ),
        "china_14_mini": SpecialtySpec(
            preset_id="china_14_mini",
            display_name='14" Mini China (Sharp Bark)',
            kind="china",
            diameter_in=14.0,
            base_freq_hz=255.0,
            mode_count=190,
            t60_low_s=2.40,
            t60_high_s=1.25,
            contact_ms=0.20,
            low_cut_hz=960.0,
            band_focus_hz=2050.0,
            band_focus_q=1.7,
            high_roll_hz=7200.0,
            doublet_ratio=0.0092,
            trash_noise_level=0.46,
            trash_noise_lo_hz=1400.0,
            trash_noise_hi_hz=8800.0,
            trash_noise_decay_s=0.20,
            seed=20260104,
        ),
        "gong_24_dark": SpecialtySpec(
            preset_id="gong_24_dark",
            display_name='24" Dark Meditative Gong (PD Reference Calibrated)',
            kind="gong",
            diameter_in=24.0,
            base_freq_hz=96.9,
            mode_count=20,
            t60_low_s=20.5,
            t60_high_s=9.5,
            contact_ms=5.2,
            low_cut_hz=55.0,
            band_focus_hz=194.0,
            band_focus_q=1.5,
            high_roll_hz=580.0,
            doublet_ratio=0.0042,
            trash_noise_level=0.04,
            trash_noise_lo_hz=180.0,
            trash_noise_hi_hz=900.0,
            trash_noise_decay_s=0.35,
            seed=20260105,
        ),
        "accent_6_bell": SpecialtySpec(
            preset_id="accent_6_bell",
            display_name='6" Thick Accent Bell Chime',
            kind="accent_bell",
            diameter_in=6.0,
            base_freq_hz=1180.0,
            mode_count=64,
            t60_low_s=6.4,
            t60_high_s=2.8,
            contact_ms=0.16,
            low_cut_hz=900.0,
            band_focus_hz=2850.0,
            band_focus_q=1.2,
            high_roll_hz=9800.0,
            doublet_ratio=0.0028,
            trash_noise_level=0.06,
            trash_noise_lo_hz=3000.0,
            trash_noise_hi_hz=12000.0,
            trash_noise_decay_s=0.04,
            seed=20260106,
        ),
    }


@dataclass
class SpecialtyStrike:
    time_s: float
    velocity: float = 0.85
    radius_norm: float = 0.78  # 0 = center/bell, 1 = edge/rim


@dataclass
class SpecialtyModeBank:
    freqs_hz: np.ndarray
    sigmas: np.ndarray
    weights: np.ndarray
    radial_orders: np.ndarray
    meta: Dict[str, object]


def build_specialty_modes(spec: SpecialtySpec) -> SpecialtyModeBank:
    """Build physical/calibrated eigenmodes for Splash, China, Gong, or Accent Bell."""
    rng = np.random.default_rng(spec.seed)
    freqs: List[float] = []
    sigmas: List[float] = []
    weights: List[float] = []
    r_ord: List[int] = []

    if spec.kind == "gong":
        # Calibrated directly to scalar peaks of Public Domain Gong_or_bell_vibrant.ogg:
        # 96.9 Hz (-3.8 dB), 193.8 Hz (0.0 dB), 325.7 Hz (-8.5 dB), 482.5 Hz (-19.9 dB)
        # plus gentle dark overtones with doublet splitting for meditative shimmer.
        gong_partials = [
            (96.9,  -3.8, 21.0, 0.36, 0),
            (193.8,  0.0, 19.5, 0.58, 1),
            (325.7, -8.5, 13.8, 0.92, 2),
            (482.5, -19.9, 10.5, 1.35, 3),
            (618.0, -34.0,  7.2, 1.75, 4),
            (795.0, -40.0,  5.5, 2.20, 5),
        ]
        for fc, rel_db, t60_s, df, k in gong_partials:
            amp = 10.0 ** (rel_db / 20.0)
            sig = LN_1000 / t60_s
            for sgn, f_p, pair_mul in ((-0.5, fc, 1.0), (+0.5, fc + df, 0.78)):
                freqs.append(f_p)
                sigmas.append(sig * (1.0 + 0.02 * (sgn > 0)))
                weights.append(amp * pair_mul)
                r_ord.append(k)
        # Fill remaining low-amplitude dark ambient shimmer pairs
        while len(freqs) < spec.mode_count:
            fc = float(rng.uniform(220.0, 680.0))
            df = max(0.3, spec.doublet_ratio * fc)
            sig = LN_1000 / float(rng.uniform(6.0, 12.0))
            amp = 0.018
            freqs.extend([fc, fc + df])
            sigmas.extend([sig, sig * 1.03])
            weights.extend([amp, amp * 0.72])
            r_ord.extend([2, 2])

    elif spec.kind == "china":
        # Anchored to measured dominant cluster of China_cymbal_music.ogg (1189..3117 Hz)
        # plus dense upturned-flange mode pairs that generate the iconic trashy bark.
        anchors = [1189.0, 1330.7, 1432.6, 1447.4, 1563.8, 1669.5, 2048.7, 3116.9]
        scale = spec.base_freq_hz / 185.0
        for idx, af in enumerate(anchors):
            fc = af * scale
            amp = 1.0 if idx < 2 else (0.72 if idx < 6 else 0.55)
            df = max(4.5, spec.doublet_ratio * fc * float(rng.uniform(0.7, 1.3)))
            sig = LN_1000 / (spec.t60_low_s * (0.95 - 0.04 * idx))
            for f_p, pm in ((fc, 1.0), (fc + df, 0.84)):
                freqs.append(f_p)
                sigmas.append(sig)
                weights.append(amp * pm)
                r_ord.append(idx % 5)

        n_pairs = max(1, (spec.mode_count - len(freqs)) // 2)
        for _ in range(n_pairs):
            # Log-uniform cluster concentrated in 850..5600 Hz (scaled)
            fc = scale * math.exp(float(rng.uniform(math.log(820.0), math.log(6200.0))))
            if fc > 15500.0:
                continue
            df = max(2.2, spec.doublet_ratio * fc * float(rng.uniform(0.4, 1.6)))
            rel = (fc - spec.band_focus_hz) / max(spec.band_focus_hz / spec.band_focus_q, 120.0)
            focus = math.exp(-0.5 * (rel ** 2))
            hp = (fc / spec.low_cut_hz) ** 2.6 / (1.0 + (fc / spec.low_cut_hz) ** 2.6)
            lp = 1.0 / (1.0 + (fc / spec.high_roll_hz) ** 2.4)
            w = hp * lp * (0.30 + 0.95 * focus) * float(rng.uniform(0.45, 1.15))
            # Smooth T60 decay from low_s to high_s
            u = float(np.clip((math.log(fc) - math.log(800.0)) / (math.log(8000.0) - math.log(800.0)), 0.0, 1.0))
            t60 = spec.t60_low_s * (1.0 - u) + spec.t60_high_s * u
            sig = LN_1000 / max(t60, 0.25)
            freqs.extend([fc, fc + df])
            sigmas.extend([sig, sig * 1.04])
            weights.extend([w, w * float(rng.uniform(0.65, 0.92))])
            r_ord.extend([int(rng.integers(0, 6)), int(rng.integers(0, 6))])

    else:
        # Thin circular shell (Splash) or thick small dome (Accent Bell)
        n_pairs = max(4, spec.mode_count // 2)
        f_min = spec.base_freq_hz
        f_max = 15800.0 if spec.kind == "splash" else 11500.0
        for i in range(n_pairs):
            if spec.kind == "accent_bell":
                # Glassy sparse inharmonic ratios (bell-like spacing)
                m = 2 + (i % 7)
                n = i // 7
                f_base = f_min * ((m ** 2 + 1.8 * n ** 2) / 4.0) ** 0.88
                fc = f_base * (1.0 + float(rng.uniform(-0.015, 0.015)))
            else:
                # Dense thin-plate splash spectrum
                u = (i + float(rng.uniform(0.15, 0.85))) / n_pairs
                fc = f_min * ((f_max / f_min) ** (u ** 0.92))
            if fc >= f_max:
                continue
            df = max(0.8, spec.doublet_ratio * fc * float(rng.uniform(0.5, 1.5)))
            hp = (fc / spec.low_cut_hz) ** 2.2 / (1.0 + (fc / spec.low_cut_hz) ** 2.2)
            lp = 1.0 / (1.0 + (fc / spec.high_roll_hz) ** 2.0)
            rel = (math.log(fc) - math.log(spec.band_focus_hz)) / max(1.1 / spec.band_focus_q, 0.35)
            focus = math.exp(-0.5 * (rel ** 2))
            w = hp * lp * (0.28 + 0.90 * focus) * float(rng.uniform(0.55, 1.25))
            u_d = float(np.clip((math.log(fc) - math.log(f_min)) / (math.log(f_max) - math.log(f_min)), 0.0, 1.0))
            t60 = spec.t60_low_s * ((spec.t60_high_s / spec.t60_low_s) ** u_d)
            if spec.kind == "splash":
                t60 *= float(rng.uniform(0.75, 1.28))
            sig = LN_1000 / max(t60, 0.15)
            freqs.extend([fc, fc + df])
            sigmas.extend([sig, sig * 1.03])
            weights.extend([w, w * float(rng.uniform(0.68, 0.94))])
            r_ord.extend([int(i % 6), int(i % 6)])

    return SpecialtyModeBank(
        freqs_hz=np.asarray(freqs, dtype=np.float64),
        sigmas=np.asarray(sigmas, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
        radial_orders=np.asarray(r_ord, dtype=np.int32),
        meta={
            "preset_id": spec.preset_id,
            "kind": spec.kind,
            "diameter_in": spec.diameter_in,
            "mode_count": len(freqs),
            "base_freq_hz": spec.base_freq_hz,
        },
    )


def _make_contact_pulse(velocity: float, contact_ms: float, sr: int) -> np.ndarray:
    v = float(np.clip(velocity, 0.01, 1.0))
    tc = (contact_ms * 1e-3) * (1.15 - 0.25 * v)
    n_len = max(4, int(round(tc * sr)))
    u = (np.arange(n_len, dtype=np.float64) + 0.5) / n_len
    pulse = np.power(np.sin(math.pi * u), 1.5)
    area = float(np.sum(pulse)) / sr
    if area > 0.0:
        pulse *= (v ** 1.18) / area
    return pulse


def _make_band_noise_burst(
    n_len: int,
    lo_hz: float,
    hi_hz: float,
    decay_s: float,
    velocity: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cleanly separated decaying band-limited trash/wash noise transient."""
    raw = rng.standard_normal(n_len)
    # FFT bandpass with smooth cosine-tapered edges (zero ringing, deterministic)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n_len, d=1.0 / sr)
    lo = max(40.0, lo_hz)
    hi = min(0.47 * sr, hi_hz)
    mask = np.zeros_like(freqs)
    inside = (freqs >= lo) & (freqs <= hi)
    mask[inside] = 1.0
    # Smooth shoulders
    edge = max(60.0, 0.22 * lo)
    lo_sh = (freqs >= max(0.0, lo - edge)) & (freqs < lo)
    mask[lo_sh] = 0.5 * (1.0 + np.cos(math.pi * (lo - freqs[lo_sh]) / edge))
    hi_edge = max(120.0, 0.18 * hi)
    hi_sh = (freqs > hi) & (freqs <= min(0.5 * sr, hi + hi_edge))
    mask[hi_sh] = 0.5 * (1.0 + np.cos(math.pi * (freqs[hi_sh] - hi) / hi_edge))
    y = np.fft.irfft(spec * mask, n=n_len)
    t = np.arange(n_len, dtype=np.float64) / sr
    # Fast soft attack (2 ms) + exponential decay
    atk = np.minimum(t / 0.002, 1.0)
    env = atk * np.exp(-t / max(decay_s, 0.02))
    y *= env * (velocity ** 1.15)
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


def render_specialty(
    spec: SpecialtySpec,
    strikes: List[SpecialtyStrike],
    duration_s: float,
    sample_rate: int = 48_000,
    enable_trash_noise: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], SpecialtyModeBank]:
    """Render a specialty cymbal or gong performance with exact ZOH modal bank."""
    bank = build_specialty_modes(spec)
    n_samples = int(round(duration_s * sample_rate))
    dt = 1.0 / sample_rate
    active = bank.freqs_hz < (0.48 * sample_rate)
    freqs = bank.freqs_hz[active]
    sigmas = bank.sigmas[active]
    weights = bank.weights[active]
    r_ord = bank.radial_orders[active]

    w0 = 2.0 * math.pi * freqs
    wd = np.sqrt(np.maximum(w0 * w0 - sigmas * sigmas, 1.0))
    p = -sigmas - 1j * wd
    a = np.exp(p * dt)
    b = (a - 1.0) / p
    gam = weights * (1.0 - 1j * (sigmas / wd))

    modal_out = np.zeros(n_samples, dtype=np.float64)
    noise_out = np.zeros(n_samples, dtype=np.float64)
    z = np.zeros(freqs.shape[0], dtype=np.complex128)
    rng = np.random.default_rng(spec.seed + 777)

    scheduled = []
    for st in sorted(strikes, key=lambda s: s.time_s):
        s0 = int(round(st.time_s * sample_rate))
        if s0 < 0 or s0 >= n_samples:
            continue
        r_pos = float(np.clip(st.radius_norm, 0.0, 1.0))
        # Spatial emphasis: edge hits excite high radial orders more strongly
        spatial = 0.55 + 0.45 * np.cos(math.pi * r_pos * (0.4 + 0.25 * r_ord))
        drv = b * spatial
        pulse = _make_contact_pulse(st.velocity, spec.contact_ms, sample_rate)
        scheduled.append((s0, pulse, drv))

        if enable_trash_noise and spec.trash_noise_level > 0.0:
            n_len = min(n_samples - s0, int(round(min(duration_s, 6.0 * spec.trash_noise_decay_s) * sample_rate)))
            if n_len > 32:
                burst = _make_band_noise_burst(
                    n_len,
                    spec.trash_noise_lo_hz,
                    spec.trash_noise_hi_hz,
                    spec.trash_noise_decay_s,
                    st.velocity,
                    sample_rate,
                    rng,
                )
                noise_out[s0 : s0 + n_len] += spec.trash_noise_level * burst

    cur = 0
    for idx, (s0, pulse, drv) in enumerate(scheduled):
        if s0 > cur:
            _render_free_decay_span(z, a, gam, modal_out[cur:s0])
            cur = s0
        p_end = min(n_samples, s0 + pulse.shape[0])
        for n in range(s0, p_end):
            z = a * z + drv * pulse[n - s0]
            modal_out[n] = float(np.sum(gam.real * z.real - gam.imag * z.imag))
        cur = p_end
        if idx + 1 < len(scheduled) and scheduled[idx + 1][0] < cur:
            cur = scheduled[idx + 1][0]
    if cur < n_samples:
        _render_free_decay_span(z, a, gam, modal_out[cur:n_samples])

    pk_m = float(np.max(np.abs(modal_out))) if modal_out.size else 0.0
    if pk_m > 1e-12:
        modal_out *= 0.72 / pk_m
    modal_out *= spec.output_gain
    noise_out *= spec.output_gain

    mixed = modal_out + noise_out
    pk = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if pk > 0.96:
        sc = 0.96 / pk
        mixed *= sc
        modal_out *= sc
        noise_out *= sc

    return mixed, {"modal": modal_out, "trash_noise": noise_out}, bank
