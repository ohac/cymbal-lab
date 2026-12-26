"""Reference recording analysis tools for CY4.

Extends CY1/CY2/CY3 acoustic analysis with:
- Direct archive reading (.wav, .zip multi-channel, .h2drumkit tar.gz) + SHA-256 provenance
- Attack time (10%-90% and onset-to-peak), Peak/RMS/Crest, estimated noise floor
- 1/3-octave band energy & Schroeder/linear-regression T20, T30, estimated T60
- Narrowband resonance peak detection (global & late tail) and close-pair beating
- ESPRIT / Matrix Pencil damped-sinusoid tail estimation (with explicit physical caveats)
- Time-varying Spectral Centroid, Spectral Flux, envelope modulation, autocorrelation,
  and high-frequency wash growth/decay metrics.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, find_peaks, hilbert, resample_poly, sosfiltfilt, stft

from .analysis import (
    ANALYSIS_BANDS,
    compute_basic_metrics,
    compute_rms_envelope,
    compute_spectral_centroid_curve,
)


# Standard ISO 1/3-octave center frequencies relevant to ride cymbals (100 Hz - 16 kHz)
THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = (
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0,
    800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0,
    5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
)


@dataclass
class LoadedReferenceAudio:
    """In-memory mono float64 waveform loaded for analysis-only (never used for synthesis)."""

    audio: np.ndarray
    sample_rate: int
    orig_sample_rate: int
    orig_channels: int
    orig_dtype: str
    channel_used: str
    sha256: str
    source_desc: str


def _pcm_to_float64(raw: np.ndarray) -> np.ndarray:
    if np.issubdtype(raw.dtype, np.floating):
        return raw.astype(np.float64)
    if raw.dtype == np.int16:
        return raw.astype(np.float64) / 32768.0
    if raw.dtype == np.int32:
        return raw.astype(np.float64) / 2147483648.0
    if raw.dtype == np.uint8:
        return (raw.astype(np.float64) - 128.0) / 128.0
    return raw.astype(np.float64) / max(float(np.iinfo(raw.dtype).max), 1.0)


def _decode_wav_bytes(
    data: bytes,
    channel_index: Optional[int] = None,
    target_sr: Optional[int] = None,
    source_desc: str = "",
) -> LoadedReferenceAudio:
    sha256 = hashlib.sha256(data).hexdigest()
    sr, raw = wavfile.read(io.BytesIO(data))
    orig_dtype = str(raw.dtype)
    arr = _pcm_to_float64(raw)
    if arr.ndim == 1:
        orig_ch = 1
        mono = arr
        ch_used = "mono(0)"
    else:
        orig_ch = int(arr.shape[1])
        if channel_index is not None:
            idx = int(channel_index)
            if idx < 0 or idx >= orig_ch:
                raise IndexError(f"channel_index {idx} out of range for {orig_ch}-channel WAV")
            mono = arr[:, idx]
            ch_used = f"ch{idx + 1}(0idx={idx})"
        else:
            mono = np.mean(arr, axis=1)
            ch_used = f"mean({orig_ch}ch)"

    out_sr = int(sr)
    if target_sr is not None and int(target_sr) != out_sr:
        g = math.gcd(int(target_sr), out_sr)
        mono = resample_poly(mono, up=int(target_sr) // g, down=out_sr // g)
        out_sr = int(target_sr)

    return LoadedReferenceAudio(
        audio=np.ascontiguousarray(mono, dtype=np.float64),
        sample_rate=out_sr,
        orig_sample_rate=int(sr),
        orig_channels=orig_ch,
        orig_dtype=orig_dtype,
        channel_used=ch_used,
        sha256=sha256,
        source_desc=source_desc,
    )


def load_reference_audio(
    path: str | Path,
    member: Optional[str] = None,
    channel_index: Optional[int] = None,
    target_sr: Optional[int] = None,
) -> LoadedReferenceAudio:
    """Load a mono analysis waveform from a plain WAV, ZIP archive, or .h2drumkit (tar.gz)."""
    p = Path(path)
    if member is None:
        data = p.read_bytes()
        return _decode_wav_bytes(data, channel_index=channel_index, target_sr=target_sr, source_desc=str(p))

    suffix = p.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            data = zf.read(member)
        return _decode_wav_bytes(
            data,
            channel_index=channel_index,
            target_sr=target_sr,
            source_desc=f"{p.name}::{member}",
        )
    if suffix in (".h2drumkit", ".gz", ".tgz", ".tar"):
        with tarfile.open(p, "r:*") as tf:
            fobj = tf.extractfile(member)
            if fobj is None:
                raise FileNotFoundError(f"Member {member} not found in {p}")
            data = fobj.read()
        return _decode_wav_bytes(
            data,
            channel_index=channel_index,
            target_sr=target_sr,
            source_desc=f"{p.name}::{member}",
        )
    raise ValueError(f"Unsupported archive format: {p}")


def detect_onset_and_attack(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Measure onset sample, peak sample, 10%-90% rise time, and onset-to-peak attack time."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < 32:
        return {
            "onset_s": 0.0,
            "peak_s": 0.0,
            "attack_onset_to_peak_ms": 0.0,
            "attack_10_90_ms": 0.0,
            "noise_floor_dbfs": -120.0,
        }

    abs_x = np.abs(x)
    peak_idx = int(np.argmax(abs_x))
    peak_val = float(abs_x[peak_idx])
    if peak_val <= 1e-12:
        return {
            "onset_s": 0.0,
            "peak_s": 0.0,
            "attack_onset_to_peak_ms": 0.0,
            "attack_10_90_ms": 0.0,
            "noise_floor_dbfs": -120.0,
        }

    # Short 1 ms smoothing envelope around the attack
    win_n = max(5, int(round(0.001 * sample_rate)))
    kernel = np.ones(win_n, dtype=np.float64) / win_n
    env = np.sqrt(np.convolve(x * x, kernel, mode="same"))
    env_peak_idx = int(np.argmax(env))
    env_peak = float(env[env_peak_idx])

    # Search backwards from peak (up to 40 ms) for first crossing of 5%, 10%, 90%
    search_start = max(0, peak_idx - int(0.040 * sample_rate))
    seg_abs = abs_x[search_start : peak_idx + 1]
    above_05 = np.where(seg_abs >= 0.05 * peak_val)[0]
    onset_idx = search_start + int(above_05[0]) if above_05.size else search_start

    seg_env = env[max(0, env_peak_idx - int(0.040 * sample_rate)) : env_peak_idx + 1]
    above_10 = np.where(seg_env >= 0.10 * env_peak)[0]
    above_90 = np.where(seg_env >= 0.90 * env_peak)[0]
    if above_10.size and above_90.size:
        t_10_90_ms = max(0.0, (int(above_90[0]) - int(above_10[0])) * 1000.0 / sample_rate)
    else:
        t_10_90_ms = 0.0

    # Estimate noise floor from pre-onset (if >= 20 ms) or quietest 100 ms frame at tail
    if onset_idx >= int(0.020 * sample_rate):
        nf_seg = x[: max(16, onset_idx - int(0.005 * sample_rate))]
        nf_rms = float(np.sqrt(np.mean(nf_seg * nf_seg)))
    else:
        tail_len = min(int(0.15 * sample_rate), max(32, x.size // 10))
        nf_seg = x[-tail_len:]
        nf_rms = float(np.sqrt(np.mean(nf_seg * nf_seg)))

    return {
        "onset_s": float(onset_idx / sample_rate),
        "peak_s": float(peak_idx / sample_rate),
        "attack_onset_to_peak_ms": float(max(0, peak_idx - onset_idx) * 1000.0 / sample_rate),
        "attack_10_90_ms": float(t_10_90_ms),
        "noise_floor_dbfs": float(20.0 * np.log10(max(nf_rms, 1e-7))),
    }


def _fit_decay_interval(
    t: np.ndarray,
    db_rel: np.ndarray,
    hi_db: float,
    lo_db: float,
    snr_margin_db: float = 10.0,
    noise_rel_db: float = -80.0,
) -> Optional[float]:
    """Fit linear decay slope over [lo_db, hi_db] relative to peak, respecting noise floor."""
    effective_lo = max(lo_db, noise_rel_db + snr_margin_db)
    if effective_lo > hi_db - 8.0:
        return None
    # Stop at the first point that dips below effective_lo so late noise floor doesn't flatten slope
    below = np.where(db_rel < effective_lo)[0]
    stop = int(below[0]) if below.size else db_rel.size
    t_seg = t[:stop]
    db_seg = db_rel[:stop]
    mask = (db_seg <= hi_db) & (db_seg >= effective_lo)
    if int(np.sum(mask)) < 5:
        return None
    slope, _ = np.polyfit(t_seg[mask], db_seg[mask], 1)
    if slope >= -0.3:
        return None
    t60 = float(-60.0 / slope)
    if t60 <= 0.02 or t60 > 60.0:
        return None
    return t60


def compute_third_octave_decay(
    audio: np.ndarray,
    sample_rate: int,
    onset_s: float = 0.0,
    noise_floor_dbfs: float = -90.0,
    centers_hz: tuple[float, ...] = THIRD_OCTAVE_CENTERS_HZ,
) -> dict[str, Any]:
    """Compute 1/3-octave band energies, decay envelopes, T20, T30, and estimated T60."""
    x = np.asarray(audio, dtype=np.float64)
    nyq = 0.5 * sample_rate
    start_idx = max(0, int(round(onset_s * sample_rate)) - int(0.005 * sample_rate))
    x_post = x[start_idx:]
    if x_post.size < 512:
        return {"bands": [], "summary_t60_s": {}}

    factor = 2.0 ** (1.0 / 6.0)
    total_energy = float(np.sum(x_post * x_post)) + 1e-30
    bands_out: list[dict[str, Any]] = []

    for fc in centers_hz:
        f_lo = fc / factor
        f_hi = fc * factor
        if f_hi >= nyq * 0.95 or f_lo < 20.0:
            continue
        sos = butter(3, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
        y = sosfiltfilt(sos, x_post)
        band_energy = float(np.sum(y * y))
        energy_share_db = float(10.0 * np.log10(max(band_energy / total_energy, 1e-12)))

        # Smoothed RMS envelope (30 ms window, 10 ms hop)
        t_env, env_db = compute_rms_envelope(y, sample_rate, frame_ms=30.0, hop_ms=10.0)
        peak_i = int(np.argmax(env_db))
        peak_db = float(env_db[peak_i])
        t_post = t_env[peak_i:] - t_env[peak_i]
        db_rel = env_db[peak_i:] - peak_db

        # Band-specific tail noise floor from last 10% of band envelope (only if >= 2.5 s)
        band_nf_db = float(np.percentile(env_db[-max(5, env_db.size // 10) :], 25))
        # Use whichever is lower between global noise floor (scaled by bandwidth) and band tail min
        nf_rel = min(noise_floor_dbfs - peak_db, band_nf_db - peak_db) if t_post[-1] > 1.5 else -60.0

        # T20 (-5 to -25 dB extrapolated to 60 dB) and T30 (-5 to -35 dB extrapolated to 60 dB)
        t20 = _fit_decay_interval(t_post, db_rel, hi_db=-5.0, lo_db=-25.0, snr_margin_db=8.0, noise_rel_db=nf_rel)
        t30 = _fit_decay_interval(t_post, db_rel, hi_db=-5.0, lo_db=-35.0, snr_margin_db=8.0, noise_rel_db=nf_rel)

        # Schroeder backward integration (truncated before noise floor) for smooth T60 estimate
        y_after = y[int(round(t_env[peak_i] * sample_rate)) :]
        y_sq = y_after * y_after
        sch = np.cumsum(y_sq[::-1])[::-1]
        sch_db = 10.0 * np.log10(np.maximum(sch / max(float(sch[0]), 1e-30), 1e-12))
        stride = max(1, int(round(0.005 * sample_rate)))
        t_sch = np.arange(0, sch_db.size, stride) / sample_rate
        sch_sub = sch_db[::stride]
        t60_sch = _fit_decay_interval(t_sch, sch_sub, hi_db=-5.0, lo_db=-30.0, snr_margin_db=10.0, noise_rel_db=nf_rel)

        # Preferred estimate: T30 -> T20 -> Schroeder
        est_t60 = t30 if t30 is not None else (t20 if t20 is not None else t60_sch)

        bands_out.append(
            {
                "fc_hz": float(fc),
                "f_lo_hz": float(f_lo),
                "f_hi_hz": float(f_hi),
                "peak_db": peak_db,
                "energy_share_db": energy_share_db,
                "t20_s": round(t20, 4) if t20 is not None else None,
                "t30_s": round(t30, 4) if t30 is not None else None,
                "t60_schroeder_s": round(t60_sch, 4) if t60_sch is not None else None,
                "estimated_t60_s": round(est_t60, 4) if est_t60 is not None else None,
            }
        )

    # Aggregate 5 macro bands matching ANALYSIS_BANDS for easy comparison with CY1-CY3
    macro: dict[str, dict[str, Any]] = {}
    for label, lo, hi in ANALYSIS_BANDS:
        sub = [b for b in bands_out if lo <= b["fc_hz"] <= hi]
        t60s = [b["estimated_t60_s"] for b in sub if b["estimated_t60_s"] is not None]
        shares = [10.0 ** (b["energy_share_db"] / 10.0) for b in sub]
        macro[label] = {
            "median_t60_s": round(float(np.median(t60s)), 4) if t60s else None,
            "energy_share_pct": round(float(100.0 * sum(shares)), 2),
        }

    return {"bands": bands_out, "macro_bands": macro}


def compute_spectral_flux_and_wash(
    audio: np.ndarray,
    sample_rate: int,
    onset_s: float = 0.0,
) -> dict[str, float]:
    """Compute Spectral Flux, high-frequency wash dynamics, and late-tail envelope beating/autocorrelation."""
    x = np.asarray(audio, dtype=np.float64)
    start_idx = max(0, int(round(onset_s * sample_rate)))
    xp = x[start_idx:]
    dur = xp.size / sample_rate
    if xp.size < 2048:
        return {}

    f, t, Z = stft(xp, fs=sample_rate, nperseg=1024, noverlap=768)
    mag = np.abs(Z)
    # Normalized per-frame spectrum for timbral flux
    norms = np.linalg.norm(mag, axis=0, keepdims=True)
    valid = norms[0] > 1e-7
    mag_n = np.where(norms > 1e-7, mag / np.maximum(norms, 1e-7), 0.0)
    diff = np.diff(mag_n, axis=1)
    flux = np.sqrt(np.sum(diff * diff, axis=0))
    t_flux = t[1:]
    valid_f = valid[1:] & valid[:-1]

    atk_m = valid_f & (t_flux <= 0.15)
    tail_m = valid_f & (t_flux >= 0.40) & (t_flux <= min(dur - 0.1, 3.0))
    mean_flux = float(np.mean(flux[valid_f])) if np.any(valid_f) else 0.0
    atk_flux = float(np.mean(flux[atk_m])) if np.any(atk_m) else mean_flux
    tail_flux = float(np.mean(flux[tail_m])) if np.any(tail_m) else mean_flux

    # High-frequency wash (4 - 16 kHz) vs Low-Mid (150 - 1500 Hz)
    hi_m = (f >= 4000.0) & (f <= min(16000.0, sample_rate * 0.48))
    lo_m = (f >= 150.0) & (f <= 1500.0)
    hi_env = np.sqrt(np.mean(mag[hi_m, :] ** 2, axis=0))
    lo_env = np.sqrt(np.mean(mag[lo_m, :] ** 2, axis=0))

    t_atk = (t >= 0.0) & (t <= 0.05)
    t_early = (t >= 0.05) & (t <= min(0.45, dur * 0.5))
    t_late = (t >= min(0.8, dur * 0.4)) & (t <= min(2.5, dur - 0.05))
    hi_atk = float(np.mean(hi_env[t_atk])) if np.any(t_atk) else 1e-12
    hi_early = float(np.mean(hi_env[t_early])) if np.any(t_early) else 1e-12
    lo_early = float(np.mean(lo_env[t_early])) if np.any(t_early) else 1e-12
    hi_late = float(np.mean(hi_env[t_late])) if np.any(t_late) else 1e-12

    # Late-tail envelope modulation & periodic autocorrelation (same definition as CY2/CY3!)
    t_rms, rms_db = compute_rms_envelope(xp, sample_rate, frame_ms=20.0, hop_ms=5.0)
    # Tail window: [min(1.0, 0.35*dur), min(3.5, 0.90*dur)] where level is still > -75 dBFS
    t0 = min(1.0, dur * 0.35)
    t1 = min(3.5, dur * 0.90)
    m_tail = (t_rms >= t0) & (t_rms <= t1) & (rms_db > -75.0)
    if int(np.sum(m_tail)) >= 30:
        tt = t_rms[m_tail]
        dd = rms_db[m_tail]
        slope, intercept = np.polyfit(tt, dd, 1)
        resid_db = dd - (slope * tt + intercept)
        p95_p5_db = float(np.percentile(resid_db, 95) - np.percentile(resid_db, 5))
        lin_resid = 10.0 ** (resid_db / 20.0) - 1.0
        mod_rms_pct = float(100.0 * np.sqrt(np.mean(lin_resid * lin_resid)))

        # Normalized autocorrelation of detrended dB envelope for lags 25 ms .. 500 ms
        r_centered = resid_db - np.mean(resid_db)
        var = float(np.dot(r_centered, r_centered))
        max_r = 0.0
        max_lag_ms = 0.0
        if var > 1e-12:
            hop_ms = 5.0
            min_lag = int(round(25.0 / hop_ms))
            max_lag = min(int(round(500.0 / hop_ms)), r_centered.size // 2)
            for lag in range(min_lag, max_lag + 1):
                c = float(np.dot(r_centered[:-lag], r_centered[lag:]) / var)
                if c > max_r:
                    max_r = c
                    max_lag_ms = lag * hop_ms
    else:
        mod_rms_pct = 0.0
        p95_p5_db = 0.0
        max_r = 0.0
        max_lag_ms = 0.0

    return {
        "mean_timbral_flux": mean_flux,
        "attack_flux": atk_flux,
        "tail_flux": tail_flux,
        "hi_wash_to_lo_ratio_early": float(hi_early / max(lo_early, 1e-12)),
        "hi_early_to_attack_ratio": float(hi_early / max(hi_atk, 1e-12)),
        "hi_late_to_early_ratio": float(hi_late / max(hi_early, 1e-12)),
        "tail_mod_rms_pct": mod_rms_pct,
        "tail_p95_p5_db": p95_p5_db,
        "tail_max_autocorr_r": max_r,
        "tail_max_autocorr_lag_ms": max_lag_ms,
    }


def detect_narrowband_peaks_and_beating(
    audio: np.ndarray,
    sample_rate: int,
    onset_s: float = 0.0,
    top_k: int = 18,
) -> dict[str, Any]:
    """Detect prominent narrowband spectral peaks in the full signal and late tail,
    plus close-frequency pairs that produce audible beating."""
    x = np.asarray(audio, dtype=np.float64)
    s0 = max(0, int(round(onset_s * sample_rate)))
    xp = x[s0:]
    dur = xp.size / sample_rate
    if xp.size < 4096:
        return {"global_peaks": [], "tail_peaks": [], "beating_pairs": []}

    def _find_top_peaks(sig: np.ndarray, fmin: float = 100.0, fmax: float = 12000.0) -> list[dict[str, float]]:
        nfft = max(16384, 1 << int(math.ceil(math.log2(sig.size))))
        win = np.hanning(sig.size)
        spec = np.abs(np.fft.rfft(sig * win, n=nfft))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
        spec_db = 20.0 * np.log10(np.maximum(spec / max(float(np.max(spec)), 1e-12), 1e-7))
        df = freqs[1] - freqs[0]
        min_dist = max(2, int(round(6.0 / max(df, 1e-6))))
        mask = (freqs >= fmin) & (freqs <= min(fmax, sample_rate * 0.48))
        idx_off = int(np.where(mask)[0][0])
        seg = spec_db[mask]
        pks, props = find_peaks(seg, prominence=5.0, distance=min_dist)
        if pks.size == 0:
            return []
        order = np.argsort(seg[pks])[::-1][:top_k]
        res = []
        for o in order:
            gi = idx_off + int(pks[o])
            res.append(
                {
                    "freq_hz": round(float(freqs[gi]), 2),
                    "rel_db": round(float(spec_db[gi]), 2),
                    "prominence_db": round(float(props["prominences"][o]), 2),
                }
            )
        return res

    global_peaks = _find_top_peaks(xp)

    # Late tail: after 1.0 s (or 40% of duration if shorter)
    t_tail_start = min(1.0, dur * 0.40)
    tail_sig = xp[int(round(t_tail_start * sample_rate)) :]
    tail_peaks = _find_top_peaks(tail_sig, fmin=100.0, fmax=8000.0) if tail_sig.size >= 4096 else []

    # Identify close pairs in tail_peaks (Delta f in [0.5, 25] Hz) responsible for beating
    sorted_tp = sorted(tail_peaks, key=lambda d: d["freq_hz"])
    beating: list[dict[str, float]] = []
    for i in range(len(sorted_tp) - 1):
        f1 = sorted_tp[i]["freq_hz"]
        f2 = sorted_tp[i + 1]["freq_hz"]
        df = f2 - f1
        if 0.5 <= df <= 25.0:
            beating.append(
                {
                    "f1_hz": f1,
                    "f2_hz": f2,
                    "beat_hz": round(df, 2),
                    "beat_period_ms": round(1000.0 / df, 1),
                }
            )

    return {
        "global_peaks": global_peaks,
        "tail_peaks": tail_peaks,
        "beating_pairs": beating,
    }


def esprit_tail_modes(
    audio: np.ndarray,
    sample_rate: int,
    onset_s: float = 0.0,
    band_hz: tuple[float, float] = (150.0, 2200.0),
    n_components: int = 10,
) -> dict[str, Any]:
    """Subspace ESPRIT (Matrix Pencil) damped-sinusoid estimation on a band-limited tail segment.

    Caveat: Estimated poles represent dominant narrowband damped sinusoidal components in the
    recorded signal (including microphone response, room decay, and overlapping modal clusters),
    NOT guaranteed 1-to-1 isolated structural eigenmodes.
    """
    x = np.asarray(audio, dtype=np.float64)
    s0 = max(0, int(round(onset_s * sample_rate)))
    xp = x[s0:]
    dur = xp.size / sample_rate
    if dur < 0.8:
        return {"components": [], "note": "signal_too_short"}

    # Bandpass + decimate to ~6 kHz so Hankel matrix is compact and fast (1-thread friendly!)
    nyq = 0.5 * sample_rate
    f_lo, f_hi = band_hz[0], min(band_hz[1], nyq * 0.45)
    sos = butter(4, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
    y = sosfiltfilt(sos, xp)

    decim = max(1, int(sample_rate // (2.6 * f_hi)))
    y_dec = resample_poly(y, up=1, down=decim) if decim > 1 else y
    fs_d = sample_rate / decim

    # Take a 0.35 s tail slice starting at min(0.8 s, 0.35 * dur)
    t_start = min(0.8, 0.35 * dur)
    i0 = int(round(t_start * fs_d))
    N = min(400, y_dec.size - i0)
    if N < 120:
        return {"components": [], "note": "tail_segment_too_short"}
    seg = y_dec[i0 : i0 + N]
    # Analytic signal via Hilbert transform halves required subspace order (positive freqs only)
    z = hilbert(seg)

    L = N // 3
    K = N - L + 1
    H = np.empty((L, K), dtype=np.complex128)
    for row in range(L):
        H[row, :] = z[row : row + K]

    U, svals, _ = np.linalg.svd(H, full_matrices=False)
    p = min(n_components, L // 2, int(np.sum(svals > 0.02 * svals[0])))
    if p < 1:
        return {"components": [], "note": "insufficient_snr"}
    Us = U[:, :p]
    # Shift invariance: Us[1:] ~= Us[:-1] @ Psi
    Psi, _, _, _ = np.linalg.lstsq(Us[:-1, :], Us[1:, :], rcond=None)
    poles = np.linalg.eigvals(Psi)

    # Convert discrete poles z_k = exp((-sigma_k + j*2*pi*f_k)/fs_d) -> (f_k, T60_k)
    valid_poles = []
    for pl in poles:
        mag = abs(pl)
        if mag <= 1e-6 or mag >= 1.005:
            continue
        freq = float(np.angle(pl) * fs_d / (2.0 * math.pi))
        sigma = float(-math.log(min(mag, 0.999999)) * fs_d)
        if f_lo <= freq <= f_hi and 0.05 <= sigma <= 40.0:
            t60 = 6.907755278982137 / sigma
            valid_poles.append((pl, freq, sigma, t60))

    if not valid_poles:
        return {"components": [], "note": "no_stable_inband_poles"}

    # Least-squares complex amplitudes on the segment
    n_vec = np.arange(N, dtype=np.float64)[:, None]
    V = np.hstack([(pl ** n_vec) for pl, _, _, _ in valid_poles])
    amps, _, _, _ = np.linalg.lstsq(V, z, rcond=None)
    amp_abs = np.abs(amps)
    max_a = max(float(np.max(amp_abs)), 1e-12)

    comps = []
    for (pl, freq, sigma, t60), a in zip(valid_poles, amp_abs):
        comps.append(
            {
                "freq_hz": round(freq, 2),
                "sigma_1_s": round(sigma, 4),
                "est_t60_s": round(t60, 3),
                "rel_amp_db": round(20.0 * math.log10(max(float(a) / max_a, 1e-6)), 2),
            }
        )
    comps.sort(key=lambda d: d["rel_amp_db"], reverse=True)
    return {
        "band_hz": [float(f_lo), float(f_hi)],
        "tail_window_s": [round(t_start, 3), round(t_start + N / fs_d, 3)],
        "components": comps,
        "caveat": "ESPRIT damped sinusoids reflect recorded signal poles (including room/mic/clusters), not isolated eigenmodes.",
    }


def analyze_cymbal_recording_detailed(
    audio: np.ndarray,
    sample_rate: int,
    label: str = "",
    run_esprit: bool = True,
) -> dict[str, Any]:
    """Run the full CY4 acoustic analysis suite on any mono cymbal audio array."""
    basic = compute_basic_metrics(audio, sample_rate)
    attack = detect_onset_and_attack(audio, sample_rate)
    third_oct = compute_third_octave_decay(
        audio,
        sample_rate,
        onset_s=attack["onset_s"],
        noise_floor_dbfs=attack["noise_floor_dbfs"],
    )
    flux_wash = compute_spectral_flux_and_wash(audio, sample_rate, onset_s=attack["onset_s"])
    peaks = detect_narrowband_peaks_and_beating(audio, sample_rate, onset_s=attack["onset_s"])

    out: dict[str, Any] = {
        "label": label,
        "basic": basic,
        "attack": attack,
        "third_octave": third_oct,
        "flux_wash_tail": flux_wash,
        "peaks_and_beating": peaks,
    }
    if run_esprit:
        out["esprit_low_mid"] = esprit_tail_modes(
            audio, sample_rate, onset_s=attack["onset_s"], band_hz=(150.0, 2200.0), n_components=10
        )
        out["esprit_mid_high"] = esprit_tail_modes(
            audio, sample_rate, onset_s=attack["onset_s"], band_hz=(2200.0, 6000.0), n_components=8
        )
    return out


def plot_reference_comparison_panel(
    entries: list[tuple[str, dict[str, Any]]],
    title: str,
    out_path: str | Path,
) -> None:
    """Plot 1/3-octave energy share and estimated T60 across multiple recordings / synth models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    cmap = plt.get_cmap("tab10")

    for i, (name, rep) in enumerate(entries):
        col = cmap(i % 10)
        bands = rep["third_octave"]["bands"]
        fcs = np.array([b["fc_hz"] for b in bands], dtype=np.float64)
        e_db = np.array([b["energy_share_db"] for b in bands], dtype=np.float64)
        t60s = np.array(
            [b["estimated_t60_s"] if b["estimated_t60_s"] is not None else np.nan for b in bands],
            dtype=np.float64,
        )
        axes[0].semilogx(fcs, e_db, "o-", lw=1.7, ms=4, color=col, label=name)
        valid = np.isfinite(t60s)
        if np.any(valid):
            axes[1].loglog(fcs[valid], t60s[valid], "o-", lw=1.7, ms=4, color=col, label=name)

    axes[0].set_title("1/3-Octave Relative Energy Share [dB]")
    axes[0].set_xlabel("Center Frequency [Hz]")
    axes[0].set_ylabel("Band Energy Share [dB rel. total]")
    axes[0].set_xlim(90.0, 18000.0)
    axes[0].set_ylim(-45.0, 0.0)
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("1/3-Octave Estimated Decay Time (T60) [s]")
    axes[1].set_xlabel("Center Frequency [Hz]")
    axes[1].set_ylabel("Estimated T60 [s]")
    axes[1].set_xlim(90.0, 18000.0)
    axes[1].set_ylim(0.15, 20.0)
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.savefig(out, dpi=140)
    plt.close(fig)
