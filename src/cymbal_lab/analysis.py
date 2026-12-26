"""Acoustic analysis and visualization utilities for CY1.

Generates:
- Time-domain waveform (full + zoomed attack)
- FFT magnitude spectrum
- Multi-view spectrograms (full band 0-24 kHz + low/mid zoom 0-4 kHz + attack/wash zoom)
- Frequency-band decay envelopes and estimated band T60
- RMS envelope and Spectral Centroid over time
- Mode frequency distribution & decay-time (T60) / radiation-weight distributions
- Standalone analyzer for external user-provided reference cymbal WAV files
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt, stft

from .modes import ModalBank
from .synth import read_wav


ANALYSIS_BANDS: list[tuple[str, float, float]] = [
    ("Low (100-400 Hz)", 100.0, 400.0),
    ("Low-Mid (400-1.2 kHz)", 400.0, 1200.0),
    ("Mid (1.2-3.5 kHz)", 1200.0, 3500.0),
    ("High-Mid (3.5-8 kHz)", 3500.0, 8000.0),
    ("Air/Shimmer (8-20 kHz)", 8000.0, 20000.0),
]


def compute_basic_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute core time- and frequency-domain metrics for a mono audio signal."""
    x = np.asarray(audio, dtype=np.float64)
    finite = bool(np.all(np.isfinite(x)))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    dc = float(np.mean(x)) if x.size else 0.0
    crest_db = 20.0 * np.log10(max(peak, 1e-12) / max(rms, 1e-12))

    # Global FFT spectral centroid
    if x.size > 0 and rms > 1e-12:
        win = np.hanning(x.size)
        spec = np.abs(np.fft.rfft(x * win))
        freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
        spec_sum = float(np.sum(spec))
        centroid_hz = float(np.sum(freqs * spec) / spec_sum) if spec_sum > 0 else 0.0
    else:
        centroid_hz = 0.0

    # Attack (first 100 ms after peak/onset) vs Wash (0.3s to 1.5s) spectral centroid
    t_cent, centroid_curve = compute_spectral_centroid_curve(x, sample_rate)
    t_rms, rms_db_curve = compute_rms_envelope(x, sample_rate)
    peak_idx = int(np.argmax(np.abs(x))) if x.size else 0
    peak_t = peak_idx / sample_rate

    attack_mask = (t_cent >= peak_t) & (t_cent <= peak_t + 0.12)
    wash_mask = (t_cent >= peak_t + 0.30) & (t_cent <= min(peak_t + 1.50, x.size / sample_rate))
    attack_centroid = (
        float(np.mean(centroid_curve[attack_mask])) if np.any(attack_mask) else centroid_hz
    )
    wash_centroid = (
        float(np.mean(centroid_curve[wash_mask])) if np.any(wash_mask) else centroid_hz
    )

    return {
        "duration_s": float(x.size / sample_rate),
        "sample_rate": int(sample_rate),
        "all_finite": finite,
        "peak": peak,
        "peak_dbfs": float(20.0 * np.log10(max(peak, 1e-12))),
        "rms": rms,
        "rms_dbfs": float(20.0 * np.log10(max(rms, 1e-12))),
        "crest_factor_db": float(crest_db),
        "dc_offset": dc,
        "clipped": bool(peak > 1.0),
        "global_spectral_centroid_hz": centroid_hz,
        "attack_spectral_centroid_hz": attack_centroid,
        "wash_spectral_centroid_hz": wash_centroid,
        "max_rms_env_dbfs": float(np.max(rms_db_curve)) if rms_db_curve.size else -120.0,
    }


def compute_rms_envelope(
    audio: np.ndarray,
    sample_rate: int,
    frame_ms: float = 20.0,
    hop_ms: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute windowed RMS envelope in dBFS."""
    frame_len = max(16, int(round(frame_ms * 1e-3 * sample_rate)))
    hop = max(4, int(round(hop_ms * 1e-3 * sample_rate)))
    if audio.size < frame_len:
        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
        return np.array([0.0]), np.array([20.0 * np.log10(max(rms, 1e-6))])

    n_frames = 1 + (audio.size - frame_len) // hop
    times = (np.arange(n_frames) * hop + 0.5 * frame_len) / sample_rate
    rms_vals = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + frame_len]
        rms_vals[i] = np.sqrt(np.mean(seg * seg))
    rms_db = 20.0 * np.log10(np.maximum(rms_vals, 1e-6))
    return times, rms_db


def compute_spectral_centroid_curve(
    audio: np.ndarray,
    sample_rate: int,
    nperseg: int = 2048,
    noverlap: int = 1536,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-varying spectral centroid [Hz] via STFT."""
    if audio.size < 64:
        return np.array([0.0]), np.array([0.0])
    nseg = min(nperseg, audio.size)
    nov = min(noverlap, nseg - 1)
    freqs, times, Zxx = stft(audio, fs=sample_rate, nperseg=nseg, noverlap=nov)
    mag = np.abs(Zxx)
    denom = np.sum(mag, axis=0)
    centroid = np.where(denom > 1e-10, np.sum(freqs[:, None] * mag, axis=0) / np.maximum(denom, 1e-10), 0.0)
    return times, centroid


def compute_band_decay(
    audio: np.ndarray,
    sample_rate: int,
    bands: list[tuple[str, float, float]] = ANALYSIS_BANDS,
) -> dict[str, dict[str, Any]]:
    """Compute smoothed dB energy decay curves and approximate T60 per frequency band."""
    nyq = 0.5 * sample_rate
    results: dict[str, dict[str, Any]] = {}
    for label, f_lo, f_hi in bands:
        hi = min(f_hi, nyq * 0.96)
        lo = max(f_lo, 20.0)
        if lo >= hi or audio.size < 256:
            continue
        sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, audio)
        times, env_db = compute_rms_envelope(filtered, sample_rate, frame_ms=30.0, hop_ms=10.0)

        # Estimate T60 from linear regression between -5 dB and -35 dB below band peak
        peak_idx = int(np.argmax(env_db))
        peak_db = float(env_db[peak_idx])
        post_t = times[peak_idx:] - times[peak_idx]
        post_db = env_db[peak_idx:] - peak_db
        fit_mask = (post_db <= -5.0) & (post_db >= -35.0)
        if int(np.sum(fit_mask)) >= 5:
            slope, _ = np.polyfit(post_t[fit_mask], post_db[fit_mask], 1)
            est_t60 = float(-60.0 / slope) if slope < -0.5 else None
        else:
            est_t60 = None

        results[label] = {
            "f_lo": lo,
            "f_hi": hi,
            "times_s": times,
            "env_db": env_db,
            "peak_db": peak_db,
            "estimated_t60_s": est_t60,
        }
    return results


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------


def plot_audio_overview(
    audio: np.ndarray,
    sample_rate: int,
    title: str,
    out_path: str | Path,
) -> dict[str, Any]:
    """Create a 6-panel acoustic diagnostic plot for a single audio signal:
    1. Full time waveform
    2. Zoomed attack waveform (0-120 ms)
    3. FFT magnitude spectrum (log frequency)
    4. Full-band spectrogram (0-22 kHz)
    5. Low-to-mid detailed spectrogram (0-4 kHz, high freq resolution)
    6. RMS envelope + Spectral Centroid over time
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = compute_basic_metrics(audio, sample_rate)

    t = np.arange(audio.size) / sample_rate
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 1. Full waveform
    ax = axes[0, 0]
    ax.plot(t, audio, lw=0.6, color="#1f4e79")
    ax.set_title(
        f"Waveform (Peak={metrics['peak_dbfs']:.1f} dBFS, RMS={metrics['rms_dbfs']:.1f} dBFS)"
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    # 2. Zoomed attack waveform
    ax = axes[0, 1]
    peak_t = int(np.argmax(np.abs(audio))) / sample_rate if audio.size else 0.0
    t0 = max(0.0, peak_t - 0.01)
    t1 = min(t[-1] if t.size else 0.15, t0 + 0.15)
    mask = (t >= t0) & (t <= t1)
    ax.plot(t[mask] * 1000.0, audio[mask], lw=0.7, color="#c0392b")
    ax.set_title("Attack Detail (150 ms window)")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    # 3. FFT Spectrum (log freq)
    ax = axes[1, 0]
    win = np.hanning(audio.size)
    spec = np.abs(np.fft.rfft(audio * win))
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
    spec_db = 20.0 * np.log10(np.maximum(spec / max(np.max(spec), 1e-12), 1e-6))
    valid = freqs >= 50.0
    ax.semilogx(freqs[valid], spec_db[valid], lw=0.6, color="#2c3e50")
    ax.set_xlim(50.0, sample_rate * 0.49)
    ax.set_ylim(-90.0, 3.0)
    ax.set_title(f"FFT Magnitude Spectrum (Centroid={metrics['global_spectral_centroid_hz']:.0f} Hz)")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Magnitude [dB rel. peak]")
    ax.grid(True, which="both", alpha=0.25)

    # 4. Full-band Spectrogram (0 - 22 kHz)
    ax = axes[1, 1]
    f_stft, t_stft, Zxx = stft(audio, fs=sample_rate, nperseg=1024, noverlap=768)
    S_db = 20.0 * np.log10(np.maximum(np.abs(Zxx), 1e-7))
    vmax = float(np.max(S_db))
    pcm = ax.pcolormesh(
        t_stft, f_stft / 1000.0, S_db, shading="auto", cmap="magma", vmin=vmax - 85, vmax=vmax
    )
    ax.set_ylim(0.0, min(22.0, sample_rate * 0.5 / 1000.0))
    ax.set_title("Full-Band Spectrogram (0–22 kHz, Attack + Shimmer/Wash)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [kHz]")
    fig.colorbar(pcm, ax=ax, label="dB")

    # 5. Low-to-Mid High-Resolution Spectrogram (0 - 4 kHz)
    ax = axes[2, 0]
    nseg_lo = min(4096, audio.size)
    f_lo, t_lo, Z_lo = stft(audio, fs=sample_rate, nperseg=nseg_lo, noverlap=int(nseg_lo * 0.75))
    S_lo_db = 20.0 * np.log10(np.maximum(np.abs(Z_lo), 1e-7))
    lo_mask = f_lo <= 4000.0
    vmax_lo = float(np.max(S_lo_db[lo_mask])) if np.any(lo_mask) else vmax
    pcm2 = ax.pcolormesh(
        t_lo,
        f_lo[lo_mask],
        S_lo_db[lo_mask],
        shading="auto",
        cmap="viridis",
        vmin=vmax_lo - 80,
        vmax=vmax_lo,
    )
    ax.set_ylim(0.0, 4000.0)
    ax.set_title("Low–Mid Modal Structure Spectrogram (0–4 kHz, high freq res)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    fig.colorbar(pcm2, ax=ax, label="dB")

    # 6. RMS Envelope & Spectral Centroid
    ax = axes[2, 1]
    t_rms, rms_db = compute_rms_envelope(audio, sample_rate)
    t_cent, cent_hz = compute_spectral_centroid_curve(audio, sample_rate)
    l1 = ax.plot(t_rms, rms_db, color="#1f77b4", lw=1.4, label="RMS Envelope [dBFS]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("RMS [dBFS]", color="#1f77b4")
    ax.set_ylim(max(-110.0, float(np.min(rms_db)) - 5), float(np.max(rms_db)) + 6)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    # Mask centroid where signal has decayed below -85 dBFS or in STFT edge padding
    rms_interp = np.interp(t_cent, t_rms, rms_db)
    dur_total = audio.size / sample_rate
    valid_cent = (rms_interp > -85.0) & (t_cent >= 0.01) & (t_cent <= dur_total - 0.04)
    cent_masked = np.where(valid_cent, cent_hz / 1000.0, np.nan)
    l2 = ax2.plot(
        t_cent, cent_masked, color="#d95f02", lw=1.3, alpha=0.9, label="Spectral Centroid [kHz]"
    )
    ax2.set_ylabel("Spectral Centroid [kHz]", color="#d95f02")
    ax.set_title(
        f"RMS & Centroid (Attack={metrics['attack_spectral_centroid_hz']:.0f} Hz -> "
        f"Wash={metrics['wash_spectral_centroid_hz']:.0f} Hz)"
    )
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    fig.savefig(out, dpi=140)
    plt.close(fig)
    return metrics


def plot_band_decay_comparison(
    audio: np.ndarray,
    sample_rate: int,
    title: str,
    out_path: str | Path,
) -> dict[str, Any]:
    """Plot frequency-band decay envelopes and return estimated band T60s."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bands = compute_band_decay(audio, sample_rate)

    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    summary: dict[str, Any] = {}
    for (label, info), col in zip(bands.items(), colors):
        t60_str = (
            f"T60~{info['estimated_t60_s']:.2f}s"
            if info["estimated_t60_s"] is not None
            else "T60=N/A"
        )
        ax.plot(
            info["times_s"],
            info["env_db"],
            lw=1.6,
            color=col,
            label=f"{label} ({t60_str})",
        )
        summary[label] = {
            "peak_db": info["peak_db"],
            "estimated_t60_s": info["estimated_t60_s"],
        }

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Band RMS Level [dBFS]")
    ax.set_ylim(-100.0, 0.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return summary


def plot_mode_distributions(
    modes_a: ModalBank,
    modes_b: ModalBank,
    out_path: str | Path,
) -> None:
    """Compare mode frequency density, T60 decay distribution, radiation weight, and radial shapes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    fig.suptitle(
        "CY1 Modal Bank Distributions: Model A (Empirical) vs Model B (Kirchhoff-Love Plate)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Mode frequency histogram (modal density per kHz)
    ax = axes[0, 0]
    bins = np.linspace(0, 22, 23)
    ax.hist(
        modes_b.frequencies_hz / 1000.0,
        bins=bins,
        alpha=0.65,
        label=f"Model B: Kirchhoff Plate (M={modes_b.num_modes})",
        color="#1f77b4",
    )
    ax.hist(
        modes_a.frequencies_hz / 1000.0,
        bins=bins,
        alpha=0.45,
        label=f"Model A: Empirical (M={modes_a.num_modes})",
        color="#d95f02",
    )
    ax.set_title("Mode Frequency Density (Modes per 1 kHz bin)")
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Mode Count")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # 2. T60 decay time vs frequency
    ax = axes[0, 1]
    ax.loglog(
        modes_b.frequencies_hz,
        modes_b.t60_seconds,
        ".",
        ms=3.0,
        alpha=0.6,
        color="#1f77b4",
        label="Model B: Kirchhoff Plate",
    )
    ax.loglog(
        modes_a.frequencies_hz,
        modes_a.t60_seconds,
        ".",
        ms=3.0,
        alpha=0.45,
        color="#d95f02",
        label="Model A: Empirical",
    )
    ax.set_title("Modal Decay Time (T60) vs Frequency")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("T60 [s]")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)

    # 3. Radiation weight vs frequency
    ax = axes[1, 0]
    ax.semilogx(
        modes_b.frequencies_hz,
        modes_b.radiation_weights,
        lw=1.8,
        color="#1f77b4",
        label=(
            f"Model B: Physical Coincidence (f_c="
            f"{modes_b.metadata.get('coincidence_freq_hz', 0):.0f} Hz)"
        ),
    )
    ax.semilogx(
        modes_a.frequencies_hz,
        modes_a.radiation_weights,
        "--",
        lw=1.6,
        color="#d95f02",
        label="Model A: Empirical Tilt",
    )
    ax.set_title("Acoustic Radiation Weight vs Frequency")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Radiation Weight")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)

    # 4. Strike Zone Spatial Excitation Spectrum for Model B (Bell vs Bow vs Edge)
    ax = axes[1, 1]
    for zone, r, col in [("Bell (r=0.18)", 0.18, "#2ca02c"), ("Bow (r=0.62)", 0.62, "#1f77b4"), ("Edge (r=0.96)", 0.96, "#d62728")]:
        resp = np.abs(modes_b.spatial_response(r, 0.0))
        # Bin average response across log-spaced frequency bands
        edges = np.geomspace(max(modes_b.frequencies_hz[0], 80.0), modes_b.frequencies_hz[-1], 24)
        centers = np.sqrt(edges[:-1] * edges[1:])
        means = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (modes_b.frequencies_hz >= lo) & (modes_b.frequencies_hz < hi)
            means.append(float(np.mean(resp[m])) if np.any(m) else np.nan)
        ax.semilogx(centers, means, "o-", lw=1.6, ms=4, color=col, label=zone)
    ax.set_title("Model B Mean Spatial Excitation |phi_k(r, 0)| by Strike Zone")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Mean |phi_k(r_s, 0)|")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)

    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_multi_spectrum_comparison(
    named_audios: list[tuple[str, np.ndarray]],
    sample_rate: int,
    title: str,
    out_path: str | Path,
) -> None:
    """Overlay smoothed FFT spectra of multiple signals (e.g. Bell/Bow/Edge or velocity/mode-count)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    cmap = plt.get_cmap("tab10")

    for idx, (label, audio) in enumerate(named_audios):
        win = np.hanning(audio.size)
        spec = np.abs(np.fft.rfft(audio * win)) / max(audio.size, 1)
        freqs = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
        # Smooth in 1/12-octave log bins for clean visual comparison
        edges = np.geomspace(80.0, sample_rate * 0.48, 96)
        centers = np.sqrt(edges[:-1] * edges[1:])
        band_db = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (freqs >= lo) & (freqs < hi)
            val = float(np.sqrt(np.mean(spec[m] ** 2))) if np.any(m) else 1e-12
            band_db.append(20.0 * np.log10(max(val, 1e-12)))
        ax.semilogx(centers, band_db, lw=1.7, color=cmap(idx % 10), label=label)

    ax.set_xlim(80.0, sample_rate * 0.48)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("1/12-Octave RMS Spectrum [dB]")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_mode_count_benchmark(
    benchmarks: list[dict[str, Any]],
    out_path: str | Path,
) -> None:
    """Plot render time and memory footprint vs mode count."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    counts = [b["actual_mode_count"] for b in benchmarks]
    render_t = [b["render_time_s"] for b in benchmarks]
    rtf = [b["realtime_factor"] for b in benchmarks]
    rust_kb = [b["rust_wasm_core_f32_bytes"] / 1024.0 for b in benchmarks]
    py_mb = [b["total_python_bytes"] / (1024.0 * 1024.0) for b in benchmarks]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    fig.suptitle("CY1 Performance & Memory Scaling vs Mode Count (4.0 s @ 48 kHz)", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.plot(counts, render_t, "o-", lw=2, color="#1f77b4", label="Render Time [s]")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Mode Count M")
    ax.set_ylabel("Wall-clock Render Time [s]", color="#1f77b4")
    ax.grid(True, which="both", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(counts, rtf, "s--", lw=1.6, color="#d95f02", label="Real-Time Factor (RTF)")
    ax2.set_ylabel("RTF (render / audio duration)", color="#d95f02")
    ax.set_title("Computation Time Scaling")

    ax = axes[1]
    ax.plot(counts, py_mb, "o-", lw=2, color="#2ca02c", label="Python Working Set [MB]")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Mode Count M")
    ax.set_ylabel("Python Memory (core + BLAS cache + bank) [MB]", color="#2ca02c")
    ax.grid(True, which="both", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(counts, rust_kb, "d--", lw=1.6, color="#7570b3", label="Estimated Rust/WASM f32 Core [KB]")
    ax2.set_ylabel("Estimated Rust/WASM Core State [KB]", color="#7570b3")
    ax.set_title("Memory Footprint Scaling")

    fig.savefig(out, dpi=140)
    plt.close(fig)


def analyze_external_wav(
    wav_path: str | Path,
    out_dir: str | Path,
    synth_wav_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Analyze any user-provided real cymbal recording WAV and optionally compare against a synth WAV."""
    wav_p = Path(wav_path)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    audio, sr = read_wav(wav_p)
    stem = wav_p.stem
    metrics = plot_audio_overview(
        audio,
        sr,
        title=f"External Reference Recording Analysis: {wav_p.name}",
        out_path=out_d / f"{stem}_overview.png",
    )
    band_decay = plot_band_decay_comparison(
        audio,
        sr,
        title=f"Band Decay: {wav_p.name}",
        out_path=out_d / f"{stem}_band_decay.png",
    )

    report: dict[str, Any] = {
        "source_wav": str(wav_p),
        "metrics": metrics,
        "band_decay": band_decay,
    }

    if synth_wav_path is not None:
        syn_p = Path(synth_wav_path)
        syn_audio, syn_sr = read_wav(syn_p)
        if syn_sr == sr:
            plot_multi_spectrum_comparison(
                [(f"Reference: {wav_p.name}", audio), (f"Synth: {syn_p.name}", syn_audio)],
                sr,
                title=f"Reference vs Synth Spectrum: {wav_p.name} vs {syn_p.name}",
                out_path=out_d / f"{stem}_vs_{syn_p.stem}_spectrum.png",
            )
            report["compared_synth_wav"] = str(syn_p)
            report["synth_metrics"] = compute_basic_metrics(syn_audio, syn_sr)

    (out_d / f"{stem}_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
