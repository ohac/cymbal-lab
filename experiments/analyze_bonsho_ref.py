"""Offline acoustic analysis of the reference bonshō recording (Bonsyou5599.ogg).

Reference file is stored ONLY under gitignored `outputs/reference/bonsho/` and is
never committed, redistributed, or embedded in synthesis output.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas

enforce_single_thread_blas()

import numpy as np
from scipy import signal


REF_OGG = ROOT / "outputs/reference/bonsho/Bonsyou5599.ogg"
OUT_JSON = ROOT / "outputs/metadata/bonsho_ref_analysis.json"


def load_audio_ogg(path: Path) -> Tuple[np.ndarray, int]:
    """Decode OGG to mono float64 using soundfile if available, else ffmpeg."""
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float64", always_2d=True)
        mono = np.mean(data, axis=1)
        return mono, int(sr)
    except Exception:
        pass

    # Fallback: ffprobe + ffmpeg raw float32 PCM pipe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)["streams"][0]
    sr = int(info["sample_rate"])
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    mono = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    return mono, sr


def find_onset(x: np.ndarray, sr: int) -> Tuple[int, float]:
    """Locate strike onset sample using short-window RMS jump."""
    win = max(64, int(0.005 * sr))
    n_win = len(x) // win
    rms = np.sqrt(np.mean(x[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-18)
    peak_rms = float(np.max(rms))
    thresh = peak_rms * 0.08
    idx = int(np.argmax(rms > thresh))
    onset_s = idx * win / sr
    return idx * win, onset_s


def find_spectral_peaks(
    seg: np.ndarray,
    sr: int,
    fmin: float = 40.0,
    fmax: float = 4000.0,
    n_fft_min: int = 262144,
    max_peaks: int = 30,
) -> List[Dict[str, float]]:
    """High-resolution FFT peak picking (parabolic interpolation)."""
    n = len(seg)
    n_fft = max(n_fft_min, 1 << int(math.ceil(math.log2(max(n, 2)))))
    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(seg * window, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = (freqs >= fmin) & (freqs <= fmax)
    spec_band = spec[mask]
    freqs_band = freqs[mask]
    if spec_band.size == 0:
        return []
    spec_db = 20.0 * np.log10(np.maximum(spec_band, 1e-15))
    max_db = float(np.max(spec_db))
    # Minimum peak prominence 6 dB, min distance ~0.35 Hz (allows doublet detection!)
    df = sr / n_fft
    min_dist = max(1, int(round(0.35 / df)))
    peaks, props = signal.find_peaks(
        spec_db,
        height=max_db - 48.0,
        prominence=4.0,
        distance=min_dist,
    )
    order = np.argsort(spec_db[peaks])[::-1][:max_peaks]
    results = []
    for k in order:
        p = int(peaks[k])
        f_pk = float(freqs_band[p])
        db_pk = float(spec_db[p] - max_db)
        if 0 < p < len(spec_db) - 1:
            y0, y1, y2 = float(spec_db[p - 1]), float(spec_db[p]), float(spec_db[p + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))
                f_pk += delta * df
        results.append({"freq_hz": round(f_pk, 3), "rel_db": round(db_pk, 2)})
    results.sort(key=lambda d: d["freq_hz"])
    return results


def bandpass_decay_t60(
    x: np.ndarray,
    sr: int,
    onset_idx: int,
    f_lo: float,
    f_hi: float,
    noise_rms: float,
) -> Dict[str, object]:
    """Estimate band T60 using noise-floor-aware linear fit on log RMS envelope."""
    nyq = 0.48 * sr
    lo = max(15.0, f_lo) / nyq
    hi = min(nyq * 0.99, f_hi) / nyq
    if lo >= hi:
        return {"band_hz": [f_lo, f_hi], "t60_s": None}
    sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    y = signal.sosfiltfilt(sos, x[onset_idx:])
    # Compute RMS in 0.25 s hops
    hop = int(0.25 * sr)
    n_frames = len(y) // hop
    if n_frames < 8:
        return {"band_hz": [f_lo, f_hi], "t60_s": None}
    rms = np.sqrt(np.mean(y[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-18)
    t = (np.arange(n_frames) + 0.5) * 0.25
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    peak_db = float(np.max(db[: min(12, n_frames)]))
    # Skip initial 0.5 s attack transient; keep frames above noise+12 dB
    noise_db = 20.0 * np.log10(max(noise_rms, 1e-10))
    floor_cut = max(noise_db + 12.0, peak_db - 45.0)
    valid = (t >= 0.5) & (db >= floor_cut)
    # Trim after first sustained drop below floor_cut
    if np.sum(valid) < 6:
        return {"band_hz": [f_lo, f_hi], "t60_s": None, "peak_db": round(peak_db, 2)}
    t_fit = t[valid]
    db_fit = db[valid]
    slope, intercept = np.polyfit(t_fit, db_fit, 1)
    t60 = (-60.0 / slope) if slope < -0.05 else None
    # Beat modulation depth around trend line (0.5 s .. min(18 s, end))
    beat_mask = (t_fit >= 1.0) & (t_fit <= 18.0)
    beat_depth_db = None
    beat_rate_hz = None
    if np.sum(beat_mask) >= 24:
        resid = db_fit[beat_mask] - (slope * t_fit[beat_mask] + intercept)
        beat_depth_db = float(np.percentile(resid, 95) - np.percentile(resid, 5))
        # Autocorrelation / FFT of detrended envelope
        env_spec = np.abs(np.fft.rfft(resid - np.mean(resid)))
        env_freqs = np.fft.rfftfreq(len(resid), d=0.25)
        f_mask = (env_freqs >= 0.12) & (env_freqs <= 2.0)
        if np.any(f_mask):
            idx_pk = int(np.argmax(env_spec[f_mask]))
            beat_rate_hz = float(env_freqs[f_mask][idx_pk])
    return {
        "band_hz": [f_lo, f_hi],
        "peak_db": round(peak_db, 2),
        "slope_db_s": round(float(slope), 3),
        "t60_s": round(float(t60), 2) if t60 is not None else None,
        "beat_depth_db": round(beat_depth_db, 2) if beat_depth_db is not None else None,
        "beat_rate_hz": round(beat_rate_hz, 3) if beat_rate_hz is not None else None,
    }


def analyze_attack_spectrum(x: np.ndarray, sr: int, onset_idx: int) -> Dict[str, object]:
    """Summarize attack/shumoku window vs sustained tail."""
    win_atk = x[onset_idx : min(len(x), onset_idx + int(0.08 * sr))]
    win_tail = x[min(len(x), onset_idx + int(1.0 * sr)) : min(len(x), onset_idx + int(3.0 * sr))]

    def centroid(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        s = float(np.sum(spec))
        return float(np.sum(freqs * spec) / s) if s > 1e-12 else 0.0

    # Peak & RMS of attack vs 1-3s tail
    atk_rms = float(np.sqrt(np.mean(win_atk ** 2) + 1e-18))
    tail_rms = float(np.sqrt(np.mean(win_tail ** 2) + 1e-18))
    return {
        "attack_80ms_rms_db": round(20.0 * math.log10(max(atk_rms, 1e-12)), 2),
        "attack_80ms_centroid_hz": round(centroid(win_atk), 1),
        "tail_1_3s_rms_db": round(20.0 * math.log10(max(tail_rms, 1e-12)), 2),
        "tail_1_3s_centroid_hz": round(centroid(win_tail), 1),
        "attack_to_tail_rms_db": round(20.0 * math.log10(max(atk_rms / max(tail_rms, 1e-12), 1e-12)), 2),
    }


def main() -> None:
    if not REF_OGG.exists():
        raise FileNotFoundError(f"Missing reference file: {REF_OGG}")

    x_raw, sr = load_audio_ogg(REF_OGG)
    dc_offset = float(np.mean(x_raw))
    x = x_raw - dc_offset
    dur_s = len(x) / sr
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-18))
    onset_idx, onset_s = find_onset(x, sr)

    # Estimate noise floor from pre-onset (if >= 0.15s) or last 1.0s
    if onset_idx > int(0.15 * sr):
        noise_seg = x[: max(1, onset_idx - int(0.05 * sr))]
        noise_src = "pre_onset"
    else:
        noise_seg = x[max(0, len(x) - int(1.0 * sr)) :]
        noise_src = "last_1s"
    noise_rms = float(np.sqrt(np.mean(noise_seg ** 2) + 1e-18))

    # Spectral peaks: full sustain (0.4s..end) and early sustain (0.4s..6.0s)
    sus_start = min(len(x), onset_idx + int(0.4 * sr))
    early_end = min(len(x), onset_idx + int(6.0 * sr))
    peaks_full = find_spectral_peaks(x[sus_start:], sr, fmin=40.0, fmax=2500.0, max_peaks=35)
    peaks_early = find_spectral_peaks(x[sus_start:early_end], sr, fmin=40.0, fmax=4000.0, max_peaks=35)

    # Detect lowest strong peak as hum reference
    strong_low = [p for p in peaks_full if p["rel_db"] > -28.0 and p["freq_hz"] < 300.0]
    f_hum = strong_low[0]["freq_hz"] if strong_low else (peaks_full[0]["freq_hz"] if peaks_full else 100.0)
    for p in peaks_full:
        p["ratio_to_hum"] = round(p["freq_hz"] / f_hum, 3)

    # Band decay T60 analysis (both from onset+0.5s AND from clean decay tail starting at 14.0s)
    bands = [
        (max(35.0, f_hum * 0.78), f_hum * 1.25),
        (120.0, 260.0),
        (260.0, 520.0),
        (520.0, 1000.0),
        (1000.0, 2000.0),
        (2000.0, 4500.0),
    ]
    tail_idx = min(len(x) - 1, int(14.0 * sr))
    band_results = [bandpass_decay_t60(x, sr, tail_idx, lo, hi, noise_rms) for lo, hi in bands]

    # Identify narrow split doublets (peaks within 0.35..5.0 Hz of each other)
    doublets = []
    for i in range(len(peaks_full) - 1):
        a, b = peaks_full[i], peaks_full[i + 1]
        df = b["freq_hz"] - a["freq_hz"]
        if 0.35 <= df <= 5.0 and a["rel_db"] > -36.0 and b["rel_db"] > -36.0:
            doublets.append(
                {
                    "f1_hz": a["freq_hz"],
                    "f2_hz": b["freq_hz"],
                    "df_hz": round(df, 3),
                    "period_s": round(1.0 / df, 2),
                    "rel_db": [a["rel_db"], b["rel_db"]],
                }
            )

    attack = analyze_attack_spectrum(x, sr, onset_idx)

    # High-res fundamental band envelope (fine hop 0.05s) for accurate slow beat period
    nyq = 0.48 * sr
    sos_f0 = signal.butter(4, [max(25.0, f_hum * 0.78) / nyq, (f_hum * 1.25) / nyq], btype="bandpass", output="sos")
    y_f0 = signal.sosfiltfilt(sos_f0, x[onset_idx:])
    hop_f = max(1, int(0.05 * sr))
    nf = len(y_f0) // hop_f
    env_f0 = np.sqrt(np.mean(y_f0[: nf * hop_f].reshape(nf, hop_f) ** 2, axis=1) + 1e-18)
    t_f0 = (np.arange(nf) + 0.5) * 0.05
    db_f0 = 20.0 * np.log10(np.maximum(env_f0, 1e-12))
    m_f0 = (t_f0 >= 0.8) & (t_f0 <= min(20.0, dur_s - onset_s - 1.0))
    f0_beat = {}
    if np.sum(m_f0) >= 40:
        sl, ic = np.polyfit(t_f0[m_f0], db_f0[m_f0], 1)
        res = db_f0[m_f0] - (sl * t_f0[m_f0] + ic)
        ac = np.correlate(res, res, mode="full")[len(res) - 1 :]
        ac /= max(ac[0], 1e-12)
        # Look for first positive lag peak > 0.4s
        min_lag = int(round(0.4 / 0.05))
        max_lag = min(len(ac) - 1, int(round(8.0 / 0.05)))
        lag_pk = min_lag + int(np.argmax(ac[min_lag:max_lag]))
        f0_beat = {
            "t60_s": round(float(-60.0 / sl), 2) if sl < -0.05 else None,
            "slope_db_s": round(float(sl), 3),
            "depth_p95_p05_db": round(float(np.percentile(res, 95) - np.percentile(res, 5)), 2),
            "autocorr_peak_period_s": round(float(lag_pk * 0.05), 2),
            "autocorr_peak_val": round(float(ac[lag_pk]), 3),
            "implied_beat_hz": round(float(1.0 / (lag_pk * 0.05)), 3),
        }

    report = {
        "source": {
            "file": str(REF_OGG.name),
            "wikimedia_page": "https://commons.wikimedia.org/wiki/File:Bonsyou5599.ogg",
            "bell": "Chomei-ji temple bell (長命寺 梵鐘), Omihachiman, Shiga, Japan",
            "artist": "Jnn",
            "license_note": "CC BY 2.1 jp / Wikimedia Commons (analysis/calibration only; not redistributed)",
        },
        "signal": {
            "sample_rate": sr,
            "duration_s": round(dur_s, 3),
            "raw_dc_offset": round(dc_offset, 5),
            "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
            "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
            "onset_s": round(onset_s, 3),
            "noise_floor_source": noise_src,
            "noise_floor_dbfs": round(20.0 * math.log10(max(noise_rms, 1e-12)), 2),
        },
        "hum_reference_hz": f_hum,
        "fundamental_beat": f0_beat,
        "attack": attack,
        "bands": band_results,
        "doublets": doublets,
        "peaks_full_sustain": peaks_full,
        "peaks_early_sustain": peaks_early[:20],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print concise summary
    print(f"=== Chomei-ji Bonsho Reference Analysis ===")
    print(f"SR={sr} Hz, dur={dur_s:.2f}s, onset={onset_s:.3f}s, peak={report['signal']['peak_dbfs']} dBFS, noise({noise_src})={report['signal']['noise_floor_dbfs']} dBFS")
    print(f"Hum ref: {f_hum:.2f} Hz")
    print(f"Fundamental beat: {f0_beat}")
    print(f"Attack: {attack}")
    print("\n--- Band T60 ---")
    for b in band_results:
        print(f"  {b['band_hz'][0]:6.1f}-{b['band_hz'][1]:6.1f} Hz | pk={b.get('peak_db'):6.1f} dB | T60={b.get('t60_s')} s | beat_depth={b.get('beat_depth_db')} dB | rate={b.get('beat_rate_hz')} Hz")
    print("\n--- Top Doublets ---")
    for d in doublets[:12]:
        print(f"  {d['f1_hz']:7.2f} / {d['f2_hz']:7.2f} Hz (df={d['df_hz']:.2f} Hz, T={d['period_s']:.2f}s) rel={d['rel_db']}")
    print("\n--- Top 20 Full-Sustain Peaks (by loudness) ---")
    by_db = sorted(peaks_full, key=lambda p: p["rel_db"], reverse=True)[:20]
    for p in by_db:
        print(f"  {p['freq_hz']:7.2f} Hz  ratio={p['ratio_to_hum']:5.2f}  rel={p['rel_db']:6.2f} dB")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
