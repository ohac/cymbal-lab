#!/usr/bin/env python3
"""Render & analyze specialty cymbals (Splash, China, Gong, Accent Bell) research WAVs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cymbal_lab.runtime import enforce_single_thread_blas
from cymbal_lab.specialty_cymbals import (
    SpecialtyStrike,
    render_specialty,
    specialty_presets,
)
from cymbal_lab.synth import save_wav

ROOT = Path(__file__).resolve().parent.parent
OUT_WAV = ROOT / "outputs/wav/specialty"
OUT_META = ROOT / "outputs/metadata"
SR = 48_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def analyze(x: np.ndarray, sr: int) -> dict:
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    seg = x[: min(len(x), int(0.5 * sr))]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    mag = np.sqrt(sp)
    fr = np.fft.rfftfreq(len(seg), 1.0 / sr)
    cent = float(np.sum(fr * mag) / (np.sum(mag) + 1e-18))
    tot = float(np.sum(sp) + 1e-18)
    bands = {}
    for lo, hi in [(40, 250), (250, 800), (800, 2000), (2000, 5000), (5000, 12000)]:
        m = (fr >= lo) & (fr < hi)
        bands[f"{lo}-{hi}"] = round(100.0 * float(np.sum(sp[m])) / tot, 1)
    # T60 estimate
    hop = int(0.05 * sr)
    nw = len(x) // hop
    t60 = None
    if nw >= 8:
        env = np.sqrt(np.mean(x[: nw * hop].reshape(nw, hop) ** 2, axis=1) + 1e-18)
        db = 20.0 * np.log10(np.maximum(env, 1e-12))
        t = np.arange(nw) * 0.05
        m = (t >= 0.08) & (db >= float(np.max(db)) - 42.0)
        if np.sum(m) >= 6:
            sl, _ = np.polyfit(t[m], db[m], 1)
            t60 = round(-60.0 / float(sl), 2) if sl < -0.2 else None
    return {
        "duration_s": round(len(x) / sr, 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "centroid_early_hz": round(cent, 0),
        "band_pct_early": bands,
        "est_t60_s": t60,
    }


def main() -> None:
    enforce_single_thread_blas()
    OUT_WAV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    p = specialty_presets()
    cases = [
        ("SP01_splash_8_thin.wav", p["splash_8_thin"], [SpecialtyStrike(0.05, 0.90, 0.85)], 2.5, True),
        ("SP02_splash_10_dark.wav", p["splash_10_dark"], [SpecialtyStrike(0.05, 0.88, 0.82)], 3.0, True),
        ("CH01_china_18_trash.wav", p["china_18_trash"], [SpecialtyStrike(0.05, 0.92, 0.88)], 5.0, True),
        ("CH02_china_18_modal_only.wav", p["china_18_trash"], [SpecialtyStrike(0.05, 0.92, 0.88)], 5.0, False),
        ("CH03_china_14_mini.wav", p["china_14_mini"], [SpecialtyStrike(0.05, 0.92, 0.88)], 3.5, True),
        ("GN01_gong_24_dark.wav", p["gong_24_dark"], [SpecialtyStrike(0.15, 0.88, 0.55)], 22.0, True),
        ("AC01_accent_6_bell.wav", p["accent_6_bell"], [SpecialtyStrike(0.05, 0.86, 0.65)], 8.0, True),
    ]

    summary = {"sample_rate": SR, "cases": {}}
    print("=== Rendering Specialty Cymbal Research WAVs ===")
    for fname, spec, strikes, dur, use_noise in cases:
        audio, _parts, bank = render_specialty(spec, strikes, dur, sample_rate=SR, enable_trash_noise=use_noise)
        out_path = OUT_WAV / fname
        save_wav(out_path, audio, SR)
        st = analyze(audio, SR)
        st["mode_count"] = int(bank.freqs_hz.shape[0])
        st["trash_noise"] = use_noise
        st["sha256"] = sha256_file(out_path)
        summary["cases"][fname] = st
        print(
            f"  {fname:<28} modes={st['mode_count']:>3}  cent={st['centroid_early_hz']:>5.0f}Hz  "
            f"T60≈{str(st['est_t60_s']):>5}s  peak={st['peak_dbfs']:>6.2f}dBFS"
        )

    # Render musical sequence FX01 combining Splash, Mini China, Trash China, Accent Bell
    seq_len = int(round(9.0 * SR))
    mix = np.zeros(seq_len, dtype=np.float64)
    events = [
        (0.10, p["splash_8_thin"], 0.88, 0.85),
        (1.60, p["accent_6_bell"], 0.80, 0.62),
        (2.80, p["china_14_mini"], 0.90, 0.88),
        (4.20, p["splash_10_dark"], 0.84, 0.80),
        (5.20, p["china_18_trash"], 0.94, 0.90),
    ]
    for t0, spec, vel, rad in events:
        seg, _, _ = render_specialty(spec, [SpecialtyStrike(0.0, vel, rad)], 9.0 - t0, sample_rate=SR)
        i0 = int(round(t0 * SR))
        mix[i0 : i0 + len(seg)] += 0.65 * seg
    pk = float(np.max(np.abs(mix)))
    if pk > 0.94:
        mix *= 0.94 / pk
    fx_path = OUT_WAV / "FX01_specialty_sequence.wav"
    save_wav(fx_path, mix, SR)
    st_fx = analyze(mix, SR)
    st_fx["sha256"] = sha256_file(fx_path)
    summary["cases"]["FX01_specialty_sequence.wav"] = st_fx
    print(f"  {'FX01_specialty_sequence.wav':<28} dur={st_fx['duration_s']}s  peak={st_fx['peak_dbfs']:>6.2f}dBFS")

    meta_path = OUT_META / "specialty_cymbals_results.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
