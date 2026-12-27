"""Offline acoustic analysis of permissively licensed cymbal/gong reference recordings.

Reference files are stored ONLY under gitignored `outputs/reference/permissive_cymbals/`
and are never committed, redistributed, or embedded in synthesis output.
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

REF_DIR = ROOT / "outputs/reference/permissive_cymbals"
OUT_JSON = ROOT / "outputs/metadata/permissive_cymbals_analysis.json"


def load_mono(path: Path) -> Tuple[np.ndarray, int, int, float]:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,duration",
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
    ch = int(info["channels"])
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    x = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    x -= np.mean(x)
    return x, sr, ch, len(x) / sr


def band_energy_and_centroid(seg: np.ndarray, sr: int) -> Tuple[float, Dict[str, float]]:
    if len(seg) < 256:
        return 0.0, {}
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    mag = np.sqrt(spec)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    tot = float(np.sum(spec) + 1e-18)
    cent = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-18))
    bands = [(40, 250), (250, 800), (800, 2000), (2000, 5000), (5000, 10000), (10000, 20000)]
    be: Dict[str, float] = {}
    for lo, hi in bands:
        hi_c = min(hi, int(0.49 * sr))
        if lo >= hi_c:
            be[f"{lo}-{hi}"] = 0.0
            continue
        m = (freqs >= lo) & (freqs < hi_c)
        be[f"{lo}-{hi}"] = round(100.0 * float(np.sum(spec[m])) / tot, 1)
    return round(cent, 0), be


def main() -> None:
    entries = [
        ("China_cymbal_music.ogg", "CC BY-SA 4.0", "Krol111", "https://commons.wikimedia.org/wiki/File:China_cymbal_music.ogg", "china"),
        ("Cymbal_sounds.ogg", "Public Domain", "aradlaw (pdsounds.org #699)", "https://commons.wikimedia.org/wiki/File:Cymbal_sounds.ogg", "sabian16"),
        ("Gong_or_bell_vibrant.ogg", "Public Domain", "stephan (pdsounds.org #200)", "https://commons.wikimedia.org/wiki/File:Gong_or_bell_vibrant.ogg", "gong"),
    ]

    results: Dict[str, object] = {}
    for fname, lic, artist, url, tag in entries:
        path = REF_DIR / fname
        if not path.exists():
            print(f"SKIP missing: {path}")
            continue
        x, sr, ch, dur = load_mono(path)
        pk = float(np.max(np.abs(x)))

        win = max(64, int(0.01 * sr))
        nw = len(x) // win
        env = np.sqrt(np.mean(x[: nw * win].reshape(nw, win) ** 2, axis=1) + 1e-18)
        onset_idx = int(np.argmax(env > 0.12 * np.max(env))) * win
        onset_s = onset_idx / sr

        seg_all = x[onset_idx:]
        seg_e = seg_all[: min(len(seg_all), int(0.35 * sr))]
        seg_m = seg_all[min(len(seg_all) - 1, int(0.35 * sr)) : min(len(seg_all), int(1.8 * sr))]
        c_early, be_early = band_energy_and_centroid(seg_e, sr)
        c_mid, be_mid = band_energy_and_centroid(seg_m, sr)

        # Overall T60 estimate
        t_max = min(len(seg_all) / sr, 12.0 if tag == "gong" else 2.8)
        hop = int(0.05 * sr)
        ns = int(t_max * sr) // hop
        t60 = None
        if ns >= 8:
            e2 = np.sqrt(np.mean(seg_all[: ns * hop].reshape(ns, hop) ** 2, axis=1) + 1e-18)
            db = 20.0 * np.log10(np.maximum(e2, 1e-12))
            tt = np.arange(ns) * 0.05
            mask = (tt >= 0.08) & (db >= np.max(db) - 42.0)
            if np.sum(mask) >= 6:
                sl, _ = np.polyfit(tt[mask], db[mask], 1)
                t60 = round(float(-60.0 / sl), 2) if sl < -0.2 else None

        # Narrowband peaks (first 4s)
        pseg = seg_all[: min(len(seg_all), int(4.0 * sr))]
        n_fft = 131072
        sp = np.abs(np.fft.rfft(pseg * np.hanning(len(pseg)), n=n_fft))
        fr = np.fft.rfftfreq(n_fft, 1.0 / sr)
        sdb = 20.0 * np.log10(np.maximum(sp, 1e-15))
        sdb -= np.max(sdb)
        pks, _ = signal.find_peaks(sdb, height=-28.0, prominence=4.0, distance=max(1, int(round(12.0 / (sr / n_fft)))))
        top_p: List[Dict[str, float]] = [
            {"hz": round(float(fr[p]), 1), "db": round(float(sdb[p]), 1)}
            for p in pks[np.argsort(sdb[pks])[::-1][:10]]
        ]

        # Band-wise T60 (for decay profile shape)
        band_t60 = {}
        for lo, hi in [(200, 800), (800, 2000), (2000, 5000), (5000, 12000)]:
            hi_c = min(hi, int(0.47 * sr))
            if lo >= hi_c:
                continue
            sos = signal.butter(4, [lo / (0.5 * sr), hi_c / (0.5 * sr)], btype="bandpass", output="sos")
            y = signal.sosfiltfilt(sos, seg_all[: int(t_max * sr)])
            ns_b = len(y) // hop
            if ns_b >= 8:
                eb = np.sqrt(np.mean(y[: ns_b * hop].reshape(ns_b, hop) ** 2, axis=1) + 1e-18)
                dbb = 20.0 * np.log10(np.maximum(eb, 1e-12))
                ttb = np.arange(ns_b) * 0.05
                mb = (ttb >= 0.08) & (dbb >= np.max(dbb) - 38.0)
                if np.sum(mb) >= 6:
                    slb, _ = np.polyfit(ttb[mb], dbb[mb], 1)
                    band_t60[f"{lo}-{hi}"] = round(float(-60.0 / slb), 2) if slb < -0.2 else None

        print(f"=== {fname} ({lic} / {artist}) ===")
        print(f"  SR={sr} Hz, ch={ch}, dur={dur:.2f}s, onset={onset_s:.3f}s, peak={20*math.log10(max(pk,1e-12)):.2f} dBFS, T60≈{t60}s")
        print(f"  Centroid: early(0-0.35s)={c_early:.0f} Hz, mid(0.35-1.8s)={c_mid:.0f} Hz")
        print(f"  Early band%: {be_early}")
        print(f"  Mid   band%: {be_mid}")
        print(f"  Band T60(s): {band_t60}")
        print("  Top peaks: " + ", ".join(f"{p['hz']}Hz({p['db']}dB)" for p in top_p[:8]))

        results[tag] = {
            "file": fname,
            "license": lic,
            "artist": artist,
            "source_url": url,
            "sr": sr,
            "ch": ch,
            "dur_s": round(dur, 2),
            "onset_s": round(onset_s, 3),
            "t60_s": t60,
            "centroid_early_hz": c_early,
            "centroid_mid_hz": c_mid,
            "band_pct_early": be_early,
            "band_pct_mid": be_mid,
            "band_t60_s": band_t60,
            "top_peaks": top_p,
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
