"""Offline modal peak analysis of permissively licensed metallic bells/percussion."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas

enforce_single_thread_blas()

import numpy as np
from scipy import signal

REF_DIR = ROOT / "outputs/reference/permissive_bells"
OUT_JSON = ROOT / "outputs/metadata/permissive_bells_analysis.json"


def main() -> None:
    files = [
        ("Cowbell.ogg", "Public Domain", "cowbell", 0.0, 2.5),
        ("Agogo.ogg", "Public Domain", "agogo", 0.0, 3.0),
        ("LatinTriangle.ogg", "Public Domain", "triangle", 0.0, 4.0),
        ("Small_tibetan_singing_bowl.ogg", "CC BY-SA 4.0", "singing_bowl", 0.0, 14.0),
    ]
    out = {}
    for fname, lic, tag, t0, t1 in files:
        path = REF_DIR / fname
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-f", "f32le", "-"],
            capture_output=True,
            check=True,
        )
        x = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
        x -= np.mean(x)
        sr = 44100
        seg = x[int(t0 * sr) : min(len(x), int(t1 * sr))]
        n_fft = 262144
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
        fr = np.fft.rfftfreq(n_fft, 1.0 / sr)
        sdb = 20.0 * np.log10(np.maximum(sp, 1e-15))
        sdb -= np.max(sdb)
        pks, _ = signal.find_peaks(sdb, height=-24.0, prominence=4.0, distance=max(1, int(round(10.0 / (sr / n_fft)))))
        top = [{"hz": round(float(fr[p]), 1), "db": round(float(sdb[p]), 1)} for p in pks[np.argsort(sdb[pks])[::-1][:12]]]
        cent = float(np.sum(fr * sp) / (np.sum(sp) + 1e-18))
        print(f"=== {fname} ({lic}, dur={len(x)/sr:.2f}s, cent={cent:.0f} Hz) ===")
        for p in sorted(top, key=lambda d: d["hz"]):
            print(f"  {p['hz']:8.1f} Hz  {p['db']:6.1f} dB")
        out[tag] = {
            "file": fname,
            "license": lic,
            "sr": sr,
            "dur_s": round(len(x) / sr, 2),
            "centroid_hz": round(cent, 0),
            "peaks": top,
        }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
