"""High-level cymbal synthesizer and 24-bit PCM WAV I/O utilities."""

from __future__ import annotations

import time
import tracemalloc
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from .config import CymbalConfig
from .modes import ModalBank, generate_modes
from .resonator import ModalResonatorBank
from .strike import StrikeEvent, generate_strike_noise


@dataclass
class RenderResult:
    """Output and diagnostics from a synthesis render."""

    audio: np.ndarray  # Final mono float64 audio (modal + noise) * output_gain
    modal_audio: np.ndarray  # Pure modal output * output_gain (before noise)
    noise_audio: np.ndarray  # Pure auxiliary noise * output_gain (0 if noise_mix == 0)
    sample_rate: int
    render_time_s: float
    peak: float
    rms: float
    clipped: bool
    peak_memory_bytes: int
    events: list[StrikeEvent]
    metadata: dict[str, Any] = field(default_factory=dict)


class CymbalSynthesizer:
    """Stateful CY1 Linear Modal Synthesis Cymbal Engine."""

    def __init__(
        self,
        config: CymbalConfig,
        modes: Optional[ModalBank] = None,
        block_size: int = 512,
    ) -> None:
        self.config = config
        t0 = time.perf_counter()
        self.modes = modes if modes is not None else generate_modes(config)
        self.mode_gen_time_s = time.perf_counter() - t0
        self.resonator = ModalResonatorBank(
            modes=self.modes,
            sample_rate=config.synthesis.sample_rate,
            block_size=block_size,
        )

    def reset(self) -> None:
        self.resonator.reset()

    def render_events(
        self,
        events: list[StrikeEvent],
        duration_s: float,
        reset_before: bool = True,
        noise_mix_override: Optional[float] = None,
        measure_memory: bool = False,
        exact_naive: bool = False,
    ) -> RenderResult:
        """Render a sequence of strike events through the stateful modal resonator bank."""
        if duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {duration_s}")

        sr = self.config.synthesis.sample_rate
        num_samples = int(round(duration_s * sr))

        if reset_before:
            self.reset()

        noise_mix = (
            self.config.strike_defaults.noise_mix
            if noise_mix_override is None
            else float(noise_mix_override)
        )

        peak_mem = 0
        if measure_memory:
            tracemalloc.start()

        t0 = time.perf_counter()
        raw_modal = self.resonator.process_events(
            events=events,
            num_samples=num_samples,
            contact_time_ms_base=self.config.strike_defaults.contact_time_ms_base,
            exact_naive=exact_naive,
        )
        raw_noise = generate_strike_noise(
            events=events,
            num_samples=num_samples,
            sample_rate=sr,
            seed=self.config.synthesis.seed,
            noise_mix=noise_mix,
        )
        gain = self.config.synthesis.output_gain
        modal_audio = raw_modal * gain
        noise_audio = raw_noise * gain
        audio = modal_audio + noise_audio
        render_time = time.perf_counter() - t0

        if measure_memory:
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size > 0 else 0.0
        clipped = bool(peak > 1.0)

        meta = {
            "version": __version__,
            "preset_name": self.config.name,
            "model_type": self.config.synthesis.model_type,
            "sample_rate": sr,
            "duration_s": duration_s,
            "num_samples": num_samples,
            "seed": self.config.synthesis.seed,
            "mode_count": self.modes.num_modes,
            "output_gain": gain,
            "noise_mix": noise_mix,
            "mode_gen_time_s": self.mode_gen_time_s,
            "render_time_s": render_time,
            "realtime_factor": render_time / duration_s,
            "peak": peak,
            "peak_dbfs": 20.0 * np.log10(max(peak, 1e-12)),
            "rms": rms,
            "rms_dbfs": 20.0 * np.log10(max(rms, 1e-12)),
            "clipped": clipped,
            "peak_memory_bytes": peak_mem,
        }

        return RenderResult(
            audio=audio,
            modal_audio=modal_audio,
            noise_audio=noise_audio,
            sample_rate=sr,
            render_time_s=render_time,
            peak=peak,
            rms=rms,
            clipped=clipped,
            peak_memory_bytes=peak_mem,
            events=list(events),
            metadata=meta,
        )

    def render_single_strike(
        self,
        zone: str = "bow",
        velocity: float = 0.70,
        duration_s: float = 4.0,
        stick_hardness: Optional[float] = None,
        angle_rad: Optional[float] = None,
        onset_s: float = 0.02,
        noise_mix_override: Optional[float] = None,
        measure_memory: bool = False,
    ) -> RenderResult:
        """Convenience wrapper to render a single strike at Bell, Bow, or Edge."""
        ev = StrikeEvent.at_zone(
            zone=zone,
            time_s=onset_s,
            velocity=velocity,
            stick_hardness=(
                self.config.strike_defaults.stick_hardness
                if stick_hardness is None
                else stick_hardness
            ),
            angle_rad=(
                self.config.strike_defaults.strike_angle_rad
                if angle_rad is None
                else angle_rad
            ),
        )
        return self.render_events(
            events=[ev],
            duration_s=duration_s,
            reset_before=True,
            noise_mix_override=noise_mix_override,
            measure_memory=measure_memory,
        )

    def estimate_runtime_state_bytes(self) -> dict[str, int]:
        """Estimate memory footprint (core resonator state vs Python BLAS cache)."""
        M = self.modes.num_modes
        # Core DSP state needed in Rust/WASM (f32 complex state + poles + drive + gamma):
        # 6 arrays of complex/real f32 (~32 bytes/mode) + 256-pt radial profile if needed
        rust_core_f32 = M * 32
        python_f64_core = (
            self.resonator.state.nbytes
            + self.resonator.a.nbytes
            + self.resonator.b.nbytes
            + self.resonator.gamma.nbytes
            + self.resonator.poles.nbytes
        )
        python_blas_cache = self.resonator._C.nbytes + self.resonator._S.nbytes
        mode_bank_bytes = (
            self.modes.frequencies_hz.nbytes
            + self.modes.decay_rates.nbytes
            + self.modes.radiation_weights.nbytes
            + self.modes.radial_profiles.nbytes
        )
        return {
            "rust_wasm_core_f32_bytes": rust_core_f32,
            "python_resonator_core_bytes": int(python_f64_core),
            "python_blas_cache_bytes": int(python_blas_cache),
            "mode_bank_bytes": int(mode_bank_bytes),
            "total_python_bytes": int(
                python_f64_core + python_blas_cache + mode_bank_bytes
            ),
        }


def normalize_audio(audio: np.ndarray, target_peak_dbfs: float = -1.0) -> np.ndarray:
    """Scale audio to a target peak level in dBFS (for separate timbre-comparison WAVs)."""
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak <= 1e-12:
        return audio.copy()
    target_linear = 10.0 ** (target_peak_dbfs / 20.0)
    return audio * (target_linear / peak)


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    allow_clipping: bool = False,
) -> None:
    """Write mono float audio in [-1, 1] to standard uncompressed PCM WAV (16- or 24-bit)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Cannot save WAV: audio contains NaN or Inf.")
    peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    if peak > 1.0 and not allow_clipping:
        raise ValueError(
            f"Unintended clipping detected (peak={peak:.4f} > 1.0) when saving {out_path}. "
            "Reduce output_gain rather than hiding clipping."
        )

    clipped = np.clip(x, -1.0, 1.0)

    if bit_depth == 24:
        max_int = (1 << 23) - 1
        ints = np.round(clipped * max_int).astype("<i4")
        # Extract 3 little-endian bytes per sample
        raw_bytes = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        sampwidth = 3
    elif bit_depth == 16:
        max_int = (1 << 15) - 1
        ints = np.round(clipped * max_int).astype("<i2")
        raw_bytes = ints.tobytes()
        sampwidth = 2
    else:
        raise ValueError(f"Unsupported bit_depth={bit_depth}; use 16 or 24.")

    import os

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(int(sample_rate))
        wf.writeframes(raw_bytes)
    os.replace(tmp_path, out_path)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read 16-, 24-, or 32-bit PCM / float WAV into mono float64 array in [-1, 1]."""
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / float(1 << 15)
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        # Sign-extend 24-bit little-endian to int32
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, :3] = b
        padded[:, 3] = np.where((b[:, 2] & 0x80) != 0, 0xFF, 0x00)
        ints = padded.view("<i4").ravel()
        data = ints.astype(np.float64) / float(1 << 23)
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        # Fallback to scipy for float WAVs etc.
        from scipy.io import wavfile

        sr, arr = wavfile.read(str(p))
        data = arr.astype(np.float64)
        if np.issubdtype(arr.dtype, np.integer):
            data = data / float(np.iinfo(arr.dtype).max)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data, int(sr)

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, int(sr)
