"""CY5.5 Generic External Audio Excitation Interface (Sidechain / Modal Resonator).

Allows any arbitrary PCM/WAV audio signal (one or multiple independent spatial inputs)
to excite the cymbal modal resonator as a generalized external force:
    F_k^ext(t) = sum_j gain_j * phi_k(r_j, theta_j) * x_j^ext(t)

Design & Physical Scope:
- Unidirectional excitation: the external audio source drives the cymbal modes without
  receiving mechanical reaction force back from the cymbal.
- Shares the exact modal vibration state with built-in strikes (unidirectional or
  bidirectional Hertz), supporting simultaneous strikes + external continuous input +
  clean free decay after the input ends.
- Supports BOTH Linear (exact ZOH ModalResonatorBank) and Nonlinear (SAV) models.
- Dry input pass-through is optional and defaults to 0.0 (resonator output only).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from .bidirectional_strike import HertzStickParams, render_bidirectional_linear_events
from .engine import CompiledCymbalArtifact, QualityTierCY5
from .nonlinear_modal import SAVNonlinearModalIntegrator
from .resonator import ModalResonatorBank
from .strike import StrikeEvent, generate_strike_force
from .synth import read_wav


@dataclass
class ExternalExcitationChannel:
    """Single spatial external audio excitation channel driving the cymbal surface at (r, theta)."""

    audio: np.ndarray  # Mono or multi-channel PCM signal (will be converted to mono float64)
    sample_rate: int = 48000
    radius_norm: float = 0.62
    angle_rad: float = 0.0
    gain: float = 1.0
    start_time_s: float = 0.0
    dc_remove: bool = True
    bandpass_hz: Optional[tuple[float, float]] = None  # Optional (f_lo, f_hi) band limiting
    label: str = "ext"

    @classmethod
    def from_wav(
        cls,
        wav_path: str | Path,
        radius_norm: float = 0.62,
        angle_rad: float = 0.0,
        gain: float = 1.0,
        start_time_s: float = 0.0,
        dc_remove: bool = True,
        bandpass_hz: Optional[tuple[float, float]] = None,
    ) -> "ExternalExcitationChannel":
        p = Path(wav_path)
        audio, sr = read_wav(p)
        return cls(
            audio=audio,
            sample_rate=sr,
            radius_norm=radius_norm,
            angle_rad=angle_rad,
            gain=gain,
            start_time_s=start_time_s,
            dc_remove=dc_remove,
            bandpass_hz=bandpass_hz,
            label=p.stem,
        )


def _preprocess_external_channel(
    ch: ExternalExcitationChannel,
    target_sr: int,
    n_samples_total: int,
) -> np.ndarray:
    """Convert to mono float64, resample to target_sr, optional DC removal & bandpass, and align to timeline."""
    x = np.asarray(ch.audio, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return np.zeros(n_samples_total, dtype=np.float64)

    if int(ch.sample_rate) != int(target_sr):
        g = math.gcd(int(target_sr), int(ch.sample_rate))
        x = resample_poly(x, up=int(target_sr) // g, down=int(ch.sample_rate) // g)

    nyq = 0.5 * target_sr
    if ch.dc_remove and x.size >= 32:
        # Causal 2nd-order 20 Hz high-pass (no pre-ringing before transient onset!)
        sos_hp = butter(2, 20.0 / nyq, btype="highpass", output="sos")
        x = sosfilt(sos_hp, x)

    if ch.bandpass_hz is not None and x.size >= 32:
        f_lo = max(20.0, float(ch.bandpass_hz[0]))
        f_hi = min(nyq * 0.94, float(ch.bandpass_hz[1]))
        if f_lo < f_hi:
            sos_bp = butter(3, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
            x = sosfilt(sos_bp, x)

    out = np.zeros(n_samples_total, dtype=np.float64)
    s0 = max(0, int(round(ch.start_time_s * target_sr)))
    if s0 < n_samples_total:
        avail = min(x.size, n_samples_total - s0)
        out[s0 : s0 + avail] = x[:avail] * float(ch.gain)
    return out


def render_with_external_excitation(
    artifact: CompiledCymbalArtifact,
    external_channels: list[ExternalExcitationChannel],
    strike_events: Optional[list[StrikeEvent]] = None,
    duration_s: Optional[float] = None,
    tail_s: float = 2.0,
    tier_override: Optional[QualityTierCY5] = None,
    dry_mix: float = 0.0,
    external_force_scale: float = 120.0,
) -> dict[str, Any]:
    """Render cymbal resonator driven by arbitrary external PCM/WAV channels (optionally combined
    with built-in strike events in the SAME shared vibration state).

    Supports:
    - Linear modal engine (`light`, `minimal_hertz`, `standard`): exact ZOH vectorized stepping
    - Nonlinear SAV modal engine (`full`): external force injected directly into both SAV coupled
      modes and remaining linear ZOH modes simultaneously!
    """
    t0 = time.perf_counter()
    spec = artifact.spec
    sr = artifact.sample_rate
    tier: QualityTierCY5 = tier_override if tier_override is not None else artifact.quality.tier
    bank = artifact.bank_base if tier == "minimal_hertz" else artifact.bank_active

    # Determine output duration automatically if omitted (cover all inputs + strikes + free decay tail)
    max_end = 0.5
    for ch in external_channels:
        ch_dur = ch.audio.shape[0] / max(float(ch.sample_rate), 1.0)
        max_end = max(max_end, ch.start_time_s + ch_dur + tail_s)
    if strike_events:
        for ev in strike_events:
            max_end = max(max_end, ev.time_s + tail_s)
    dur = float(duration_s) if duration_s is not None else max_end
    n_samples = int(round(dur * sr))

    # Preprocess all external audio channels onto shared 48 kHz timeline
    ext_signals = [_preprocess_external_channel(ch, sr, n_samples) for ch in external_channels]
    dry_sum = np.sum(ext_signals, axis=0) if ext_signals else np.zeros(n_samples, dtype=np.float64)

    # Check exact silence shortcut (zero input -> exact zero output!)
    has_ext = any(float(np.max(np.abs(s))) > 0.0 for s in ext_signals)
    has_strikes = bool(strike_events and any(ev.velocity > 0.0 for ev in strike_events))
    if not has_ext and not has_strikes:
        return {
            "audio": np.zeros(n_samples, dtype=np.float64),
            "tier": tier,
            "render_time_s": round(time.perf_counter() - t0, 5),
            "rtf": 0.0,
            "is_unidirectional_external": True,
            "dry_mix": float(dry_mix),
            "sav_result": None,
            "all_finite": True,
            "clipped": False,
        }

    # Build generalized external modal force matrix or per-channel drives
    # Scale external signal amplitude ([-1, 1]) into normalized resonator drive units:
    # external_force_scale ~ 120 maps a 0 dBFS transient impulse roughly to a medium strike's excitation.
    M = bank.num_modes
    ch_drives = [
        bank.spatial_response(ch.radius_norm, ch.angle_rad) * bank.excitation_gains * external_force_scale
        for ch in external_channels
    ]

    # Build unidirectional strike force pulses if combined with built-in strikes
    strike_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if has_strikes and strike_events:
        for ev in strike_events:
            if ev.velocity <= 0.0:
                continue
            s0 = int(round(ev.time_s * sr))
            if s0 >= n_samples:
                continue
            pulse = generate_strike_force(ev, sr, contact_time_ms_base=spec.strike_zones.unidirectional_contact_time_ms)
            sig = np.zeros(n_samples, dtype=np.float64)
            e0 = min(s0 + pulse.shape[0], n_samples)
            sig[s0:e0] = pulse[: e0 - s0]
            drv = bank.spatial_response(ev.radius_norm, ev.angle_rad) * bank.excitation_gains
            strike_pairs.append((sig, drv))

    if tier != "full":
        # Exact ZOH linear integration with shared state across ALL external channels + strikes
        res = ModalResonatorBank(bank, sample_rate=sr)
        out = np.zeros(n_samples, dtype=np.float64)
        a_step = res.a
        b_step = res.b
        gam_re = res.gamma.real
        gam_im = res.gamma.imag
        z = np.zeros(M, dtype=np.complex128)

        # Combine active channels into compact (K, n_samples) & (K, M) matrices for fast block BLAS!
        sigs_list = [s for s in ext_signals if float(np.max(np.abs(s))) > 0.0]
        drvs_list = [d for s, d in zip(ext_signals, ch_drives) if float(np.max(np.abs(s))) > 0.0]
        for s_st, d_st in strike_pairs:
            sigs_list.append(s_st)
            drvs_list.append(d_st)

        S_mat = np.vstack(sigs_list)  # (K, n_samples)
        D_mat = np.vstack(drvs_list)  # (K, M)
        # Find last active excitation sample so free-decay tail uses exact fast block decay!
        active_mask = np.any(np.abs(S_mat) > 1e-12, axis=0)
        last_active = int(np.where(active_mask)[0][-1]) + 1 if np.any(active_mask) else 0

        block = 256
        for b0 in range(0, last_active, block):
            b1 = min(b0 + block, last_active)
            # (B, K) @ (K, M) -> (B, M) generalized modal force for block
            F_blk = S_mat[:, b0:b1].T @ D_mat
            for i in range(b1 - b0):
                z = a_step * z + b_step * F_blk[i]
                out[b0 + i] = float(np.dot(gam_re, z.real) - np.dot(gam_im, z.imag))

        if last_active < n_samples:
            res.state = z
            out[last_active:n_samples] = res._process_free_decay_aligned(n_samples - last_active)

        audio = out * spec.musical.output_gain
        sav_res = None
    else:
        # Nonlinear SAV engine (coupled modes) + Linear ZOH (remaining modes) sharing exact external + strike drives
        if artifact.coupling is None:
            raise ValueError("Full nonlinear external excitation requires artifact compiled with tier='full'.")
        coup = artifact.coupling
        ov = coup.config.oversample
        fs_int = sr * ov
        T_int = n_samples * ov
        coupled_idx = coup.coupled_indices
        lin_mask = np.ones(M, dtype=bool)
        lin_mask[coupled_idx] = False
        lin_idx = np.where(lin_mask)[0]

        inv_rt_m = 1.0 / math.sqrt(artifact.shell_mass_kg)
        J_scale = spec.strike_zones.reference_impulse_scale
        modal_force_si = np.zeros((T_int, coupled_idx.shape[0]), dtype=np.float64)

        # Inject external channels (upsampled cleanly to fs_int) into SAV SI modal force
        for ch, sig48 in zip(external_channels, ext_signals):
            if float(np.max(np.abs(sig48))) <= 0.0:
                continue
            sig_int = resample_poly(sig48, up=ov, down=1)[:T_int] if ov > 1 else sig48
            phi_si = bank.spatial_response(ch.radius_norm, ch.angle_rad)[coupled_idx] * inv_rt_m
            # Convert normalized external force -> physical SI Newtons consistent with si_to_audio scale
            modal_force_si += (sig_int * external_force_scale * J_scale)[:, None] * phi_si[None, :]

        # Inject built-in strikes into SAV SI modal force
        if has_strikes and strike_events:
            for ev in strike_events:
                if ev.velocity <= 0.0:
                    continue
                s0 = int(round(ev.time_s * fs_int))
                if s0 >= T_int:
                    continue
                pulse = generate_strike_force(ev, fs_int, contact_time_ms_base=spec.strike_zones.unidirectional_contact_time_ms)
                e0 = min(s0 + pulse.shape[0], T_int)
                phi_si = bank.spatial_response(ev.radius_norm, ev.angle_rad)[coupled_idx] * inv_rt_m
                modal_force_si[s0:e0] += (pulse[: e0 - s0] * J_scale)[:, None] * phi_si[None, :]

        si_to_audio = (bank.excitation_gains[coupled_idx] * math.sqrt(artifact.shell_mass_kg)) / J_scale
        integ = SAVNonlinearModalIntegrator(
            bank, coup, sample_rate=sr, exact_damped_prewarp=spec.exact_damped_prewarp
        )
        sav_res = integ.integrate_force_array(modal_force_si, si_to_audio_scale=si_to_audio)

        # Remaining linear modes at 48 kHz
        lin_audio = np.zeros(n_samples, dtype=np.float64)
        if lin_idx.size > 0:
            from .modes import ModalBank
            lin_bank = ModalBank(
                frequencies_hz=bank.frequencies_hz[lin_idx],
                decay_rates=bank.decay_rates[lin_idx],
                t60_seconds=bank.t60_seconds[lin_idx],
                excitation_gains=bank.excitation_gains[lin_idx],
                initial_phases=bank.initial_phases[lin_idx],
                radiation_weights=bank.radiation_weights[lin_idx],
                nodal_diameters=bank.nodal_diameters[lin_idx],
                nodal_circles=bank.nodal_circles[lin_idx],
                angular_parity=bank.angular_parity[lin_idx],
                radial_grid=bank.radial_grid,
                radial_profiles=bank.radial_profiles[lin_idx],
                model_type=bank.model_type,
            )
            lres = ModalResonatorBank(lin_bank, sample_rate=sr)
            sigs_list = [s for s in ext_signals if float(np.max(np.abs(s))) > 0.0]
            drvs_list = [
                bank.spatial_response(ch.radius_norm, ch.angle_rad)[lin_idx] * lin_bank.excitation_gains * external_force_scale
                for ch, s in zip(external_channels, ext_signals) if float(np.max(np.abs(s))) > 0.0
            ]
            for s_st, d_st in strike_pairs:
                sigs_list.append(s_st)
                drvs_list.append(d_st[lin_idx])
            S_mat = np.vstack(sigs_list)
            D_mat = np.vstack(drvs_list)
            active_mask = np.any(np.abs(S_mat) > 1e-12, axis=0)
            last_active = int(np.where(active_mask)[0][-1]) + 1 if np.any(active_mask) else 0
            z = np.zeros(lin_idx.size, dtype=np.complex128)
            a_l, b_l = lres.a, lres.b
            gr, gi = lres.gamma.real, lres.gamma.imag
            for b0 in range(0, last_active, 256):
                b1 = min(b0 + 256, last_active)
                F_blk = S_mat[:, b0:b1].T @ D_mat
                for i in range(b1 - b0):
                    z = a_l * z + b_l * F_blk[i]
                    lin_audio[b0 + i] = float(np.dot(gr, z.real) - np.dot(gi, z.imag))
            if last_active < n_samples:
                lres.state = z
                lin_audio[last_active:n_samples] = lres._process_free_decay_aligned(n_samples - last_active)

        audio = (sav_res.audio[:n_samples] + lin_audio) * spec.musical.output_gain

    if abs(dry_mix) > 1e-9:
        audio = audio + float(dry_mix) * dry_sum

    elapsed = time.perf_counter() - t0
    return {
        "audio": audio,
        "tier": tier,
        "render_time_s": round(elapsed, 4),
        "rtf": round(elapsed / max(dur, 1e-6), 4),
        "is_unidirectional_external": True,
        "dry_mix": float(dry_mix),
        "sav_result": sav_res,
        "all_finite": bool(np.all(np.isfinite(audio))),
        "clipped": bool(np.max(np.abs(audio)) > 1.0),
    }


# ---------------------------------------------------------------------------
# Deterministic Synthetic Test Excitation Signal Generators (CY5.5 Demos)
# ---------------------------------------------------------------------------


def make_impulse_excitation(sample_rate: int = 48000, duration_s: float = 0.05) -> np.ndarray:
    """Crisp band-safe 0.25 ms raised-cosine impulse."""
    n = int(round(duration_s * sample_rate))
    x = np.zeros(n, dtype=np.float64)
    w_len = max(4, int(round(0.00025 * sample_rate)))
    s0 = int(round(0.01 * sample_rate))
    t = np.linspace(0.0, math.pi, w_len)
    x[s0 : s0 + w_len] = np.sin(t) ** 2
    return x


def make_sine_sweep_excitation(
    sample_rate: int = 48000,
    duration_s: float = 2.0,
    f_start_hz: float = 120.0,
    f_end_hz: float = 10000.0,
) -> np.ndarray:
    """Logarithmic sine sweep revealing the cymbal's exact modal resonance transfer function."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    k = math.log(f_end_hz / f_start_hz) / duration_s
    phase = 2.0 * math.pi * f_start_hz * (np.exp(k * t) - 1.0) / k
    env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (duration_s - t) / 0.05)
    return 0.12 * env * np.sin(phase)


def make_bandlimited_noise_burst(
    sample_rate: int = 48000,
    duration_s: float = 0.6,
    f_lo_hz: float = 1200.0,
    f_hi_hz: float = 9000.0,
    seed: int = 5501,
) -> np.ndarray:
    """Deterministic band-limited noise swell burst (brush / scrape-like excitation)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    raw = rng.standard_normal(n)
    nyq = 0.5 * sample_rate
    sos = butter(3, [f_lo_hz / nyq, min(f_hi_hz, nyq * 0.94) / nyq], btype="bandpass", output="sos")
    filt = sosfilt(sos, raw)
    filt /= max(float(np.std(filt)), 1e-9)
    env = np.sin(math.pi * np.clip(t / duration_s, 0.0, 1.0)) ** 1.5
    return 0.10 * env * filt


def make_short_percussive_signal(sample_rate: int = 48000, duration_s: float = 0.25, seed: int = 5502) -> np.ndarray:
    """Short synthetic percussive snare/rimshot-like transient (body thump + crisp snap)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    body = np.exp(-28.0 * t) * np.sin(2.0 * math.pi * (210.0 + 180.0 * np.exp(-90.0 * t)) * t)
    snap_raw = rng.standard_normal(n)
    sos = butter(2, [1500.0 / (0.5 * sample_rate), 8500.0 / (0.5 * sample_rate)], btype="bandpass", output="sos")
    snap = sosfilt(sos, snap_raw) * np.exp(-55.0 * t)
    sig = 0.35 * body + 0.55 * snap / max(float(np.max(np.abs(snap))), 1e-9)
    return 0.28 * sig


def make_sustained_musical_tone(sample_rate: int = 48000, duration_s: float = 2.2) -> np.ndarray:
    """Sustained harmonic musical chord/pad exciting the cymbal as a resonant metallic reverb plate."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    env = np.minimum(1.0, t / 0.18) * np.minimum(1.0, np.maximum(0.0, (duration_s - t) / 0.25))
    # Rich bowed/brass-like triad (A3=220, E4=330, B4=493.88 Hz with upper harmonics)
    sig = np.zeros(n, dtype=np.float64)
    for f0 in (220.0, 329.63, 493.88):
        for h in range(1, 7):
            sig += (1.0 / (h**1.2)) * np.sin(2.0 * math.pi * f0 * h * t + 0.3 * h)
    sig /= max(float(np.max(np.abs(sig))), 1e-9)
    return 0.08 * env * sig
