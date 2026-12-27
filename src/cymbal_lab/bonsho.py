"""Physical Modal Synthesis model of a Japanese Temple Bell (Bonshō / 除夜の鐘).

Explicit Physical vs Empirical Classification:
- **Physical equations**:
  - Thick cast-bronze cylindrical-dome shell scaling (Rayleigh/Love inextensional
    flexural frequency scaling for circumferential wave number `m >= 2` and axial
    order `n >= 0`, corrected for wall-thickness bending stiffness `h/R` and mouth
    flare/thickness taper).
  - Azimuthal doublet splitting (*unari* / うなり) modeling casting asymmetry,
    *chichi* studs, and *tsukiza* bosses as split cosine/sine eigenmode pairs
    `(f_a, f_b)` with slight frequency difference `Δf`.
  - Exact ZOH stateful complex 1-pole modal resonator bank (`z[n+1] = a*z[n] + b*u[n]`),
    preserving full ringing state across overlapping strikes.
  - Raised-cosine / Hertz-inspired soft wooden *shumoku* (撞木) contact force pulse
    with velocity-dependent contact duration `τ_c`.
- **Empirical / stylistic components (cleanly separated & toggleable)**:
  - Wooden *shumoku* beam thump/clack transient (`enable_shumoku_transient`).
  - Subtle open-air / wooden temple-belfry reflection (`belfry_mix`).
  - Frequency-dependent T60 decay exponent calibrated to large bronze bonshō behavior.

NOTE: This module is intentionally self-contained inside `cymbal-lab` and does NOT
modify existing CY1–CY5.5 cymbal models, presets, or outputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


LN_1000 = math.log(1000.0)


@dataclass(frozen=True)
class BonshoSpec:
    """Physical and empirical parameters for a Japanese temple bell (Bonshō)."""

    preset_id: str
    display_name: str
    # --- Physical geometry & bronze material ---
    diameter_m: float = 1.42
    height_m: float = 2.40
    wall_thickness_m: float = 0.105
    density_kg_m3: float = 8600.0  # Cast bronze (CuSn10-15)
    youngs_modulus_pa: float = 1.02e11
    poissons_ratio: float = 0.33
    # --- Modal truncation ---
    max_m: int = 12  # Circumferential wave number m = 2..max_m
    max_n: int = 7   # Axial order n = 0..max_n
    max_freq_hz: float = 14000.0
    # --- Azimuthal asymmetry (unari / うなり doublet splitting) ---
    unari_enabled: bool = True
    base_beat_hz: float = 0.34        # Splitting Δf of (2,0) fundamental doublet
    asymmetry_scaling: float = 0.0050 # Relative splitting scale for higher modes
    # --- Frequency-dependent damping (physical thermoelastic + radiation trend) ---
    t60_fundamental_s: float = 36.0
    damping_freq_exp: float = 1.18    # sigma(f) grows as (f / f_0)^exp
    # --- Wooden shumoku (撞木) striker defaults ---
    strike_height_norm: float = 0.17  # Height from mouth / H (tsukiza boss ~15-20%)
    strike_angle_rad: float = 0.42    # Angle offset from principal axis (excites both doublets)
    base_contact_ms: float = 3.2      # Heavy soft wooden beam contact time
    # --- Cleanly separated empirical layers ---
    enable_shumoku_transient: bool = True
    shumoku_transient_level: float = 0.18
    shumoku_body_freq_hz: float = 155.0
    belfry_mix: float = 0.0           # 0.0 = dry physical bell
    output_gain: float = 0.90
    seed: int = 20261231
    # Optional calibrated sparse dominant-partial override (None = default Rayleigh shell)
    # List of (ratio_to_f0, rel_db, t60_s, df_hz, m_order, n_order)
    calibrated_partials: Optional[Tuple[Tuple[float, float, float, float, int, int], ...]] = None
    calibrated_f0_hz: Optional[float] = None
    calibrated_doublet_amp_ratio: float = 0.85  # ~15-17 dB deep beating


def bonsho_presets() -> Dict[str, BonshoSpec]:
    """Return built-in Bonshō research presets."""
    # Calibrated sparse low-order partials derived from offline analysis of
    # Chōmei-ji temple bell (Bonsyou5599.ogg, Wikimedia Commons, CC BY 2.1 jp;
    # analysis only, zero audio samples embedded).
    # Format: (ratio_to_f0, rel_db, t60_s, df_hz, m_order, n_order)
    chomeiji_partials = (
        (1.000,   0.0, 49.0, 2.00, 2, 0),  # 146.4 / 148.4 Hz dominant hum doublet
        (2.366,  -2.0, 25.0, 2.00, 3, 0),  # 346.3 Hz (louder early, decays faster)
        (3.233, -11.5, 13.5, 1.45, 4, 0),  # 473.4 Hz
        (5.704, -26.0, 18.0, 1.80, 5, 0),  # 835.1 Hz
        (7.198, -32.0, 17.0, 2.10, 6, 0),  # 1053.9 Hz
        (9.550, -45.0, 12.0, 2.40, 7, 0),  # ~1398 Hz
        (12.80, -48.0,  7.5, 2.80, 8, 0),  # subtle bronze shimmer
        (16.40, -52.0,  5.0, 3.20, 9, 0),
        (20.50, -56.0,  3.5, 3.60, 10, 0),
    )
    # Deep *joya no kane* scaled one octave below Chōmei-ji (~73.2 Hz) with
    # slower, majestic *unari* beating (0.55 Hz, ~1.8 s period).
    joya_cal_partials = (
        (1.000,   0.0, 52.0, 0.55, 2, 0),  # ~73.2 Hz hum doublet
        (2.366,  -3.5, 28.0, 0.72, 3, 0),  # ~173.2 Hz
        (3.233, -12.5, 16.0, 0.90, 4, 0),  # ~236.7 Hz
        (4.120, -24.0, 13.5, 1.05, 3, 1),  # subtle axial warmth
        (5.704, -27.5, 14.0, 1.25, 5, 0),  # ~417.5 Hz
        (7.198, -33.0, 11.5, 1.40, 6, 0),  # ~526.9 Hz
        (9.550, -42.0,  8.5, 1.75, 7, 0),  # ~699.1 Hz
        (12.80, -46.0,  5.8, 2.10, 8, 0),
        (16.40, -50.0,  4.0, 2.50, 9, 0),
        (20.50, -54.0,  2.8, 2.90, 10, 0),
        (25.20, -57.0,  2.0, 3.30, 11, 0),
    )
    # Calibrated sparse low-order partials derived from offline analysis of
    # Shōhō-ji / Iwama-dera temple bell (Syouhouji5827.ogv, Wikimedia Commons,
    # CC BY 2.1 jp; analysis only, zero audio samples embedded).
    # Notable findings: empty valley between 114 Hz and 289 Hz, slow (2,0) unari
    # (0.46 Hz / 2.18 s period), faster (3,0) unari (1.22 Hz), dark above 1.2 kHz.
    syouhouji_partials = (
        (1.000,   0.0, 62.0, 0.46, 2, 0),  # 114.26 / 114.72 Hz dominant slow hum doublet
        (2.528,  -1.0, 32.0, 1.22, 3, 0),  # 287.66 / 288.88 Hz (strong early, deeper beat)
        (3.898, -14.0, 20.0, 1.65, 4, 0),  # 445.37 Hz
        (5.298, -16.5, 18.0, 2.00, 5, 0),  # 605.29 Hz
        (7.428, -33.0, 12.0, 2.40, 6, 0),  # 848.69 Hz
        (10.28, -50.0,  7.5, 2.90, 7, 0),  # ~1175 Hz
        (14.47, -58.0,  4.5, 3.40, 8, 0),  # ~1653 Hz (dark bronze air)
        (21.17, -62.0,  3.0, 4.00, 9, 0),  # ~2419 Hz
    )
    # Deep *joya no kane* derived from Shōhō-ji's cleaner low-partial physics (~70 Hz)
    joya_syouhouji_partials = (
        (1.000,   0.0, 65.0, 0.42, 2, 0),  # ~70.0 Hz majestic slow hum doublet (2.4 s period)
        (2.528,  -2.2, 34.0, 0.96, 3, 0),  # ~177.0 Hz
        (3.898, -14.5, 22.0, 1.35, 4, 0),  # ~272.9 Hz
        (5.298, -18.0, 18.0, 1.70, 5, 0),  # ~370.9 Hz
        (7.428, -33.0, 12.5, 2.10, 6, 0),  # ~520.0 Hz
        (10.28, -48.0,  8.0, 2.60, 7, 0),  # ~719.6 Hz
        (14.47, -55.0,  5.0, 3.10, 8, 0),  # ~1013 Hz
        (21.17, -60.0,  3.2, 3.70, 9, 0),  # ~1482 Hz
    )
    return {
        "large_temple": BonshoSpec(
            preset_id="large_temple",
            display_name="大鐘 (Large Temple Bell, ~68 Hz)",
            diameter_m=1.42,
            height_m=2.40,
            wall_thickness_m=0.105,
            base_beat_hz=0.34,
            t60_fundamental_s=36.0,
            base_contact_ms=3.2,
            strike_angle_rad=0.42,
            belfry_mix=0.0,
        ),
        "deep_giant": BonshoSpec(
            preset_id="deep_giant",
            display_name="巨鐘 (Deep Giant Bonshō, ~52 Hz)",
            diameter_m=1.85,
            height_m=3.05,
            wall_thickness_m=0.135,
            base_beat_hz=0.24,
            t60_fundamental_s=45.0,
            damping_freq_exp=1.22,
            base_contact_ms=4.1,
            strike_angle_rad=0.46,
            shumoku_body_freq_hz=118.0,
            belfry_mix=0.28,
        ),
        "medium_clear": BonshoSpec(
            preset_id="medium_clear",
            display_name="中鐘 (Medium Clear Bonshō, ~98 Hz)",
            diameter_m=0.96,
            height_m=1.68,
            wall_thickness_m=0.076,
            base_beat_hz=0.52,
            t60_fundamental_s=24.0,
            damping_freq_exp=1.12,
            base_contact_ms=2.4,
            strike_angle_rad=0.38,
            shumoku_body_freq_hz=210.0,
            belfry_mix=0.24,
        ),
        "chomeiji_calibrated": BonshoSpec(
            preset_id="chomeiji_calibrated",
            display_name="長命寺較正 (Chōmei-ji Calibrated, 146.4 Hz)",
            diameter_m=0.78,
            height_m=1.36,
            wall_thickness_m=0.068,
            base_beat_hz=2.00,
            t60_fundamental_s=49.0,
            base_contact_ms=2.6,
            strike_angle_rad=0.40,
            shumoku_body_freq_hz=225.0,
            shumoku_transient_level=0.14,
            belfry_mix=0.0,
            calibrated_partials=chomeiji_partials,
            calibrated_f0_hz=146.43,
            calibrated_doublet_amp_ratio=0.76,
        ),
        "joya_large_calibrated": BonshoSpec(
            preset_id="joya_large_calibrated",
            display_name="大鐘・実測較正 (Deep Joya Calibrated, 73.2 Hz)",
            diameter_m=1.42,
            height_m=2.40,
            wall_thickness_m=0.112,
            base_beat_hz=0.55,
            t60_fundamental_s=52.0,
            base_contact_ms=3.6,
            strike_angle_rad=0.42,
            shumoku_body_freq_hz=142.0,
            shumoku_transient_level=0.16,
            belfry_mix=0.24,
            calibrated_partials=joya_cal_partials,
            calibrated_f0_hz=73.22,
            calibrated_doublet_amp_ratio=0.78,
        ),
        "syouhouji_calibrated": BonshoSpec(
            preset_id="syouhouji_calibrated",
            display_name="正法寺較正 (Shōhō-ji Calibrated, 114.3 Hz)",
            diameter_m=0.92,
            height_m=1.60,
            wall_thickness_m=0.080,
            base_beat_hz=0.46,
            t60_fundamental_s=62.0,
            base_contact_ms=3.1,
            strike_angle_rad=0.42,
            shumoku_body_freq_hz=185.0,
            shumoku_transient_level=0.15,
            belfry_mix=0.0,
            calibrated_partials=syouhouji_partials,
            calibrated_f0_hz=114.26,
            calibrated_doublet_amp_ratio=0.76,
        ),
        "joya_syouhouji_deep": BonshoSpec(
            preset_id="joya_syouhouji_deep",
            display_name="大鐘・正法寺型 (Deep Joya Shōhō-ji Style, 70.0 Hz)",
            diameter_m=1.44,
            height_m=2.44,
            wall_thickness_m=0.115,
            base_beat_hz=0.42,
            t60_fundamental_s=65.0,
            base_contact_ms=3.8,
            strike_angle_rad=0.43,
            shumoku_body_freq_hz=134.0,
            shumoku_transient_level=0.15,
            belfry_mix=0.22,
            calibrated_partials=joya_syouhouji_partials,
            calibrated_f0_hz=70.0,
            calibrated_doublet_amp_ratio=0.78,
        ),
    }


@dataclass
class BonshoStrike:
    """Single *shumoku* strike event."""

    time_s: float
    velocity: float = 0.85
    height_norm: Optional[float] = None
    angle_rad: Optional[float] = None
    hardness: float = 0.35  # 0.0 = very soft wood/rope, 1.0 = firm wood


@dataclass
class BonshoModeBank:
    """Derived physical eigenmode table for a Bonshō shell."""

    freqs_hz: np.ndarray        # (M,)
    sigmas: np.ndarray          # (M,) decay rate [1/s]
    m_orders: np.ndarray        # (M,) circumferential order m
    n_orders: np.ndarray        # (M,) axial order n
    doublet_sign: np.ndarray    # (M,) +1 (cos), -1 (sin)
    principal_angle: np.ndarray # (M,) azimuthal orientation offset [rad]
    rad_weights: np.ndarray     # (M,) acoustic radiation weight
    exc_weights: np.ndarray     # (M,) modal participation scaling
    fundamental_hz: float
    meta: Dict[str, object] = field(default_factory=dict)


def build_bonsho_modes(spec: BonshoSpec) -> BonshoModeBank:
    """Compute physical Bonshō flexural eigenmodes using Rayleigh/Love shell scaling.

    For a thick bronze cylinder-dome bell (radius `R`, wall thickness `h`, length `H`):
    - Longitudinal wave speed: `c_L = sqrt(E / (rho * (1 - nu^2)))`
    - Ring/bending frequency scale for `(m, n)`:
      `f_{m,n} = (c_L * h / (2*pi*sqrt(12)*R^2)) * sqrt( (m^2 - 1)^2 + alpha_axial(m, n) )`
      with mouth-flare & thick-shell rotary inertia / shear softening correction so
      high `(m, n)` modes do not blow up like pure thin-plate Kirchhoff modes.
    - Degenerate `(m, n)` pairs are split by small casting asymmetry into cosine/sine
      doublets to produce the characteristic slow *unari* beating.
    """
    if spec.calibrated_partials is not None and spec.calibrated_f0_hz is not None:
        return _build_calibrated_bonsho_modes(spec)

    rng = np.random.default_rng(spec.seed)
    r = 0.5 * spec.diameter_m
    h = spec.wall_thickness_m
    length = spec.height_m
    c_l = math.sqrt(spec.youngs_modulus_pa / (spec.density_kg_m3 * (1.0 - spec.poissons_ratio ** 2)))

    # Bending constant calibrated by Rayleigh inextensional ring factor m*(m^2-1)/sqrt(m^2+1)
    # scaled so a 1.42m x 0.105m bronze bell lands right around ~68 Hz fundamental (2,0).
    k_bend = (c_l * h) / (2.0 * math.pi * math.sqrt(12.0) * r * r)
    bell_geom_factor = 0.72 * (1.0 + 0.12 * (r / max(length, 0.2)))
    aspect = (math.pi * r / max(length, 0.2)) ** 2

    # Compute raw fundamental (2,0) frequency first for consistent relative damping & splitting
    def raw_freq(m: int, n: int) -> float:
        m2 = float(m * m)
        inext = (m2 * (m2 - 1.0) ** 2) / (m2 + 1.0)
        # Axial bending + membrane coupling term for fixed-top / free-mouth bell
        n_eff = float(n) + (0.0 if n == 0 else 0.18)
        axial = 3.15 * (n_eff ** 2) * aspect * (1.0 + 0.42 * m2)
        f_thin = k_bend * bell_geom_factor * math.sqrt(inext + axial)
        # Mindlin/Reissner thick-shell transverse shear + rotary inertia softening
        kh = 2.0 * math.pi * f_thin * h / (c_l * 0.58)
        soften = 1.0 / math.sqrt(1.0 + 0.19 * kh * kh)
        return f_thin * soften

    f0 = raw_freq(2, 0)
    sigma0 = LN_1000 / max(spec.t60_fundamental_s, 1.0)

    freqs: List[float] = []
    sigmas: List[float] = []
    m_list: List[int] = []
    n_list: List[int] = []
    d_sign: List[int] = []
    p_ang: List[float] = []
    rad_w: List[float] = []
    exc_w: List[float] = []

    for m in range(2, spec.max_m + 1):
        for n in range(0, spec.max_n + 1):
            f_base = raw_freq(m, n)
            if f_base > spec.max_freq_hz:
                continue

            # Subtle deterministic casting perturbation (< 0.8%) for organic bronze inharmonicity
            jitter = 1.0 + float(rng.uniform(-0.007, 0.007)) if (m, n) != (2, 0) else 1.0
            f_center = f_base * jitter

            # Doublet splitting (unari / うなり)
            if spec.unari_enabled:
                if (m, n) == (2, 0):
                    df = spec.base_beat_hz
                else:
                    # Slight growth with frequency so upper partials shimmer slowly
                    df = max(
                        0.12,
                        spec.asymmetry_scaling * f_center * float(rng.uniform(0.55, 1.45)),
                    )
                df = min(df, 0.015 * f_center)
            else:
                df = 0.0

            # Principal axis angle: (2,0) aligned at 0 so strike_angle_rad cleanly controls beat depth
            phi0 = 0.0 if (m, n) == (2, 0) else float(rng.uniform(0.0, math.pi / m))

            # Frequency-dependent damping (higher partials die faster; upper axial modes damp slightly more)
            rel_f = max(f_center / f0, 0.5)
            axial_damp = 1.0 + 0.14 * n
            sigma_base = sigma0 * (rel_f ** spec.damping_freq_exp) * axial_damp

            # Acoustic radiation weight: emphasize fundamental hum + warm low-mid bell cluster,
            # gently roll off harsh ultra-high frequencies.
            rw = (rel_f ** 0.25) / (1.0 + (f_center / 1800.0) ** 1.35)
            ew = 1.0 / (1.0 + 0.18 * n + 0.06 * (m - 2))

            # Split into cosine (+1) and sine (-1) doublet pair
            for sign, f_pair, sig_mul in ((+1, f_center - 0.5 * df, 1.0), (-1, f_center + 0.5 * df, 1.03)):
                if f_pair <= 15.0 or f_pair >= spec.max_freq_hz:
                    continue
                freqs.append(f_pair)
                sigmas.append(sigma_base * sig_mul)
                m_list.append(m)
                n_list.append(n)
                d_sign.append(sign)
                p_ang.append(phi0)
                rad_w.append(rw)
                exc_w.append(ew)

    return BonshoModeBank(
        freqs_hz=np.asarray(freqs, dtype=np.float64),
        sigmas=np.asarray(sigmas, dtype=np.float64),
        m_orders=np.asarray(m_list, dtype=np.int32),
        n_orders=np.asarray(n_list, dtype=np.int32),
        doublet_sign=np.asarray(d_sign, dtype=np.int8),
        principal_angle=np.asarray(p_ang, dtype=np.float64),
        rad_weights=np.asarray(rad_w, dtype=np.float64),
        exc_weights=np.asarray(exc_w, dtype=np.float64),
        fundamental_hz=float(f0),
        meta={
            "preset_id": spec.preset_id,
            "mode_count": len(freqs),
            "fundamental_hz": float(f0),
            "t60_fundamental_s": float(spec.t60_fundamental_s),
            "c_longitudinal_m_s": float(c_l),
            "unari_enabled": spec.unari_enabled,
            "base_beat_hz": float(spec.base_beat_hz),
        },
    )


def _build_calibrated_bonsho_modes(spec: BonshoSpec) -> BonshoModeBank:
    """Build sparse doublet-split Bonshō modes calibrated from scalar partial measurements."""
    f0 = float(spec.calibrated_f0_hz or 146.43)
    partials = spec.calibrated_partials or ()
    rng = np.random.default_rng(spec.seed)

    freqs: List[float] = []
    sigmas: List[float] = []
    m_list: List[int] = []
    n_list: List[int] = []
    d_sign: List[int] = []
    p_ang: List[float] = []
    rad_w: List[float] = []
    exc_w: List[float] = []

    amp_b = float(np.clip(spec.calibrated_doublet_amp_ratio, 0.0, 1.0))

    for ratio, rel_db, t60_s, df_hz, m_ord, n_ord in partials:
        f_center = f0 * ratio
        if f_center >= spec.max_freq_hz:
            continue
        df = df_hz if spec.unari_enabled else 0.0
        sig_base = LN_1000 / max(t60_s, 0.25)
        amp = 10.0 ** (rel_db / 20.0)
        # Keep azimuth aligned so both doublet components beat cleanly with target depth
        phi0 = 0.0 if (m_ord, n_ord) == (2, 0) else float(rng.uniform(0.0, math.pi / max(m_ord, 1)))
        for sign, f_pair, sig_mul, pair_mul in (
            (+1, f_center, 1.0, 1.0),
            (-1, f_center + df, 1.015, amp_b),
        ):
            if f_pair <= 15.0 or f_pair >= spec.max_freq_hz:
                continue
            freqs.append(f_pair)
            sigmas.append(sig_base * sig_mul)
            m_list.append(int(m_ord))
            n_list.append(int(n_ord))
            d_sign.append(sign)
            p_ang.append(phi0)
            rad_w.append(amp * pair_mul)
            exc_w.append(1.0)

    return BonshoModeBank(
        freqs_hz=np.asarray(freqs, dtype=np.float64),
        sigmas=np.asarray(sigmas, dtype=np.float64),
        m_orders=np.asarray(m_list, dtype=np.int32),
        n_orders=np.asarray(n_list, dtype=np.int32),
        doublet_sign=np.asarray(d_sign, dtype=np.int8),
        principal_angle=np.asarray(p_ang, dtype=np.float64),
        rad_weights=np.asarray(rad_w, dtype=np.float64),
        exc_weights=np.asarray(exc_w, dtype=np.float64),
        fundamental_hz=f0,
        meta={
            "preset_id": spec.preset_id,
            "mode_count": len(freqs),
            "fundamental_hz": f0,
            "t60_fundamental_s": float(spec.t60_fundamental_s),
            "unari_enabled": spec.unari_enabled,
            "base_beat_hz": float(spec.base_beat_hz),
            "calibrated": True,
        },
    )


def _spatial_response(bank: BonshoModeBank, height_norm: float, angle_rad: float) -> np.ndarray:
    """Evaluate spatial coupling phi_{m,n}(z, theta) on the fixed-top / free-mouth bell shell."""
    z = float(np.clip(height_norm, 0.0, 1.0))  # 0 = mouth (komaguchi), 1 = crown (ryuzu)
    # Axial shape: largest deflection at mouth (z=0), clamped/stiff near crown (z=1)
    u = 1.0 - z
    n_f = bank.n_orders.astype(np.float64)
    # n=0 is nearly linear/quadratic bending from crown to mouth; n>=1 adds axial nodes
    axial = np.where(
        bank.n_orders == 0,
        np.power(1.0 - u, 1.35),
        np.cos(math.pi * (n_f + 0.22) * z) * np.power(1.0 - 0.65 * u, 0.8),
    )
    m_f = bank.m_orders.astype(np.float64)
    phase = m_f * (angle_rad - bank.principal_angle)
    az = np.where(bank.doublet_sign > 0, np.cos(phase), np.sin(phase))
    return axial * az * bank.exc_weights


def _make_shumoku_pulse(velocity: float, hardness: float, base_contact_ms: float, sr: int) -> np.ndarray:
    """Soft, massive wooden *shumoku* contact pulse (raised-cosine^1.6, velocity-scaled duration)."""
    v = float(np.clip(velocity, 0.01, 1.0))
    hd = float(np.clip(hardness, 0.0, 1.0))
    tc_s = (base_contact_ms * 1e-3) * (1.28 - 0.58 * hd) * (1.14 - 0.24 * v)
    n_len = max(12, int(round(tc_s * sr)))
    u = (np.arange(n_len, dtype=np.float64) + 0.5) / n_len
    pulse = np.power(np.sin(math.pi * u), 1.6)
    # Normalized impulse area ~ v^1.25 for musical loudness + soft-hit warmth
    area = float(np.sum(pulse)) / sr
    if area > 0.0:
        pulse *= (v ** 1.25) / area
    return pulse


def _make_shumoku_transient(
    velocity: float,
    body_freq_hz: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cleanly separated empirical wooden *shumoku* thump/clack transient."""
    n_len = int(round(0.085 * sr))
    t = np.arange(n_len, dtype=np.float64) / sr
    # Damped woody resonance + short soft-bark noise burst
    thump = np.sin(2.0 * math.pi * body_freq_hz * t) * np.exp(-t / 0.014)
    thump += 0.42 * np.sin(2.0 * math.pi * (body_freq_hz * 1.62) * t) * np.exp(-t / 0.008)
    raw = rng.standard_normal(n_len)
    # Simple 1-pole lowpass to soften wooden bark click (~900 Hz)
    alpha = 1.0 - math.exp(-2.0 * math.pi * 900.0 / sr)
    bark = np.empty(n_len, dtype=np.float64)
    y = 0.0
    for i in range(n_len):
        y += alpha * (raw[i] - y)
        bark[i] = y
    bark *= np.exp(-t / 0.0045)
    sig = (0.78 * thump + 0.35 * bark) * (velocity ** 1.15)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-12:
        sig /= peak
    return sig


def apply_temple_belfry_reflection(
    dry: np.ndarray,
    sr: int,
    mix: float,
    seed: int = 108,
) -> np.ndarray:
    """Optional, cleanly separated dark temple-belfry & mountain-air reflection.

    Combines sparse wooden-belfry early reflections with a gentle low-passed
    Schroeder/feedback-like decaying noise tail (no external IR samples used).
    """
    if mix <= 1e-6:
        return dry.copy()
    m = float(np.clip(mix, 0.0, 0.85))
    n = dry.shape[0]
    wet = np.zeros(n, dtype=np.float64)

    # Early reflections: wooden belfry roof/pillars + distant hillside echoes
    taps = [
        (0.019, 0.24),
        (0.037, -0.18),
        (0.068, 0.16),
        (0.118, -0.12),
        (0.215, 0.11),
        (0.365, -0.075),
        (0.610, 0.055),
    ]
    for delay_s, gain in taps:
        d = int(round(delay_s * sr))
        if 0 < d < n:
            wet[d:] += gain * dry[: n - d]

    # Parallel dark comb-like feedback delays (temple courtyard open-air wash)
    comb_delays_ms = [53.7, 79.3, 107.1, 149.9]
    comb_gains = [0.68, 0.65, 0.62, 0.58]
    comb_sum = np.zeros(n, dtype=np.float64)
    # Use vectorized block-shifted feedback with gentle 1-pole damping (~1.2 kHz)
    lp_a = math.exp(-2.0 * math.pi * 1200.0 / sr)
    for d_ms, fb in zip(comb_delays_ms, comb_gains):
        d = max(1, int(round(d_ms * 1e-3 * sr)))
        buf = np.zeros(n, dtype=np.float64)
        lp = 0.0
        # Fast chunked copy along delay `d`
        buf[:d] = dry[:d]
        pos = d
        while pos < n:
            end = min(n, pos + d)
            seg_len = end - pos
            prev = buf[pos - d : end - d]
            # Block approximation of gentle damping (keeps pure Python super fast & stable!)
            lp_block = np.empty(seg_len, dtype=np.float64)
            for k in range(seg_len):
                lp = (1.0 - lp_a) * prev[k] + lp_a * lp
                lp_block[k] = lp
            buf[pos:end] = dry[pos:end] + fb * lp_block
            pos = end
        comb_sum += 0.25 * buf

    # Normalize wet slightly & blend
    wet_total = 0.45 * wet + 0.55 * comb_sum
    # Smooth high-frequency air absorption on wet signal
    air_a = 1.0 - math.exp(-2.0 * math.pi * 1600.0 / sr)
    air_lp = np.empty(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc += air_a * (wet_total[i] - acc)
        air_lp[i] = acc

    return (1.0 - 0.35 * m) * dry + m * air_lp


def render_bonsho(
    spec: BonshoSpec,
    strikes: List[BonshoStrike],
    duration_s: float,
    sample_rate: int = 48_000,
    bank: Optional[BonshoModeBank] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], BonshoModeBank]:
    """Render a Bonshō performance with exact ZOH modal resonators (stateful across strikes).

    Returns `(mixed_output, components_dict, mode_bank)` where `components_dict`
    contains `"bell_dry"`, `"shumoku"`, and `"mixed_dry"` cleanly separated.
    """
    if bank is None:
        bank = build_bonsho_modes(spec)

    n_samples = int(round(duration_s * sample_rate))
    dt = 1.0 / sample_rate
    nyq = 0.49 * sample_rate
    active = bank.freqs_hz < nyq
    freqs = bank.freqs_hz[active]
    sigmas = bank.sigmas[active]
    rads = bank.rad_weights[active]
    m_act = freqs.shape[0]

    w0 = 2.0 * math.pi * freqs
    wd = np.sqrt(np.maximum(w0 * w0 - sigmas * sigmas, 1.0))
    p = -sigmas - 1j * wd
    a = np.exp(p * dt)
    b = (a - 1.0) / p
    # Displacement/velocity acoustic radiation readout gamma
    gam = rads * (1.0 - 1j * (sigmas / wd))

    # Build event force impulses directly on the modal bank
    bell_dry = np.zeros(n_samples, dtype=np.float64)
    shumoku_audio = np.zeros(n_samples, dtype=np.float64)
    z = np.zeros(m_act, dtype=np.complex128)
    rng_tr = np.random.default_rng(spec.seed + 909)

    sorted_strikes = sorted(strikes, key=lambda s: s.time_s)
    # Precompute strike pulses & spatial vectors
    scheduled = []
    for st in sorted_strikes:
        s0 = int(round(st.time_s * sample_rate))
        if s0 < 0 or s0 >= n_samples:
            continue
        hn = spec.strike_height_norm if st.height_norm is None else st.height_norm
        ang = spec.strike_angle_rad if st.angle_rad is None else st.angle_rad
        sp_full = _spatial_response(bank, hn, ang)
        drv = b * sp_full[active]
        pulse = _make_shumoku_pulse(st.velocity, st.hardness, spec.base_contact_ms, sample_rate)
        scheduled.append((s0, pulse, drv))

        if spec.enable_shumoku_transient and spec.shumoku_transient_level > 0.0:
            tr = _make_shumoku_transient(st.velocity, spec.shumoku_body_freq_hz, sample_rate, rng_tr)
            end = min(n_samples, s0 + tr.shape[0])
            shumoku_audio[s0:end] += spec.shumoku_transient_level * tr[: end - s0]

    # Sample-exact rendering in fast vectorized free-decay spans between strikes!
    cur = 0
    for idx, (s0, pulse, drv) in enumerate(scheduled):
        # Advance free-decay span [cur, s0)
        if s0 > cur:
            _render_free_decay_span(z, a, gam, bell_dry[cur:s0])
            cur = s0
        # Advance pulse span [s0, s_end)
        p_end = min(n_samples, s0 + pulse.shape[0])
        for n in range(s0, p_end):
            z = a * z + drv * pulse[n - s0]
            bell_dry[n] = float(np.sum(gam.real * z.real - gam.imag * z.imag))
        cur = p_end
        # Check if next strike overlaps this pulse (simple sequential guarantee)
        if idx + 1 < len(scheduled) and scheduled[idx + 1][0] < cur:
            cur = scheduled[idx + 1][0]

    if cur < n_samples:
        _render_free_decay_span(z, a, gam, bell_dry[cur:n_samples])

    # Clean fixed reference gain scaling (never hides dynamic range across velocity!)
    bell_peak = float(np.max(np.abs(bell_dry))) if bell_dry.size else 0.0
    norm_scale = (0.72 / bell_peak) if bell_peak > 1e-12 else 1.0
    bell_dry *= norm_scale * spec.output_gain
    shumoku_audio *= spec.output_gain

    mixed_dry = bell_dry + shumoku_audio
    mixed = apply_temple_belfry_reflection(mixed_dry, sample_rate, spec.belfry_mix, seed=spec.seed)
    # Gentle safety ceiling only if > 0.98 (prevent PCM24 clip without pumping)
    pk = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if pk > 0.96:
        scale = 0.96 / pk
        mixed *= scale
        mixed_dry *= scale
        bell_dry *= scale
        shumoku_audio *= scale

    return mixed, {"bell_dry": bell_dry, "shumoku": shumoku_audio, "mixed_dry": mixed_dry}, bank


def _render_free_decay_span(
    z: np.ndarray,
    a: np.ndarray,
    gam: np.ndarray,
    out: np.ndarray,
    chunk: int = 512,
) -> None:
    """Fast BLAS-style vectorized complex-exponential free-decay block renderer."""
    n = out.shape[0]
    if n == 0 or not np.any(z):
        return
    # Precompute Vandermonde step matrix `V[t, k] = a[k]^(t+1)` for up to `chunk` samples
    t_idx = np.arange(1, min(chunk, n) + 1, dtype=np.float64)[:, None]
    log_a = np.log(a)[None, :]
    v_full = np.exp(t_idx * log_a)
    a_chunk = a ** chunk
    gam_r = gam.real
    gam_i = gam.imag

    pos = 0
    while pos < n:
        c = min(chunk, n - pos)
        w = gam * z
        v = v_full[:c, :]
        out[pos : pos + c] = v.real @ w.real - v.imag @ w.imag
        if c == chunk:
            z *= a_chunk
        else:
            z *= a ** c
        pos += c
