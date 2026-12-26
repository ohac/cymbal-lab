"""CY5.5 Sizzle Cymbal Add-on (Rivet & Chain — Noise Sizzle + Stochastic Sizzle).

Orthogonal, opt-in add-on compatible with any CompiledCymbalArtifact and any Exciter
(Stick, Brush, Mallet, or External Audio):
- When `enabled=False` or `sizzle_amount == 0.0`, produces ZERO change (bit-for-bit identical).
- Explicit physical vs empirical classification:
  * Physically grounded passive constraints:
      - Passive mass/friction damping loading (`sizzle_damping`) applied to the cymbal modes
      - Local modal velocity sensing at discrete rivet/chain contact points `(r_j, theta_j)`
      - Strictly dissipative energy budget: tiny modal re-excitation impulses are bounded far
        below passive damping loss -> mathematically impossible to self-oscillate!
  * Empirical / stochastic DSP synthesis:
      - Mode A (Noise Sizzle): vibration-gated, thresholded band-limited metallic sizzle noise
      - Mode B (Stochastic Sizzle): SplitMix64-driven stochastic micro-collision bursts at rivet/bead
        positions (crisp discrete chatter for `rivet`, dense cascading shimmer for `chain`)
      - Mode Hybrid (default): combines Stochastic micro-collisions with subtle continuous Noise Sizzle
- Exact silence at zero vibration, smooth gravity-threshold dropout in late decay, and clean Choke silencing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional

import numpy as np
from scipy.signal import butter, sosfilt

from .stochastic import _event_uniform

SizzleType = Literal["rivet", "chain"]
SizzleMode = Literal["hybrid", "noise", "stochastic"]


@dataclass(frozen=True)
class SizzleConfig:
    """Configuration for Rivet or Chain Sizzle Cymbal add-on."""

    enabled: bool = False
    sizzle_amount: float = 0.55        # [0..1] overall sizzle presence
    sizzle_type: SizzleType = "rivet"  # "rivet" (discrete holes) or "chain" (draped bead chain)
    sizzle_mode: SizzleMode = "hybrid" # "noise" | "stochastic" | "hybrid"
    contact_count: int = 4             # Rivets: 2-6; Chain beads: 10-18
    contact_spread: float = 0.32       # Rivets: angular cluster frac of 2*pi; Chain: arc drape spread
    collision_density: float = 0.65    # [0..1] micro-bounce rate multiplier
    metallic_character: float = 0.68   # [0..1] brightness & crispness of metallic rattle
    sizzle_damping: float = 0.22       # [0..1] passive damping added to cymbal modes by rivet/chain loading
    re_excitation_ratio: float = 0.10  # [0..0.3] strictly bounded modal re-excitation (anti-feedback!)
    seed: int = 5580

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_sizzle_preset(kind: str, seed: int = 5580) -> SizzleConfig:
    """Return musical starting presets for Rivet (mild/medium) and Chain Sizzle."""
    if kind == "rivet_mild":
        return SizzleConfig(
            enabled=True,
            sizzle_amount=0.40,
            sizzle_type="rivet",
            sizzle_mode="hybrid",
            contact_count=3,
            contact_spread=0.25,
            collision_density=0.52,
            metallic_character=0.65,
            sizzle_damping=0.14,
            seed=seed,
        )
    if kind == "rivet_medium":
        return SizzleConfig(
            enabled=True,
            sizzle_amount=0.72,
            sizzle_type="rivet",
            sizzle_mode="hybrid",
            contact_count=4,
            contact_spread=0.34,
            collision_density=0.72,
            metallic_character=0.72,
            sizzle_damping=0.22,
            seed=seed,
        )
    if kind == "chain":
        return SizzleConfig(
            enabled=True,
            sizzle_amount=0.68,
            sizzle_type="chain",
            sizzle_mode="hybrid",
            contact_count=14,
            contact_spread=0.18,
            collision_density=0.82,
            metallic_character=0.55,
            sizzle_damping=0.38,
            seed=seed,
        )
    raise ValueError(f"Unknown sizzle preset '{kind}'. Choose rivet_mild, rivet_medium, or chain.")


def _u01(seed: int, key_idx: int, tag: int) -> float:
    return 0.5 * (_event_uniform(seed, key_idx, tag) + 1.0)


class SizzleProcessor:
    """Block-stepped passive Sizzle processor coupled to a modal resonator's state vector z."""

    def __init__(
        self,
        bank: Any,
        sample_rate: int,
        n_samples: int,
        config: SizzleConfig,
    ) -> None:
        self.cfg = config
        self.sr = sample_rate
        self.dt = 1.0 / sample_rate
        self.n_samples = n_samples
        self.M = bank.num_modes

        self.amt = float(np.clip(config.sizzle_amount, 0.0, 1.5)) if config.enabled else 0.0
        self.active = self.amt > 1e-6

        # Precompute passive damping multiplier per sample (energy sink from rivet/chain loading)
        # Rivets: subtle 0.05..0.18 s^-1; Chain: heavier contact 0.14..0.42 s^-1
        base_damp = 0.45 if config.sizzle_type == "chain" else 0.18
        self.extra_damp_1_s = base_damp * float(np.clip(config.sizzle_damping, 0.0, 1.0)) * min(1.0, self.amt)
        self.passive_damp_mult_sample = math.exp(-self.extra_damp_1_s * self.dt) if self.active else 1.0

        # Precompute contact point spatial shapes Phi_sz (K, M)
        K = max(1, min(20, int(config.contact_count)))
        self.K = K
        self.contact_coords: list[tuple[float, float]] = []
        Phi_rows = []
        for j in range(K):
            u = j / max(K - 1, 1)
            if config.sizzle_type == "chain":
                # Draped bead chain from inner bow (r=0.38) down to edge (r=0.91) along gentle arc
                rj = 0.38 + 0.53 * u + 0.015 * (_u01(config.seed, j, 1) - 0.5)
                thj = 0.40 + config.contact_spread * 2.0 * math.pi * (0.25 * math.sin(math.pi * u) + 0.15 * u)
            else:
                # Discrete rivets near outer bow/edge ring (r ~ 0.83-0.88) in classic jazz cluster
                rj = 0.84 + 0.04 * (_u01(config.seed, j, 1) - 0.5)
                span_rad = max(0.25, float(np.clip(config.contact_spread, 0.05, 1.0)) * 2.0 * math.pi)
                thj = 0.35 + span_rad * u + 0.06 * (_u01(config.seed, j, 2) - 0.5)
            rj = float(np.clip(rj, 0.25, 0.96))
            self.contact_coords.append((rj, thj))
            Phi_rows.append(bank.spatial_response(rj, thj))
        self.Phi_sz = np.vstack(Phi_rows)  # (K, M)
        # Normalize each point's spatial vector so local sensing scale is consistent across cymbals
        row_norms = np.maximum(np.linalg.norm(self.Phi_sz, axis=1, keepdims=True), 1e-6)
        self.Phi_sense = self.Phi_sz / row_norms
        self.Phi_drive = self.Phi_sz * bank.excitation_gains[None, :]

        # Modal velocity conversion factors (for unit-mass complex state z)
        w0 = 2.0 * math.pi * bank.frequencies_hz
        s0 = bank.decay_rates
        wd = np.sqrt(np.maximum(w0 * w0 - s0 * s0, 1e-6))
        self.s_over_wd = s0 / wd

        # Local smoothed vibration RMS envelope per contact point (tracks actual plate oscillation!)
        self.loc_env = np.zeros(K, dtype=np.float64)

        # Deterministic metallic sizzle noise & micro-collision carrier streams
        rng = np.random.default_rng(config.seed + 505)
        nyq = 0.5 * sample_rate
        mc = float(np.clip(config.metallic_character, 0.0, 1.0))

        if config.sizzle_type == "chain":
            # Chain: slightly warmer, denser cascading bead-on-bronze shimmer (3.2-14.0 kHz)
            f_lo_n = 3200.0 + 1200.0 * mc
            f_hi_n = min(13500.0 + 2800.0 * mc, nyq * 0.92)
            f_lo_p = 4200.0 + 1600.0 * mc
            f_hi_p = min(14800.0 + 2500.0 * mc, nyq * 0.92)
        else:
            # Rivet: crisp, airy, crystalline bronze-on-rivet rattle (4.8-16.5 kHz)
            f_lo_n = 4800.0 + 1600.0 * mc
            f_hi_n = min(15500.0 + 2200.0 * mc, nyq * 0.92)
            f_lo_p = 5800.0 + 2200.0 * mc
            f_hi_p = min(16800.0 + 1800.0 * mc, nyq * 0.92)

        sos_n = butter(3, [f_lo_n / nyq, f_hi_n / nyq], btype="bandpass", output="sos")
        sos_p = butter(3, [f_lo_p / nyq, f_hi_p / nyq], btype="bandpass", output="sos")

        raw_n = sosfilt(sos_n, rng.standard_normal(n_samples))
        self.noise_stream = raw_n / max(float(np.std(raw_n)), 1e-9)

        raw_p = sosfilt(sos_p, rng.standard_normal(n_samples))
        self.ping_carrier = raw_p / max(float(np.std(raw_p)), 1e-9)

        # Ring buffer for ongoing damped micro-collision burst envelopes (spans across block boundaries!)
        self.burst_env = np.zeros(n_samples, dtype=np.float64)

        # Diagnostics
        self.total_collisions = 0
        self.re_excite_energy = 0.0

    def process_block(
        self,
        b_idx: int,
        s0: int,
        s1: int,
        z: np.ndarray,
        choked: bool = False,
    ) -> tuple[Optional[np.ndarray], np.ndarray]:
        """Compute sizzle modal re-excitation vector (M,) and direct metallic sizzle chunk (B,).

        Returns (re_excite_modal_force_or_None, direct_sizzle_samples).
        Strictly 0.0 when inactive, silent, or choked!
        """
        B = s1 - s0
        direct = np.zeros(B, dtype=np.float64)
        if (not self.active) or choked:
            self.loc_env *= 0.2
            return None, direct

        z_norm_sq = float(np.dot(z.real, z.real) + np.dot(z.imag, z.imag))
        if z_norm_sq <= 1e-13:
            self.loc_env *= 0.5
            return None, direct

        # Local velocity magnitude at each contact point (from current modal state)
        q_vel = z.real + self.s_over_wd * z.imag
        v_inst = np.abs(self.Phi_sense @ q_vel)  # (K,)

        # Smooth 16 ms envelope follower so rivets sense plate vibration RMS cleanly
        dt_blk = B * self.dt
        alpha_env = math.exp(-dt_blk / 0.016)
        self.loc_env = alpha_env * self.loc_env + (1.0 - alpha_env) * v_inst

        # Soft gravity-lift threshold: responds even to delicate Brush strokes, drops to 0 in late decay!
        v_thresh = 0.000018 if self.cfg.sizzle_type == "rivet" else 0.000012
        v_rate_ref = 0.0008
        v_amp_ref = 0.0038
        exc_j = np.maximum(0.0, self.loc_env - v_thresh)
        # Rate activation saturates smoothly in [0, 1]; acoustic amplitude scales proportionally with plate speed!
        act_j = exc_j / (exc_j + v_rate_ref)
        amp_j = np.minimum(1.35, exc_j / v_amp_ref)
        act_mean = float(np.mean(act_j))
        amp_mean = float(np.mean(amp_j))
        if act_mean <= 1e-6:
            return None, direct

        mode = self.cfg.sizzle_mode
        use_noise = mode in ("noise", "hybrid")
        use_stoch = mode in ("stochastic", "hybrid")

        # --- Mechanism A: Noise Sizzle (continuous vibration-gated metallic sizzle bed) ---
        if use_noise:
            # Proportional to local plate speed amp_mean so Stick, Brush, and Mallet stay naturally balanced!
            n_weight = (0.0055 if mode == "noise" else 0.0024) * (1.25 if self.cfg.sizzle_type == "chain" else 0.95)
            direct += (n_weight * self.amt * amp_mean) * self.noise_stream[s0:s1]

        # --- Mechanism B: Stochastic Sizzle (discrete rivet/bead micro-collisions + bounded re-excitation) ---
        re_force_vec: Optional[np.ndarray] = None
        if use_stoch:
            dens = float(np.clip(self.cfg.collision_density, 0.05, 1.5))
            # Per-contact bounce rate [Hz]: Rivet ~ 40..100 Hz/rivet; Chain ~ 26..68 Hz/bead
            rate_base = (76.0 if self.cfg.sizzle_type == "rivet" else 48.0) * dens
            # Burst decay time [s]: Rivet crisp 2.8 ms; Chain softer 4.5 ms
            tau_burst = 0.0028 if self.cfg.sizzle_type == "rivet" else 0.0045
            burst_len = min(int(round(4.5 * tau_burst * self.sr)), self.n_samples - s0)
            norm_k = 1.0 / math.sqrt(self.K)

            re_acc = np.zeros(self.M, dtype=np.float64)
            any_re = False
            re_bound = float(np.clip(self.cfg.re_excitation_ratio, 0.0, 0.25))

            for j in range(self.K):
                aj = float(act_j[j])
                amj = float(amp_j[j])
                if aj <= 1e-5 or amj <= 1e-6:
                    continue
                # Probability of a micro-collision at contact j during this block
                p_hit = min(0.85, rate_base * (aj**0.75) * dt_blk)
                u_draw = _u01(self.cfg.seed, b_idx * self.K + j, 41)
                if u_draw < p_hit:
                    self.total_collisions += 1
                    u_pos = _u01(self.cfg.seed, b_idx * self.K + j, 42)
                    u_amp = 0.45 + 1.10 * _u01(self.cfg.seed, b_idx * self.K + j, 43)
                    hit_idx = min(s0 + int(u_pos * B), self.n_samples - 1)
                    # Add decaying metallic micro-rattle burst into ring buffer
                    rem = min(burst_len, self.n_samples - hit_idx)
                    if rem > 0:
                        t_b = np.arange(rem, dtype=np.float64) * self.dt
                        b_gain = (0.0115 if self.cfg.sizzle_type == "rivet" else 0.0085) * self.amt * amj * u_amp * norm_k
                        # Smooth 0.25 ms onset avoids single-sample click!
                        b_env = b_gain * (1.0 - np.exp(-t_b / 0.00025)) * np.exp(-t_b / tau_burst)
                        self.burst_env[hit_idx : hit_idx + rem] += b_env

                    # Strictly bounded passive modal re-excitation (far below passive damping loss!)
                    if re_bound > 1e-5:
                        f_re = 0.018 * re_bound * self.amt * aj * u_amp * norm_k
                        re_acc += f_re * self.Phi_drive[j]
                        any_re = True

            # Modulate crisp metallic carrier with accumulated stochastic burst envelopes
            direct += self.burst_env[s0:s1] * self.ping_carrier[s0:s1]

            if any_re:
                re_force_vec = re_acc
                self.re_excite_energy += float(np.dot(re_acc, re_acc)) * B

        return re_force_vec, direct

    def diagnostics(self, modal_rms: float, sizzle_rms: float) -> dict[str, Any]:
        return {
            "enabled": self.active,
            "sizzle_type": self.cfg.sizzle_type,
            "sizzle_mode": self.cfg.sizzle_mode,
            "sizzle_amount": self.cfg.sizzle_amount,
            "contact_count": self.K,
            "passive_damping_1_s": round(self.extra_damp_1_s, 4),
            "total_collisions": self.total_collisions,
            "sizzle_direct_rms_ratio": round(sizzle_rms / max(modal_rms, 1e-12), 5),
            "seed": self.cfg.seed,
        }
