"""Stateful second-order modal resonator bank for CY1.

Each mode k obeys the damped harmonic oscillator ODE:
    q_k''(t) + 2 * sigma_k * q_k'(t) + omega_{0,k}^2 * q_k(t) = u_k(t)

Using the exact complex state transformation:
    z_k(t) = q_k'(t) + (sigma_k - j * omega_{d,k}) * q_k(t),
the system becomes a first-order complex ODE:
    z_k'(t) = p_k * z_k(t) + u_k(t),   p_k = -sigma_k - j * omega_{d,k},
whose exact zero-order-hold (ZOH) discretization is unconditionally stable:
    z_k[n+1] = a_k * z_k[n] + b_k * u_k[n],
    a_k = exp(p_k * dt),   b_k = (a_k - 1) / p_k.

Acoustic output is the radiation-weighted modal velocity:
    y[n] = sum_k Re(gamma_k * z_k[n]),   gamma_k = R_k * (1 - j * sigma_k / omega_{d,k}) * exp(j * theta_{0,k}).

Between strike contact intervals (where external force u_k[n] = 0), free decay
is mathematically exact and accelerated via precomputed BLAS block matrices while
preserving full complex state continuity across arbitrarily overlapping re-strikes.
"""

from __future__ import annotations

import math

import numpy as np

from .modes import ModalBank
from .strike import StrikeEvent, generate_strike_force


class ModalResonatorBank:
    """Stateful bank of second-order modal resonators."""

    def __init__(
        self,
        modes: ModalBank,
        sample_rate: int,
        block_size: int = 512,
    ) -> None:
        self.modes = modes
        self.sample_rate = int(sample_rate)
        self.dt = 1.0 / self.sample_rate
        self.block_size = int(block_size)

        omega_0 = 2.0 * math.pi * modes.frequencies_hz
        sigma = modes.decay_rates
        if np.any(sigma >= omega_0):
            raise ValueError("All modes must be strictly underdamped (sigma < omega_0).")
        if np.any(modes.frequencies_hz >= 0.5 * self.sample_rate):
            raise ValueError("All mode frequencies must be strictly below Nyquist.")

        self.omega_d = np.sqrt(omega_0 * omega_0 - sigma * sigma)
        self.poles = -sigma - 1j * self.omega_d
        self.a = np.exp(self.poles * self.dt)  # |a| < 1 strictly
        self.b = (self.a - 1.0) / self.poles

        # Output weight converting complex state z_k to radiation-weighted modal velocity
        # Re( (1 - j*sigma/omega_d) * z ) = Re(z) + (sigma/omega_d)*Im(z) = q_dot
        self.gamma = (
            modes.radiation_weights
            * (1.0 - 1j * (sigma / self.omega_d))
            * np.exp(1j * modes.initial_phases)
        )

        # Complex resonator state (preserved across calls / strikes)
        self.state = np.zeros(modes.num_modes, dtype=np.complex128)

        # Precompute exact zero-input block projection matrices for fast free decay:
        # y[m] = Re(sum_k gamma_k * z_k * a_k^m) = z_re @ C[:, m] - z_im @ S[:, m]
        # Note: y[n] is evaluated at state z[n] BEFORE advancing to z[n+1], matching
        # the sample-by-sample convention below.
        m_idx = np.arange(self.block_size, dtype=np.float64)[None, :]  # (1, B)
        # Use exp(poles * dt * m) directly for minimal accumulated rounding error
        a_pows = np.exp(self.poles[:, None] * (self.dt * m_idx))  # (M, B)
        proj = self.gamma[:, None] * a_pows
        self._C = np.ascontiguousarray(proj.real, dtype=np.float64)
        self._S = np.ascontiguousarray(proj.imag, dtype=np.float64)
        self._a_block = np.exp(self.poles * (self.dt * self.block_size))

    def reset(self) -> None:
        """Reset all modal resonator states to rest (zero displacement & velocity)."""
        self.state.fill(0.0j)

    def modal_velocities(self) -> np.ndarray:
        """Return current modal velocities q_k'(t) from internal complex state."""
        return self.state.real + (self.modes.decay_rates / self.omega_d) * self.state.imag

    def modal_displacements(self) -> np.ndarray:
        """Return current modal displacements q_k(t) from internal complex state."""
        return -self.state.imag / self.omega_d

    def modal_energies(self) -> np.ndarray:
        """Return instantaneous mechanical energy proxy 0.5*(v^2 + omega_0^2*q^2) per mode."""
        v = self.modal_velocities()
        q = self.modal_displacements()
        omega_0 = 2.0 * math.pi * self.modes.frequencies_hz
        return 0.5 * (v * v + (omega_0 * q) ** 2)

    def process_free_decay(self, num_samples: int) -> np.ndarray:
        """Advance resonator state with zero external force for num_samples (exact)."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float64)

        out = np.empty(num_samples, dtype=np.float64)
        # Fast path when completely at rest (exact zero output on zero input)
        if not np.any(self.state):
            out.fill(0.0)
            return out

        B = self.block_size
        pos = 0
        z = self.state
        while pos + B <= num_samples:
            out[pos : pos + B] = z.real @ self._C - z.imag @ self._S
            z = z * self._a_block
            pos += B

        rem = num_samples - pos
        if rem > 0:
            out[pos:] = z.real @ self._C[:, :rem] - z.imag @ self._S[:, :rem]
            z = z * np.exp(self.poles * (self.dt * rem))

        self.state = z
        return out

    def process_force_sample_by_sample(
        self,
        force_samples: np.ndarray,
        modal_drive: np.ndarray,
    ) -> np.ndarray:
        """Exact sample-by-sample second-order resonator integration for external force.

        Parameters
        ----------
        force_samples : (N,) scalar force waveform F[n]
        modal_drive : (M,) spatial excitation factor phi_k(r_s, theta_s) * excitation_gain_k
        """
        n_samples = int(force_samples.shape[0])
        out = np.empty(n_samples, dtype=np.float64)
        z = self.state
        a = self.a
        b_drive = self.b * modal_drive
        gamma_re = self.gamma.real
        gamma_im = self.gamma.imag

        for n in range(n_samples):
            # Advance with current sample's ZOH input, then read velocity output
            f_n = float(force_samples[n])
            if f_n != 0.0:
                z = a * z + b_drive * f_n
            else:
                z = a * z
            out[n] = float(np.dot(gamma_re, z.real) - np.dot(gamma_im, z.imag))

        self.state = z
        return out

    def process_events(
        self,
        events: list[StrikeEvent],
        num_samples: int,
        contact_time_ms_base: float = 0.18,
        exact_naive: bool = False,
    ) -> np.ndarray:
        """Render a sequence of strike events into the stateful resonator bank.

        Handles arbitrary re-strikes while already vibrating, including overlapping
        contact pulses from rapid successive strikes.

        Note on sample alignment:
        For consistency between active contact segments and free-decay segments:
        At each sample n, we advance z[n] -> z[n+1] using force u[n], then output y[n] = Re(gamma * z[n+1]).
        During a free-decay segment starting after sample n_prev (where state is z_start = z[n_prev+1]),
        the first output sample y[n_prev+1] corresponds to z[n_prev+2] = a * z_start, so we advance
        by one step `self.state *= self.a` before evaluating the `a^m` block matrix and unwind cleanly!
        """
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float64)

        # Build list of active contact windows: (start_idx, end_idx, pulse_array, b_drive_vector)
        active_pulses: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for ev in events:
            if ev.velocity <= 0.0:
                continue
            start = int(round(ev.time_s * self.sample_rate))
            if start >= num_samples:
                continue
            pulse = generate_strike_force(
                ev,
                sample_rate=self.sample_rate,
                contact_time_ms_base=contact_time_ms_base,
            )
            if pulse.shape[0] == 0:
                continue
            end = min(start + pulse.shape[0], num_samples)
            pulse = pulse[: end - start]
            spatial = self.modes.spatial_response(ev.radius_norm, ev.angle_rad)
            modal_drive = spatial * self.modes.excitation_gains
            b_drive = self.b * modal_drive
            active_pulses.append((start, end, pulse, b_drive))

        if exact_naive:
            return self._render_exact_naive(active_pulses, num_samples)

        if not active_pulses:
            return self._process_free_decay_aligned(num_samples)

        # Merge overlapping contact intervals into disjoint [s, e) spans
        intervals = sorted((s, e) for s, e, _, _ in active_pulses)
        merged: list[tuple[int, int]] = []
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))

        out = np.empty(num_samples, dtype=np.float64)
        cursor = 0
        a = self.a
        gamma_re = self.gamma.real
        gamma_im = self.gamma.imag

        for seg_s, seg_e in merged:
            # 1. Free decay gap before this contact window
            if seg_s > cursor:
                out[cursor:seg_s] = self._process_free_decay_aligned(seg_s - cursor)
                cursor = seg_s

            # 2. Exact sample-by-sample integration over the active contact window
            seg_pulses = [
                (ps, pe, p, bd)
                for ps, pe, p, bd in active_pulses
                if ps < seg_e and pe > seg_s
            ]
            z = self.state
            for n in range(seg_s, seg_e):
                z = a * z
                for ps, pe, p, bd in seg_pulses:
                    if ps <= n < pe:
                        z = z + bd * float(p[n - ps])
                out[n] = float(np.dot(gamma_re, z.real) - np.dot(gamma_im, z.imag))
            self.state = z
            cursor = seg_e

        # 3. Final free decay tail after the last contact window
        if cursor < num_samples:
            out[cursor:num_samples] = self._process_free_decay_aligned(
                num_samples - cursor
            )

        return out

    def _process_free_decay_aligned(self, num_samples: int) -> np.ndarray:
        """Advance state by 1 step before reading so sample timing matches z[n+1] output convention."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float64)
        if not np.any(self.state):
            return np.zeros(num_samples, dtype=np.float64)
        # First output sample of this free-decay segment is at z_next = a * z_prev.
        # After outputting num_samples (indices 0 .. num_samples-1 of z_next * a^m),
        # the final state should be z_prev * a^num_samples = z_next * a^(num_samples - 1).
        # Let's compute directly without overshooting state by 1 step!
        z_first = self.state * self.a
        out = np.empty(num_samples, dtype=np.float64)
        B = self.block_size
        pos = 0
        z = z_first
        while pos + B <= num_samples:
            out[pos : pos + B] = z.real @ self._C - z.imag @ self._S
            pos += B
            if pos < num_samples:
                z = z * self._a_block

        rem = num_samples - pos
        if rem > 0:
            out[pos:] = z.real @ self._C[:, :rem] - z.imag @ self._S[:, :rem]

        # Exact state after `num_samples` zero-input steps from original self.state
        self.state = self.state * np.exp(self.poles * (self.dt * num_samples))
        return out

    def _render_exact_naive(
        self,
        active_pulses: list[tuple[int, int, np.ndarray, np.ndarray]],
        num_samples: int,
    ) -> np.ndarray:
        """Reference sample-by-sample implementation for numerical verification."""
        out = np.empty(num_samples, dtype=np.float64)
        z = self.state
        a = self.a
        gamma_re = self.gamma.real
        gamma_im = self.gamma.imag
        for n in range(num_samples):
            z = a * z
            for ps, pe, p, bd in active_pulses:
                if ps <= n < pe:
                    z = z + bd * float(p[n - ps])
            out[n] = float(np.dot(gamma_re, z.real) - np.dot(gamma_im, z.imag))
        self.state = z
        return out
