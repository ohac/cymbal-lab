"""Physically derived sparse conservative nonlinear modal dynamics for CY3.

Formulation:
- Projects the displacement-based von Karman + Sanders-Koiter curved-shell membrane
  strain energy onto a selected subset of N_nl axisymmetric shell eigenmodes:
      U_mem(q) = 1/2 * integral_S (eps_lin(q) + eps_nl(q))^T D_m (eps_lin(q) + eps_nl(q)) dS
               = U_2_lin(q) + V_3(q) + V_4(q)
  where:
    * V_3(q) = sum_{m=1}^R l_m(q) * s_m(q)  -> curved-shell quadratic force (vanishes on flat plates!)
    * V_4(q) = 1/2 * sum_{m=1}^R s_m(q)^2   -> strictly non-negative von Karman cubic force (hardening + energy cascade!)
  using analytical circumferential Fourier selection rules (n_i +/- n_j = +/- m_theta)
  and compact SVD rank-R factorization (O(R * N_nl^2) per step, avoiding dense O(N_nl^4) tensors).

- Integrates the coupled nonlinear modal system with the unconditionally stable,
  exactly discrete-energy-conserving Scalar Auxiliary Variable (SAV) scheme with
  closed-form Sherman-Morrison rank-1 update (no Newton iterations, no artificial clipping!).
  Reference: Shen, Xu & Yang (JCP 2018); Bilbao, Ducceschi & Zama (JCP 2023).

Explicit physical approximation note:
  Evaluating eps_nl directly from linear bending-mode slopes (displacement-based kinematic
  von Karman approximation) without Airy-stress static condensation constrains in-plane
  edge relaxation and tends to overestimate membrane stiffness. An explicit dimensionless
  relaxation factor `relaxation_factor` (gamma_nl in [0, 1]) is exposed and logged.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.signal import resample_poly

from .cache import (
    ProgressLogger,
    atomic_write_json,
    atomic_write_npz,
    compute_config_hash,
)
from .modes import ModalBank
from .resonator import ModalResonatorBank
from .shell_fem import ShellEigenResult, ShellGeometryParams
from .strike import StrikeEvent, generate_strike_force

NL_CACHE_SCHEMA = "cy3_vk_shell_coupling_v1"


@dataclass
class NonlinearCouplingConfig:
    """Configuration for sparse physical nonlinear modal coupling and SAV integration."""

    n_coupled_modes: int = 48  # Number of modes participating in nonlinear coupling
    strain_rank: int = 20  # SVD rank R of membrane strain projection
    max_strain_harmonic: int = 6  # Circumferential harmonics m_theta = 0..M for strain projection
    n_radial_basis: int = 4  # Radial orthogonal basis functions per harmonic
    relaxation_factor: float = 0.35  # Physical in-plane Airy relaxation factor gamma_nl (0 = exact linear!)
    include_quadratic: bool = True  # Include curved-shell V_3 term
    include_cubic: bool = True  # Include von Karman V_4 term
    oversample: int = 2  # Time-stepping oversampling factor (1=48kHz, 2=96kHz, 4=192kHz)
    physical_impulse_scale: float = 0.055  # SI impulse [N*s] at velocity=1.0 (matches ~10g stick at ~3.3 m/s)
    sav_shift_c0: float = 5.0  # Positive shift C0 [J] ensuring V_nl(q) + C0 > 0 strictly


@dataclass
class SparseNonlinearCoupling:
    """Factorized physical membrane-strain coupling tensors for N_nl coupled modes.

    Potential energy in exact SI units [J] for SI modal coordinates q [m * kg^(1/2)]:
        l_m = L_mat[m] @ q                        (linear curvature membrane strain)
        s_m = 0.5 * q^T S_tensor[m] q             (quadratic von Karman membrane strain)
        V_3(q) = gamma_nl * sum_m (l_m * s_m)     (if include_quadratic)
        V_4(q) = gamma_nl * 0.5 * sum_m (s_m^2)   (if include_cubic)
        V_nl(q) = V_3(q) + V_4(q)
    """

    coupled_indices: np.ndarray  # (N_nl,) indices into the full ModalBank
    L_mat: np.ndarray  # (R, N_nl) linear membrane strain projection
    S_tensor: np.ndarray  # (R, N_nl, N_nl) symmetric quadratic von Karman strain matrices
    config: NonlinearCouplingConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_coupled(self) -> int:
        return int(self.coupled_indices.shape[0])

    @property
    def rank(self) -> int:
        return int(self.L_mat.shape[0])


def _select_coupled_mode_indices(bank: ModalBank, n_coupled: int) -> np.ndarray:
    """Select N_nl modes spanning low/mid donor modes AND high-frequency wash receiver modes.

    To enable genuine low/mid -> high-frequency energy cascade while keeping N_nl compact:
    - Keeps the lowest ~60% of coupled slots in 100 Hz - 3.5 kHz (strongest-amplitude donor modes)
    - Allocates ~40% of coupled slots to radiated mid-high / shimmer modes (3.5 kHz - 14 kHz)
      sharing compatible low-to-moderate nodal diameters n so circumferential selection rules
      n_i +/- n_j = +/- m_theta actively couple low/mid modes into high wash modes!
    """
    M = bank.num_modes
    if n_coupled >= M:
        return np.arange(M, dtype=np.int64)

    # Prefer modes with meaningful radiation weight and moderate nodal diameters (so selection rules connect!)
    f = bank.frequencies_hz
    n_arr = bank.nodal_diameters
    rad = bank.radiation_weights

    n_donor = max(4, int(round(0.60 * n_coupled)))
    n_receiver = n_coupled - n_donor

    # Donor pool: 150 Hz - 3500 Hz, prioritize strongest radiated & lowest-n modes
    donor_mask = (f >= 150.0) & (f <= 3500.0)
    donor_idx = np.where(donor_mask)[0]
    if donor_idx.size == 0:
        donor_idx = np.arange(M)
    # Score favors strong radiation + moderate n (so pairs satisfy selection rules)
    donor_score = (rad[donor_idx] + 1e-4) / (1.0 + 0.08 * n_arr[donor_idx])
    donor_ranked = donor_idx[np.argsort(donor_score)[::-1]]
    chosen_donors = donor_ranked[:n_donor]

    # Receiver pool: 3500 Hz - 15000 Hz, prioritize high radiation & compatible n
    rec_mask = (f > 3500.0) & (f <= 15000.0)
    rec_idx = np.where(rec_mask)[0]
    if rec_idx.size > 0 and n_receiver > 0:
        rec_score = (rad[rec_idx] + 1e-4) / (1.0 + 0.06 * n_arr[rec_idx])
        rec_ranked = rec_idx[np.argsort(rec_score)[::-1]]
        chosen_recs = rec_ranked[:n_receiver]
    else:
        chosen_recs = np.zeros(0, dtype=np.int64)

    combined = np.unique(np.concatenate([chosen_donors, chosen_recs]))
    if combined.shape[0] < n_coupled:
        rem = np.setdiff1d(np.arange(M, dtype=np.int64), combined)
        rem_ranked = rem[np.argsort(rad[rem])[::-1]]
        combined = np.sort(np.concatenate([combined, rem_ranked[: n_coupled - combined.shape[0]]]))
    return np.sort(combined[:n_coupled])


def _angular_triple_integral(
    n1: int, p1: int, n2: int, p2: int, m: int, pm: int
) -> float:
    """Exact analytical integral (1/(2pi)) * int_0^{2pi} Phi_{n1,p1}(th) Phi_{n2,p2}(th) Phi_{m,pm}(th) dth.

    Basis convention (orthonormal on [0, 2pi) with weight 1/(2pi)):
      p == 0 (n == 0): 1
      p == +1 (n >= 1): sqrt(2) * cos(n*th)
      p == -1 (n >= 1): sqrt(2) * sin(n*th)

    Strictly enforces exact axisymmetric Fourier circumferential selection rules!
    """
    # Fast exact selection-rule short-circuit: triangle condition on (n1, n2, m)
    if not (n1 + n2 == m or abs(n1 - n2) == m):
        return 0.0

    # Parity count of sine functions: odd number of sin() integrates to 0 identically!
    n_sins = (1 if p1 == -1 else 0) + (1 if p2 == -1 else 0) + (1 if pm == -1 else 0)
    if n_sins % 2 == 1:
        return 0.0

    # Handle n == 0 cases directly
    if n1 == 0 and n2 == 0 and m == 0:
        return 1.0
    if n1 == 0:
        return 1.0 if (n2 == m and p2 == pm) else 0.0
    if n2 == 0:
        return 1.0 if (n1 == m and p1 == pm) else 0.0
    if m == 0:
        return 1.0 if (n1 == n2 and p1 == p2) else 0.0

    # All three >= 1, factor = (sqrt(2))^3 = 2*sqrt(2), using exact trig product-to-sum:
    # cos(a)cos(b) = 0.5*(cos(a-b) + cos(a+b))
    # sin(a)sin(b) = 0.5*(cos(a-b) - cos(a+b))
    # sin(a)cos(b) = 0.5*(sin(a+b) + sin(a-b))
    # Integral of cos(k*th)*cos(m*th)/(2pi) = 0.5 if |k|==m else 0
    # Integral of sin(k*th)*sin(m*th)/(2pi) = 0.5*sign(k) if |k|==m else 0
    norm = 2.0 * math.sqrt(2.0) * 0.25  # = 1 / sqrt(2)
    if p1 == 1 and p2 == 1 and pm == 1:
        # cos*cos*cos
        val = 0.0
        if abs(n1 - n2) == m:
            val += norm
        if n1 + n2 == m:
            val += norm
        return val
    if p1 == -1 and p2 == -1 and pm == 1:
        # sin(n1)*sin(n2)*cos(m) = 0.5*(cos(n1-n2) - cos(n1+n2))*cos(m)
        val = 0.0
        if abs(n1 - n2) == m:
            val += norm
        if n1 + n2 == m:
            val -= norm
        return val
    if p1 == -1 and p2 == 1 and pm == -1:
        # sin(n1)*cos(n2)*sin(m) = 0.5*(sin(n1+n2) + sin(n1-n2))*sin(m)
        val = 0.0
        if n1 + n2 == m:
            val += norm
        if abs(n1 - n2) == m:
            val += norm if (n1 > n2) else -norm
        return val
    if p1 == 1 and p2 == -1 and pm == -1:
        # cos(n1)*sin(n2)*sin(m) = 0.5*(sin(n2+n1) + sin(n2-n1))*sin(m)
        val = 0.0
        if n1 + n2 == m:
            val += norm
        if abs(n2 - n1) == m:
            val += norm if (n2 > n1) else -norm
        return val
    return 0.0


def _angular_deriv_parity(n: int, p: int) -> tuple[int, float]:
    """Derivative of orthonormal basis Phi_{n,p}(th) w.r.t. theta:
      d/dth (sqrt(2) cos(n*th)) = -n * (sqrt(2) sin(n*th))  -> parity -1, coeff -n
      d/dth (sqrt(2) sin(n*th)) = +n * (sqrt(2) cos(n*th))  -> parity +1, coeff +n
    """
    if n == 0 or p == 0:
        return 0, 0.0
    if p == 1:
        return -1, -float(n)
    return 1, float(n)


def build_or_load_physical_shell_coupling(
    shell_res: ShellEigenResult,
    geom: ShellGeometryParams,
    bank: ModalBank,
    nl_cfg: NonlinearCouplingConfig,
    cache_dir: str | Path,
    progress: Optional[ProgressLogger] = None,
) -> tuple[SparseNonlinearCoupling, bool, float]:
    """Derive physical Sanders-Koiter + von Karman membrane strain coupling tensors (or load cache).

    Projects exact linear curvature membrane strains eps_lin and quadratic von Karman
    strains eps_nl of the selected shell eigenmodes onto a compact orthonormal
    radial x circumferential Fourier strain basis, then takes a rank-R SVD so the
    resulting potential V_nl(q) = V_3(q) + V_4(q) is exact, symmetric, and O(R * N_nl^2).
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    coupled_idx = _select_coupled_mode_indices(bank, nl_cfg.n_coupled_modes)
    key_payload = {
        "schema": NL_CACHE_SCHEMA,
        "geom": asdict(geom),
        "nl_cfg": asdict(nl_cfg),
        "coupled_freqs_hash": compute_config_hash(
            {"f": [round(float(x), 4) for x in bank.frequencies_hz[coupled_idx]]}
        ),
    }
    cfg_hash = compute_config_hash(key_payload)
    stem = f"{geom.profile_type}_nl{coupled_idx.shape[0]}_r{nl_cfg.strain_rank}_{cfg_hash[:12]}"
    npz_path = cache_root / f"{stem}.npz"
    meta_path = cache_root / f"{stem}.meta.json"

    t0 = time.perf_counter()
    if npz_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("config_hash") == cfg_hash and meta.get("schema") == NL_CACHE_SCHEMA:
                with np.load(npz_path) as data:
                    coupling = SparseNonlinearCoupling(
                        coupled_indices=data["coupled_indices"],
                        L_mat=data["L_mat"],
                        S_tensor=data["S_tensor"],
                        config=nl_cfg,
                        metadata=dict(meta["coupling_metadata"]),
                    )
                elapsed = time.perf_counter() - t0
                if progress:
                    progress.log(f"nl_cache:{stem}", "cache_hit", elapsed_s=round(elapsed, 4))
                return coupling, True, elapsed
        except Exception as exc:
            if progress:
                progress.log(f"nl_cache:{stem}", "corrupt_cache_discarded", error=str(exc))
            for p in (npz_path, meta_path):
                if p.exists():
                    p.unlink()

    # Map each coupled ModalBank entry back to its source (u, v, w) shape in shell_res
    ns_to_src: dict[tuple[int, int], int] = {
        (int(n), int(s)): idx
        for idx, (n, s) in enumerate(zip(shell_res.nodal_diameters, shell_res.nodal_circles))
    }

    mer = shell_res.meridian
    # Downsample meridian smoothly to 64 radial integration points (exact & fast for 1D quadrature)
    G_full = mer.r.shape[0]
    rad_idx = np.linspace(0, G_full - 1, 64, dtype=np.int64)
    r = mer.r[rad_idx]
    s = mer.s[rad_idx]
    phi = mer.phi[rad_idx]
    ks = mer.kappa_s[rad_idx]
    kt = mer.kappa_theta[rad_idx]
    h = mer.thickness[rad_idx]
    cphi = np.cos(phi)

    # Trapezoidal weights along meridional arc s: dS_r = 2*pi * r * ds
    ds_wts = np.zeros_like(s)
    ds_wts[0] = 0.5 * (s[1] - s[0])
    ds_wts[-1] = 0.5 * (s[-1] - s[-2])
    ds_wts[1:-1] = 0.5 * (s[2:] - s[:-2])
    area_r_wts = 2.0 * math.pi * r * ds_wts  # integral_S f(s,th) dS = sum_g area_r_wts[g] * <f>_theta

    # Physical Cholesky factor R_m(s) of D_m(s) = E*h/(1-nu^2) * [[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]]
    E = geom.youngs_modulus_pa
    nu = geom.poissons_ratio
    Cm = E * h / (1.0 - nu * nu)
    # R_m^T R_m = D_m -> R_m = sqrt(Cm) * [[1, nu, 0], [0, sqrt(1-nu^2), 0], [0, 0, sqrt((1-nu)/2)]]
    rt_Cm = np.sqrt(Cm * area_r_wts)  # combines sqrt(D_m) and sqrt(area_r_wts) for exact L2 energy norm!
    rm00 = rt_Cm
    rm01 = rt_Cm * nu
    rm11 = rt_Cm * math.sqrt(1.0 - nu * nu)
    rm22 = rt_Cm * math.sqrt(0.5 * (1.0 - nu))

    # Build orthonormal radial test basis (Legendre polynomials P_0..P_{K-1} on normalized s)
    s_norm = 2.0 * (s - s[0]) / max(float(s[-1] - s[0]), 1e-12) - 1.0
    n_rb = nl_cfg.n_radial_basis
    rad_basis = np.empty((n_rb, r.shape[0]), dtype=np.float64)
    for deg in range(n_rb):
        coeffs = np.zeros(deg + 1)
        coeffs[-1] = 1.0
        poly = np.polynomial.legendre.legval(s_norm, coeffs)
        # Normalize under unweighted inner product (weights already folded into rm*!)
        nrm = float(np.linalg.norm(poly))
        rad_basis[deg] = poly / max(nrm, 1e-12)
    # Gram-Schmidt orthonormalize on the discrete 64-pt grid
    Q_rad, _ = np.linalg.qr(rad_basis.T)
    rad_basis = Q_rad.T  # (n_rb, 64), strictly orthonormal rows

    # Extract SI mass-normalized mode shapes (divide by sqrt(mass_kg) since ShellEigenResult scaled by sqrt(mass_kg))
    inv_sqrt_mass = 1.0 / math.sqrt(mer.mass_kg)
    N_nl = coupled_idx.shape[0]
    ns_c = bank.nodal_diameters[coupled_idx]
    ss_c = bank.nodal_circles[coupled_idx]
    par_c = bank.angular_parity[coupled_idx]

    u_si = np.zeros((N_nl, r.shape[0]), dtype=np.float64)
    v_si = np.zeros((N_nl, r.shape[0]), dtype=np.float64)
    w_si = np.zeros((N_nl, r.shape[0]), dtype=np.float64)
    dw_ds = np.zeros((N_nl, r.shape[0]), dtype=np.float64)
    du_ds = np.zeros((N_nl, r.shape[0]), dtype=np.float64)
    dv_ds = np.zeros((N_nl, r.shape[0]), dtype=np.float64)

    for k in range(N_nl):
        src = ns_to_src[(int(ns_c[k]), int(ss_c[k]))]
        u_full = shell_res.meridional_shapes[src] * inv_sqrt_mass
        v_full = shell_res.circumferential_shapes[src] * inv_sqrt_mass
        w_full = shell_res.normal_shapes[src] * inv_sqrt_mass
        u_si[k] = u_full[rad_idx]
        v_si[k] = v_full[rad_idx]
        w_si[k] = w_full[rad_idx]
        du_ds[k] = np.gradient(u_full, mer.s, edge_order=2)[rad_idx]
        dv_ds[k] = np.gradient(v_full, mer.s, edge_order=2)[rad_idx]
        dw_ds[k] = np.gradient(w_full, mer.s, edge_order=2)[rad_idx]

    # Linear membrane strain radial profiles per mode k:
    # eps_ss, eps_tt have angular parity par_c[k]; gamma_st has opposite parity (-par_c[k] for n>=1)
    eps_ss_lin = du_ds + ks[None, :] * w_si
    eps_tt_lin = (ns_c[:, None] / r[None, :]) * v_si + (cphi / r)[None, :] * u_si + kt[None, :] * w_si
    # Note sign: for cos mode (p=+1), v ~ sin(n*th), so gamma_st = v' - (cphi/r)v - (n/r)u has sin parity (-1);
    # for sin mode (p=-1), v ~ -cos(n*th) with same radial shape v_si, giving parity +1.
    gam_st_lin = dv_ds - (cphi / r)[None, :] * v_si - (ns_c[:, None] / r[None, :]) * u_si

    # Circumferential strain basis harmonics: (m=0, p=0) plus (m=1..M, p=+1 and -1)
    harmonics: list[tuple[int, int]] = [(0, 0)]
    for m_h in range(1, nl_cfg.max_strain_harmonic + 1):
        harmonics.append((m_h, 1))
        harmonics.append((m_h, -1))

    # Total projected strain feature dimension: len(harmonics) * 3 components * n_rb
    n_harm = len(harmonics)
    D_feat = n_harm * 3 * n_rb
    L_full = np.zeros((D_feat, N_nl), dtype=np.float64)
    # Build upper-triangular quadratic strain matrix Y_quad: shape (D_feat, N_pairs)
    pairs = [(i, j) for i in range(N_nl) for j in range(i, N_nl)]
    Y_quad = np.zeros((D_feat, len(pairs)), dtype=np.float64)

    # 1. Fill L_full (linear membrane strain projected onto (m_h, p_h, comp, radial_basis))
    for h_i, (mh, ph) in enumerate(harmonics):
        base = h_i * 3 * n_rb
        for k in range(N_nl):
            nk, pk = int(ns_c[k]), int(par_c[k])
            if nk == mh and pk == ph:
                # Normal strain components (e0, e1) after Cholesky R_m
                e0 = rm00 * eps_ss_lin[k] + rm01 * eps_tt_lin[k]
                e1 = rm11 * eps_tt_lin[k]
                L_full[base : base + n_rb, k] = rad_basis @ e0
                L_full[base + n_rb : base + 2 * n_rb, k] = rad_basis @ e1
            # Shear component gamma_st has opposite parity (-pk for nk >= 1)
            if nk >= 1 and nk == mh and (-pk) == ph:
                sgn = 1.0 if pk == 1 else -1.0
                e2 = sgn * rm22 * gam_st_lin[k]
                L_full[base + 2 * n_rb : base + 3 * n_rb, k] = rad_basis @ e2

    # 2. Fill Y_quad (exact symmetric von Karman bilinear strain for each pair (i, j)):
    #    eps_nl(q) = sum_{i<=j} factor_{ij} * q_i * q_j * eps_nl_{ij}, where factor = 1 if i==j else 2
    #    eps_ss_nl(i,j) = 0.5 * w_i' * w_j' * Phi_i * Phi_j
    #    eps_tt_nl(i,j) = 0.5 * (w_i/r) * (w_j/r) * Phi_i' * Phi_j'
    #    gam_st_nl(i,j) = 0.5 * (w_i' * (w_j/r) * Phi_i * Phi_j' + w_j' * (w_i/r) * Phi_j * Phi_i')
    w_over_r = w_si / r[None, :]
    nonzero_triads = 0

    for p_idx, (i, j) in enumerate(pairs):
        ni, pi = int(ns_c[i]), int(par_c[i])
        nj, pj = int(ns_c[j]), int(par_c[j])
        pdi, cdi = _angular_deriv_parity(ni, pi)
        pdj, cdj = _angular_deriv_parity(nj, pj)

        rad_ss = 0.5 * dw_ds[i] * dw_ds[j]
        rad_tt = 0.5 * (cdi * cdj) * w_over_r[i] * w_over_r[j]
        rad_st_a = 0.5 * cdj * dw_ds[i] * w_over_r[j]
        rad_st_b = 0.5 * cdi * dw_ds[j] * w_over_r[i]

        for h_i, (mh, ph) in enumerate(harmonics):
            ang_ss = _angular_triple_integral(ni, pi, nj, pj, mh, ph)
            ang_tt = _angular_triple_integral(ni, pdi, nj, pdj, mh, ph) if (cdi != 0.0 and cdj != 0.0) else 0.0
            ang_sta = _angular_triple_integral(ni, pi, nj, pdj, mh, ph) if cdj != 0.0 else 0.0
            ang_stb = _angular_triple_integral(nj, pj, ni, pdi, mh, ph) if cdi != 0.0 else 0.0

            if ang_ss == 0.0 and ang_tt == 0.0 and ang_sta == 0.0 and ang_stb == 0.0:
                continue
            nonzero_triads += 1
            ess = ang_ss * rad_ss
            ett = ang_tt * rad_tt
            gst = ang_sta * rad_st_a + ang_stb * rad_st_b

            e0 = rm00 * ess + rm01 * ett
            e1 = rm11 * ett
            e2 = rm22 * gst

            base = h_i * 3 * n_rb
            Y_quad[base : base + n_rb, p_idx] = rad_basis @ e0
            Y_quad[base + n_rb : base + 2 * n_rb, p_idx] = rad_basis @ e1
            Y_quad[base + 2 * n_rb : base + 3 * n_rb, p_idx] = rad_basis @ e2

    # 3. Rank-R orthogonal compression via SVD of Y_quad (weighted by physical 1/(omega_i*omega_j) so
    #    low/mid donor modes with realistic displacement amplitude dominate the retained strain subspace!)
    omega_c = 2.0 * math.pi * bank.frequencies_hz[coupled_idx]
    pair_scale = np.array(
        [(1.0 if i == j else math.sqrt(2.0)) / (omega_c[i] * omega_c[j]) for i, j in pairs],
        dtype=np.float64,
    )
    Y_weighted = Y_quad * pair_scale[None, :]
    U_svd, sing_vals, _ = np.linalg.svd(Y_weighted, full_matrices=False)
    R_eff = min(nl_cfg.strain_rank, U_svd.shape[1], int(np.sum(sing_vals > 1e-14)))
    R_eff = max(R_eff, 1)
    U_r = U_svd[:, :R_eff]  # (D_feat, R_eff), strictly orthonormal columns!

    # Project BOTH L_full and Y_quad onto the SAME orthonormal strain subspace U_r!
    L_proj = U_r.T @ L_full  # (R_eff, N_nl)
    Y_proj = U_r.T @ Y_quad  # (R_eff, len(pairs))

    # Reconstruct symmetric S_tensor[m, i, j] such that 0.5 * q^T S_m q = sum_{i<=j} (1 or 2) * Y_proj[m, p] * q_i * q_j
    # Wait: 0.5 * (S_ii q_i^2 + 2 * S_ij q_i q_j) = 0.5 * S_ii q_i^2 + S_ij q_i q_j.
    # For our strain sum: eps_nl(q) = sum_{i} eps_{ii} q_i^2 + 2 * sum_{i<j} eps_{ij} q_i q_j.
    # Therefore S_ii = 2 * Y_proj[m, (i,i)] and S_ij = S_ji = 2 * Y_proj[m, (i,j)]!
    S_tensor = np.zeros((R_eff, N_nl, N_nl), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        val = 2.0 * Y_proj[:, p_idx]
        S_tensor[:, i, j] = val
        S_tensor[:, j, i] = val

    energy_captured = float(
        np.sum(sing_vals[:R_eff] ** 2) / max(float(np.sum(sing_vals**2)), 1e-30)
    )
    elapsed = time.perf_counter() - t0

    meta = {
        "profile_type": geom.profile_type,
        "n_coupled": int(N_nl),
        "strain_rank": int(R_eff),
        "svd_strain_energy_captured": energy_captured,
        "nonzero_angular_couplings": int(nonzero_triads),
        "L_frobenius_norm": float(np.linalg.norm(L_proj)),
        "S_frobenius_norm": float(np.linalg.norm(S_tensor)),
        "build_time_s": elapsed,
        "freq_min_coupled_hz": float(np.min(bank.frequencies_hz[coupled_idx])),
        "freq_max_coupled_hz": float(np.max(bank.frequencies_hz[coupled_idx])),
    }

    atomic_write_npz(
        npz_path,
        coupled_indices=coupled_idx,
        L_mat=L_proj,
        S_tensor=S_tensor,
    )
    atomic_write_json(
        meta_path,
        {
            "schema": NL_CACHE_SCHEMA,
            "config_hash": cfg_hash,
            "key_payload": key_payload,
            "coupling_metadata": meta,
        },
    )
    if progress:
        progress.log(
            f"nl_build:{stem}",
            "completed_and_cached",
            elapsed_s=round(elapsed, 3),
            svd_energy_captured=round(energy_captured, 4),
            L_norm=round(meta["L_frobenius_norm"], 3),
        )

    return (
        SparseNonlinearCoupling(
            coupled_indices=coupled_idx,
            L_mat=L_proj,
            S_tensor=S_tensor,
            config=nl_cfg,
            metadata=meta,
        ),
        False,
        elapsed,
    )


def evaluate_potential_and_grad(
    q: np.ndarray,
    coupling: SparseNonlinearCoupling,
) -> tuple[float, np.ndarray, float, float]:
    """Evaluate exact nonlinear potential V_nl(q) = V_3(q) + V_4(q) and gradient dV_nl/dq.

    Returns (V_nl, grad_V_nl, V_3, V_4).
    """
    gamma = coupling.config.relaxation_factor
    if gamma == 0.0:
        return 0.0, np.zeros_like(q), 0.0, 0.0

    # Sq: (R, N_nl) where Sq[m] = S_m @ q
    Sq = np.tensordot(coupling.S_tensor, q, axes=([2], [0]))  # (R, N_nl)
    s_m = 0.5 * np.sum(Sq * q[None, :], axis=1)  # (R,)

    v3 = 0.0
    v4 = 0.0
    grad = np.zeros_like(q)

    if coupling.config.include_quadratic:
        l_m = coupling.L_mat @ q  # (R,)
        v3 = gamma * float(np.dot(l_m, s_m))
        # d(l_m * s_m)/dq = s_m * L_m + l_m * (S_m @ q)
        grad += gamma * (s_m @ coupling.L_mat + l_m @ Sq)

    if coupling.config.include_cubic:
        v4 = gamma * 0.5 * float(np.dot(s_m, s_m))
        # d(0.5 * s_m^2)/dq = s_m * (S_m @ q)
        grad += gamma * (s_m @ Sq)

    return v3 + v4, grad, v3, v4


@dataclass
class SAVSimulationResult:
    """Output and exact discrete energy diagnostics from SAV nonlinear integration."""

    audio: np.ndarray  # Mono audio at target sample_rate (48 kHz)
    q_history_sampled: np.ndarray  # Subsampled modal coordinates for diagnostics
    energy_trace: dict[str, np.ndarray]  # Discrete energy balance time series
    max_energy_balance_err: float  # Max |(E^{n+1/2} - E^{-1/2}) - (W_ext - D_damp)|
    rel_energy_balance_err: float  # Relative to peak total energy
    peak_v_nl_ratio: float  # Peak |V_nl| / (U_2 + |V_nl|) indicator of nonlinearity strength
    render_time_s: float
    oversample: int
    sav_min_arg: float  # Minimum value of (V_nl + C0) observed (must remain > 0)


class SAVNonlinearModalIntegrator:
    """Unconditionally stable, discrete-energy-conserving SAV nonlinear modal integrator.

    Solves for N_nl coupled modes in exact SI units [J, m*kg^(1/2), N*kg^(-1/2)]:
        (q^{n+1} - 2 q^n + q^{n-1})/dt^2 + 2*sigma*(q^{n+1}-q^{n-1})/(2*dt)
          + Omega^2 * (q^{n+1} + q^{n-1})/2 + g^n * (psi^{n+1/2} + psi^{n-1/2})/2 = F^n
        psi^{n+1/2} - psi^{n-1/2} = (g^n)^T * (q^{n+1} - q^{n-1})/2
    via exact closed-form Sherman-Morrison update (zero Newton iterations!).
    """

    def __init__(
        self,
        bank: ModalBank,
        coupling: SparseNonlinearCoupling,
        sample_rate: int = 48000,
        exact_damped_prewarp: bool = False,
    ) -> None:
        self.bank = bank
        self.coupling = coupling
        self.sample_rate = int(sample_rate)
        self.oversample = int(coupling.config.oversample)
        self.fs_int = self.sample_rate * self.oversample
        self.dt = 1.0 / self.fs_int
        self.exact_damped_prewarp = bool(exact_damped_prewarp)

        idx = coupling.coupled_indices
        self.omega = 2.0 * math.pi * bank.frequencies_hz[idx]
        sigma_raw = bank.decay_rates[idx]
        wdt = self.omega * self.dt
        safe_mask = wdt < 1.35
        if self.exact_damped_prewarp:
            # CY4 exact damped 3-level pre-warping: matches BOTH omega_d and sigma to machine precision
            # for all modes with omega_d * dt < 1.35 (< ~20.6 kHz at 96 kHz internal rate).
            omega_d = np.sqrt(np.maximum(self.omega * self.omega - sigma_raw * sigma_raw, 1e-12))
            theta = omega_d * self.dt
            r_pole = np.exp(-sigma_raw * self.dt)
            safe_d = theta < 1.35
            cos_th = np.maximum(np.cos(theta), 1e-30)
            self.omega2 = np.where(
                safe_d,
                ((1.0 / r_pole + r_pole) / cos_th - 2.0) / (self.dt * self.dt),
                self.omega * self.omega,
            )
            self.sigma = np.where(
                safe_d,
                np.sinh(sigma_raw * self.dt) / (self.dt * cos_th),
                sigma_raw,
            )
        else:
            # CY3 exact undamped pre-warping (preserved verbatim for CY3 bit-for-bit reproducibility)
            self.omega2 = np.where(
                safe_mask,
                2.0 * (1.0 - np.cos(wdt)) / np.maximum((self.dt * self.dt) * np.cos(wdt), 1e-30),
                self.omega * self.omega,
            )
            self.sigma = sigma_raw
        self.rad_weights = bank.radiation_weights[idx]
        self.excitation_gains = bank.excitation_gains[idx]
        self.N_nl = idx.shape[0]

        # Precompute diagonal Sherman-Morrison denominator a = 2/dt^2 + 2*sigma/dt + omega^2 > 0
        self.a_diag = (2.0 / (self.dt * self.dt)) + (2.0 * self.sigma / self.dt) + self.omega2
        self.inv_a = 1.0 / self.a_diag

        # Flattened S_tensor for fast single-BLAS-call matrix-vector multiply: (R*N_nl, N_nl)
        self._R = coupling.rank
        self._S_flat = np.ascontiguousarray(
            coupling.S_tensor.reshape(self._R * self.N_nl, self.N_nl), dtype=np.float64
        )
        self._L_mat = np.ascontiguousarray(coupling.L_mat, dtype=np.float64)

    def _eval_v_and_grad_fast(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        gamma = self.coupling.config.relaxation_factor
        if gamma == 0.0:
            return 0.0, np.zeros(self.N_nl, dtype=np.float64)
        Sq = (self._S_flat @ q).reshape(self._R, self.N_nl)
        s_m = 0.5 * (Sq @ q)  # wait: elementwise row dot product!
        # Correction: s_m[r] = 0.5 * dot(Sq[r], q) -> exact via Sq @ q!
        v_nl = 0.0
        grad = np.zeros(self.N_nl, dtype=np.float64)
        if self.coupling.config.include_quadratic:
            l_m = self._L_mat @ q
            v_nl += gamma * float(np.dot(l_m, s_m))
            grad += gamma * (s_m @ self._L_mat + l_m @ Sq)
        if self.coupling.config.include_cubic:
            v_nl += gamma * 0.5 * float(np.dot(s_m, s_m))
            grad += gamma * (s_m @ Sq)
        return v_nl, grad

    def integrate_force_array(
        self,
        modal_force_si: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        v_init: Optional[np.ndarray] = None,
        si_to_audio_scale: Optional[np.ndarray] = None,
        trace_stride: int = 64,
        disable_damping: bool = False,
    ) -> SAVSimulationResult:
        """Integrate coupled nonlinear modal ODEs driven by SI modal force array (T_int, N_nl).

        If `disable_damping=True`, sets sigma = 0 for exact conservative energy-conservation tests.
        """
        T_int = int(modal_force_si.shape[0])
        dt = self.dt
        inv_dt2 = 1.0 / (dt * dt)
        sigma_eff = np.zeros_like(self.sigma) if disable_damping else self.sigma
        a_diag = (2.0 * inv_dt2) + (2.0 * sigma_eff / dt) + self.omega2
        inv_a = 1.0 / a_diag

        C0 = float(self.coupling.config.sav_shift_c0)
        q_curr = np.zeros(self.N_nl, dtype=np.float64) if q_init is None else q_init.astype(np.float64).copy()
        v0 = np.zeros(self.N_nl, dtype=np.float64) if v_init is None else v_init.astype(np.float64).copy()
        # Consistent 2nd-order backward initialization q^{-1} = q^0 - dt*v^0 + 0.5*dt^2*a^0
        v_nl_0, grad_0 = self._eval_v_and_grad_fast(q_curr)
        a0 = -2.0 * sigma_eff * v0 - self.omega2 * q_curr - grad_0
        q_prev = q_curr - dt * v0 + 0.5 * (dt * dt) * a0

        sav_arg0 = v_nl_0 + C0
        if sav_arg0 <= 0.0:
            raise ValueError(f"Initial SAV shift C0={C0} insufficient: V_nl(q0)+C0={sav_arg0}")
        psi_half = math.sqrt(2.0 * sav_arg0)
        sav_min_arg = sav_arg0

        # Initial discrete energy E^{-1/2}
        v_init_half = (q_curr - q_prev) / dt
        E_init = (
            0.5 * float(np.dot(v_init_half, v_init_half))
            + 0.25 * float(np.dot(self.omega2, q_curr * q_curr + q_prev * q_prev))
            + 0.5 * (psi_half * psi_half)
        )

        out_int = np.empty(T_int, dtype=np.float64)
        out_weights = (
            self.rad_weights
            if si_to_audio_scale is None
            else (self.rad_weights * si_to_audio_scale)
        )

        # Energy diagnostics traces
        n_trace = (T_int + trace_stride - 1) // trace_stride
        tr_t = np.zeros(n_trace, dtype=np.float64)
        tr_E = np.zeros(n_trace, dtype=np.float64)
        tr_W = np.zeros(n_trace, dtype=np.float64)
        tr_D = np.zeros(n_trace, dtype=np.float64)
        tr_Vnl = np.zeros(n_trace, dtype=np.float64)
        tr_U2 = np.zeros(n_trace, dtype=np.float64)
        q_hist = np.zeros((n_trace, self.N_nl), dtype=np.float64)

        cum_work = 0.0
        cum_damp = 0.0
        max_bal_err = 0.0
        peak_E = max(E_init, 1e-12)
        peak_vnl_ratio = 0.0

        t0 = time.perf_counter()
        use_nl = self.coupling.config.relaxation_factor != 0.0

        for n in range(T_int):
            f_n = modal_force_si[n]
            if use_nl:
                v_nl, grad_v = self._eval_v_and_grad_fast(q_curr)
                sav_arg = v_nl + C0
                if sav_arg <= 1e-12:
                    raise FloatingPointError(
                        f"SAV shift C0={C0} exceeded at step {n}: V_nl+C0={sav_arg}. Increase sav_shift_c0."
                    )
                if sav_arg < sav_min_arg:
                    sav_min_arg = sav_arg
                g_n = grad_v / math.sqrt(2.0 * sav_arg)
            else:
                v_nl = 0.0
                g_n = None

            # Right-hand side for d = (q^{n+1} - q^{n-1}) / 2
            rhs = f_n - self.omega2 * q_prev - (2.0 * inv_dt2) * (q_prev - q_curr)
            if g_n is not None:
                rhs = rhs - psi_half * g_n
                u_vec = rhs * inv_a
                w_vec = g_n * inv_a
                denom = 1.0 + 0.5 * float(np.dot(g_n, w_vec))
                d_vec = u_vec - (0.5 * float(np.dot(g_n, u_vec)) / denom) * w_vec
                psi_next = psi_half + float(np.dot(g_n, d_vec))
            else:
                d_vec = rhs * inv_a
                psi_next = psi_half

            q_next = q_prev + 2.0 * d_vec
            # Centered velocity v^n = d_vec / dt
            v_center = d_vec / dt
            out_int[n] = float(np.dot(out_weights, v_center))

            # Exact discrete work and damping dissipation at step n
            cum_work += float(np.dot(f_n, d_vec))
            if not disable_damping:
                cum_damp += (2.0 / dt) * float(np.dot(sigma_eff, d_vec * d_vec))

            if n % trace_stride == 0:
                ti = n // trace_stride
                v_fwd = (q_next - q_curr) / dt
                E_kin = 0.5 * float(np.dot(v_fwd, v_fwd))
                U2_half = 0.25 * float(np.dot(self.omega2, q_next * q_next + q_curr * q_curr))
                E_tot = E_kin + U2_half + 0.5 * (psi_next * psi_next)
                bal_err = abs((E_tot - E_init) - (cum_work - cum_damp))
                if bal_err > max_bal_err:
                    max_bal_err = bal_err
                if E_tot - 0.5 * (2.0 * C0) > peak_E:
                    peak_E = E_tot - C0
                u2_curr = 0.5 * float(np.dot(self.omega2, q_curr * q_curr))
                if u2_curr + abs(v_nl) > 1e-14:
                    ratio = abs(v_nl) / (u2_curr + abs(v_nl))
                    if ratio > peak_vnl_ratio:
                        peak_vnl_ratio = ratio

                tr_t[ti] = n * dt
                tr_E[ti] = E_tot - C0  # shift out constant C0 for readability
                tr_W[ti] = cum_work
                tr_D[ti] = cum_damp
                tr_Vnl[ti] = v_nl
                tr_U2[ti] = u2_curr
                q_hist[ti] = q_curr

            q_prev = q_curr
            q_curr = q_next
            psi_half = psi_next

        render_time = time.perf_counter() - t0

        # Anti-aliased downsampling back to target sample_rate if oversampled
        if self.oversample > 1:
            audio = resample_poly(out_int, up=1, down=self.oversample)
            target_len = T_int // self.oversample
            audio = audio[:target_len]
        else:
            audio = out_int

        rel_err = max_bal_err / max(peak_E, 1e-12)
        return SAVSimulationResult(
            audio=audio,
            q_history_sampled=q_hist,
            energy_trace={
                "time_s": tr_t,
                "total_energy_j": tr_E,
                "cum_work_j": tr_W,
                "cum_damping_j": tr_D,
                "v_nl_j": tr_Vnl,
                "u2_lin_j": tr_U2,
            },
            max_energy_balance_err=max_bal_err,
            rel_energy_balance_err=rel_err,
            peak_v_nl_ratio=peak_vnl_ratio,
            render_time_s=render_time,
            oversample=self.oversample,
            sav_min_arg=sav_min_arg,
        )


def render_hybrid_nonlinear_events(
    bank: ModalBank,
    coupling: SparseNonlinearCoupling,
    events: list[StrikeEvent],
    duration_s: float,
    sample_rate: int = 48000,
    output_gain: float = 3.2,
    contact_time_ms_base: float = 0.18,
    shell_mass_kg: float = 1.84,
) -> tuple[np.ndarray, SAVSimulationResult]:
    """Render events with N_nl modes in the conservative SAV nonlinear solver and remaining
    modes in the exact linear ZOH ModalResonatorBank, matching CY2 linear calibration at gamma_nl=0.
    """
    M = bank.num_modes
    coupled_idx = coupling.coupled_indices
    linear_mask = np.ones(M, dtype=bool)
    linear_mask[coupled_idx] = False
    linear_idx = np.where(linear_mask)[0]

    n_samples = int(round(duration_s * sample_rate))
    ov = coupling.config.oversample
    fs_int = sample_rate * ov
    T_int = n_samples * ov

    # 1. Build physical SI modal force array F_k(t) = phi_k_SI(r_s, theta_s) * F_SI(t)
    #    where phi_k_SI = bank.spatial_response / sqrt(shell_mass_kg)
    #    and F_SI(t) = physical_impulse_scale * CY1_normalized_pulse(t).
    #    To match CY2 linear amplitude exactly when gamma_nl = 0, each coupled mode's
    #    SI velocity is converted to CY2 audio units via:
    #      si_to_audio_k = (bank.excitation_gains[k] * sqrt(shell_mass_kg)) / physical_impulse_scale
    inv_sqrt_m = 1.0 / math.sqrt(shell_mass_kg)
    J_scale = coupling.config.physical_impulse_scale
    modal_force_si = np.zeros((T_int, coupled_idx.shape[0]), dtype=np.float64)

    for ev in events:
        if ev.velocity <= 0.0:
            continue
        start = int(round(ev.time_s * fs_int))
        if start >= T_int:
            continue
        pulse = generate_strike_force(ev, fs_int, contact_time_ms_base=contact_time_ms_base)
        end = min(start + pulse.shape[0], T_int)
        pulse_si = pulse[: end - start] * J_scale
        spatial_all = bank.spatial_response(ev.radius_norm, ev.angle_rad)
        phi_si = spatial_all[coupled_idx] * inv_sqrt_m
        modal_force_si[start:end] += pulse_si[:, None] * phi_si[None, :]

    si_to_audio = (bank.excitation_gains[coupled_idx] * math.sqrt(shell_mass_kg)) / J_scale
    integrator = SAVNonlinearModalIntegrator(bank, coupling, sample_rate=sample_rate)
    sav_res = integrator.integrate_force_array(
        modal_force_si, si_to_audio_scale=si_to_audio
    )

    # 2. Remaining linear modes rendered with exact CY1/CY2 ZOH resonator
    if linear_idx.size > 0:
        lin_bank = ModalBank(
            frequencies_hz=bank.frequencies_hz[linear_idx],
            decay_rates=bank.decay_rates[linear_idx],
            t60_seconds=bank.t60_seconds[linear_idx],
            excitation_gains=bank.excitation_gains[linear_idx],
            initial_phases=bank.initial_phases[linear_idx],
            radiation_weights=bank.radiation_weights[linear_idx],
            nodal_diameters=bank.nodal_diameters[linear_idx],
            nodal_circles=bank.nodal_circles[linear_idx],
            angular_parity=bank.angular_parity[linear_idx],
            radial_grid=bank.radial_grid,
            radial_profiles=bank.radial_profiles[linear_idx],
            model_type=bank.model_type,
        )
        lin_res = ModalResonatorBank(lin_bank, sample_rate=sample_rate)
        lin_audio = lin_res.process_events(
            events, num_samples=n_samples, contact_time_ms_base=contact_time_ms_base
        )
    else:
        lin_audio = np.zeros(n_samples, dtype=np.float64)

    total_audio = (sav_res.audio[:n_samples] + lin_audio) * output_gain
    return total_audio, sav_res
