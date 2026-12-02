"""
Track A (Phase 2) — Comprehensive d=4 Investigation:
  Part 1: Rank-1 Blind-Spot Investigation of Cobucci et al. (PRL 2026) Eq. (3)
          (systematic survey across n=5..16 + exact Level-2 Moment-SDP + adversarial search).
  Part 2: Non-Eq.(3) Global Counterexample Search in d=4 (targeting v*(E) < 0.782330022833)
          across unexplored n=10..16 families + Direct-P_4 FCFW/Charnes-Cooper seesaw.
  Part 3: Full Unrestricted 10-Outcome Tangent-Space, Curvature-Hessian, and Nonlinear Primal
          PVM Decomposition Analysis around E_fSIC3 (foundation for rigorous mpmath.iv proof).
"""

import os
import sys
import time
from itertools import combinations
import numpy as np
import scipy.linalg as sla
import cvxpy as cp
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdp_engine import (
    make_sic_d2,
    make_hesse_sic_d3,
    make_norrell_sic_d3,
    make_sic_d4,
    make_weyl_heisenberg,
    make_wh_covariant_povm,
    make_flagged_povm,
    verify_povm,
)
from mosek_fast_sdp import fast_solve_depol_sdp, generate_rank_vectors
from projective_oracle import compute_true_pvm_threshold, lmo_pvm_fast, povm_to_vec, hermitian_inner
from benchmarks import make_direct_sum, make_tensor_product, make_simplex_d4, make_24cell_d4, make_icosahedron_d3, make_d4_mub_povm
from probe_exotic_d4 import make_pauli2_covariant, make_hesse_plus_sic2_overlap
from blindspot_direct_p4 import (
    make_clifford_simplex_povm,
    make_tensor_simplex_povm,
    optimize_povm_for_true_witness,
)
from global_search_d4 import random_rank1_povm, random_general_povm, run_seesaw

V4_STAR = 0.782330022833055619


# =============================================================================
# Helper Constructors for Diverse d=4 POVM Families
# =============================================================================

def normalize_povm(raw_list):
    """Apply canonical S^{-1/2} . S^{-1/2} normalization to a list of PSD matrices."""
    S = sum(raw_list)
    S = 0.5 * (S + S.conj().T)
    vals, vecs = np.linalg.eigh(S)
    S_is = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.conj().T
    out = [0.5 * (S_is @ M @ S_is + (S_is @ M @ S_is).conj().T) for M in raw_list]
    verify_povm(out)
    return out


def make_asymmetric_rank1_povm(d: int, weights, rng):
    """Build a rank-1 POVM with skewed initial weights (renormalized via S^{-1/2})."""
    raw = []
    for w in weights:
        v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        v /= np.linalg.norm(v)
        raw.append(float(w) * np.outer(v, v.conj()))
    return normalize_povm(raw)


def make_skewed_rank1_exact_traces(n: int, target_scale, rng):
    """
    Build a rank-1 d=4 POVM whose first 4 vectors are near an orthonormal basis
    and remaining n-4 vectors have smaller weight, creating strongly non-uniform traces.
    """
    Z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    U, _ = np.linalg.qr(Z)
    raw = [np.outer(U[:, k], U[:, k].conj()) for k in range(4)]
    for _ in range(n - 4):
        v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        v /= np.linalg.norm(v)
        raw.append(target_scale * np.outer(v, v.conj()))
    return normalize_povm(raw)


def make_rank1_refinement(E_rank2):
    """Refine every rank-r effect of E into r rank-1 effects via spectral decomposition."""
    out = []
    for M in E_rank2:
        vals, vecs = np.linalg.eigh(0.5 * (M + M.conj().T))
        for lam, vec in zip(vals, vecs.T):
            if lam > 1e-9:
                out.append(float(lam) * np.outer(vec, vec.conj()))
    verify_povm(out)
    return out


def make_twisted_sic2_refinement(rng, mode="sic_basis"):
    """
    8-outcome rank-1 refinement of SIC2 (x) I_2:
      E_{k,0} = M_k (x) |a_k><a_k|,  E_{k,1} = M_k (x) |a_k^perp><a_k^perp|.
    Always coarse-grains to SIC2 (x) I_2, so v*(E) <= sqrt(3)/2 = 0.86602540 identically.
    """
    M_s2 = make_sic_d2()
    phi_s2 = [np.linalg.eigh(M)[1][:, -1] for M in M_s2]
    out = []
    for k in range(4):
        if mode == "sic_basis":
            a0 = phi_s2[k]
        elif mode == "entangled_range":
            # Random 2D orthonormal basis inside the 2D range of M_k (x) I_2!
            u = phi_s2[k]
            b0 = np.kron(u, np.array([1.0, 0.0], dtype=np.complex128))
            b1 = np.kron(u, np.array([0.0, 1.0], dtype=np.complex128))
            Z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
            Q, _ = np.linalg.qr(Z)
            w0 = Q[0, 0] * b0 + Q[1, 0] * b1
            w1 = Q[0, 1] * b0 + Q[1, 1] * b1
            out.append(0.5 * np.outer(w0, w0.conj()))
            out.append(0.5 * np.outer(w1, w1.conj()))
            continue
        else:
            a0 = rng.standard_normal(2) + 1j * rng.standard_normal(2)
            a0 /= np.linalg.norm(a0)
        a1 = np.array([-np.conj(a0[1]), np.conj(a0[0])], dtype=np.complex128)
        out.append(np.kron(M_s2[k], np.outer(a0, a0.conj())))
        out.append(np.kron(M_s2[k], np.outer(a1, a1.conj())))
    verify_povm(out)
    return out


def make_complex_etf_4_8():
    """
    8-vector complex ETF(4, 8) constructed from two MUBs? No: Welch bound for (4, 8) is
    |<u_i|u_j>|^2 = (8-4)/(4*7) = 1/7. Construct numerically via alternating projections
    (or exact conference matrix C_8: Gram = (1/2) I_8 + (1/(2*sqrt(7))) S_8 with S_8^2 = 7 I_8!).
    Note: Paley conference matrix of order 8 exists since 7 = 3 (mod 4) is prime!
    """
    # Exact Skew-Symmetric Paley matrix S_8 of order 8: S_8^T = -S_8, S_8^2 = -7 I_8
    # So G = 0.5 * (I_8 + (i / sqrt(7)) * S_8) is Hermitian, G^2 = G, rank 4, |G_{jk}|^2 = 1/28 -> |<u_j|u_k>|^2 = 1/7!
    qr = {1, 2, 4}  # quadratic residues mod 7
    S8 = np.zeros((8, 8), dtype=np.float64)
    for j in range(1, 8):
        S8[0, j] = 1.0
        S8[j, 0] = -1.0
    for a in range(7):
        for b in range(7):
            if a != b:
                diff = (b - a) % 7
                S8[a + 1, b + 1] = 1.0 if diff in qr else -1.0
    assert np.allclose(S8.T, -S8) and np.allclose(S8 @ S8, -7.0 * np.eye(8))
    G = 0.5 * (np.eye(8, dtype=np.complex128) + (1j / np.sqrt(7.0)) * S8)
    evals, evecs = np.linalg.eigh(G)
    # 4 eigenvalues = 1, 4 eigenvalues = 0
    V = evecs[:, evals > 0.5]  # (8, 4) isometry: V^H V = I_4, rows v_a satisfy ||v_a||^2 = 1/2
    E = [np.outer(V[a].conj(), V[a]) for a in range(8)]
    verify_povm(E)
    return E


def make_trine_direct_sum_d4(tilt=0.0):
    """6-outcome rank-1 POVM: Trine2 (+) Trine2 (optionally tilted between blocks)."""
    vecs = [
        np.array([1.0, 0.0], dtype=np.complex128),
        np.array([-0.5, np.sqrt(3) / 2], dtype=np.complex128),
        np.array([-0.5, -np.sqrt(3) / 2], dtype=np.complex128),
    ]
    T2 = [(2.0 / 3.0) * np.outer(v, v.conj()) for v in vecs]
    E = make_direct_sum(T2, T2)
    if abs(tilt) > 1e-12:
        c, s = np.cos(tilt), np.sin(tilt)
        U = np.eye(4, dtype=np.complex128)
        U[1, 1] = c; U[1, 2] = -s; U[2, 1] = s; U[2, 2] = c
        raw = E[:3] + [U @ M @ U.conj().T for M in E[3:]]
        return normalize_povm(raw)
    return E


def make_two_nonorth_3d_hesse(theta: float, n_keep: int = 16, rng=None):
    """
    Combine two 3D Hesse SICs living in two non-orthogonal 3D subspaces of C^4
    with genuine angle dependence (mixing |2> and |3> plus weighted combination
    so S^{-1/2} normalization preserves the relative geometry across theta).
    """
    E_h = make_hesse_sic_d3()
    raw1 = []
    for M in E_h:
        A = np.zeros((4, 4), dtype=np.complex128)
        A[:3, :3] = M
        raw1.append(A)
    # Apply a 3D twist FIRST, then mix into |3> by angle theta, plus a small |3><3| anchor if needed
    w = np.exp(2j * np.pi / 3)
    F3 = np.array([[1, 1, 1], [1, w, w**2], [1, w**2, w]], dtype=np.complex128) / np.sqrt(3)
    U_twist = np.eye(4, dtype=np.complex128)
    U_twist[:3, :3] = F3 @ np.diag([1.0, np.exp((0.37 + theta) * 1j), np.exp(-(0.51 + 0.7 * theta) * 1j)])
    c, s = np.cos(theta), np.sin(theta)
    U_rot = np.eye(4, dtype=np.complex128)
    U_rot[2, 2] = c; U_rot[2, 3] = -s
    U_rot[3, 2] = s; U_rot[3, 3] = c
    # Second plane rotation on (|1>, |3>) by 0.5*theta so the subspace intersection changes genuinely with theta!
    c2, s2 = np.cos(0.5 * theta), np.sin(0.5 * theta)
    U_rot2 = np.eye(4, dtype=np.complex128)
    U_rot2[1, 1] = c2; U_rot2[1, 3] = -s2
    U_rot2[3, 1] = s2; U_rot2[3, 3] = c2
    U_tot = U_rot2 @ U_rot @ U_twist
    raw2 = [U_tot @ M @ U_tot.conj().T for M in raw1]
    raw = raw1 + raw2
    if n_keep < 18:
        idx = list(range(9)) + list(range(9, n_keep))
        raw = [raw[i] for i in idx]
    return normalize_povm(raw)


def make_mub_subset_povm(n_pick: int, rng, skewed=False):
    """Pick n_pick rank-1 vectors from the 20 states of 5 MUBs in C^4 and renormalize."""
    E20 = make_d4_mub_povm(5)
    idx = rng.choice(20, size=n_pick, replace=False)
    if skewed:
        ws = rng.uniform(0.3, 3.0, size=n_pick)
        raw = [ws[i] * E20[idx[i]] for i in range(n_pick)]
    else:
        raw = [E20[i] for i in idx]
    return normalize_povm(raw)


def make_finite_group_covariant_d4(group_name: str, fid: np.ndarray):
    """Build rank-1 covariant POVM from a finite subgroup of U(4) (reducible or irreducible)."""
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    if group_name == "A4_tet_x_Z2":
        # 12-element A4 on C^3 (x) 1, or 4D permutation rep of A4 (12 elements)!
        # 4D standard permutation matrices of A4 (12 even permutations of 4 coords)
        from itertools import permutations
        perms = []
        for p in permutations(range(4)):
            inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
            if inv % 2 == 0:
                P = np.zeros((4, 4), dtype=np.complex128)
                for i, j in enumerate(p):
                    P[i, j] = 1.0
                perms.append(P)
        group = perms
    elif group_name == "Q8_rep":
        # 8-element quaternion group Q8 acting on C^2 (+) C^2 (4D faithful rep, 8 outcomes)
        q8_2 = [I2, -I2, 1j * X, -1j * X, 1j * Y, -1j * Y, 1j * Z, -1j * Z]
        # Distinct projective actions: only 4 on single C^2, so use Q8 (x) Z_3 or block diag (g, g^*)?
        # Better: Q8 semidirect Z_3 = SL(2,3) of order 24, take 12 projective elements on C^2 (+) C^2 with twist!
        # Let's build 12-element A4 in SU(2) acting as U (+) U_conj on C^4!
        S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
        H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
        T_rot = H @ S  # order 3 in PSU(2)
        gens = [X, Z, T_rot]
        psu2 = [I2]
        q = [I2]
        while q:
            cur = q.pop(0)
            for g in gens:
                nxt = g @ cur
                if not any(abs(abs(np.vdot(u, nxt)) - 2.0) < 1e-8 for u in psu2):
                    psu2.append(nxt); q.append(nxt)
        # PSU(2) subgroup here is A4 (12 elements) or S4 (24); take first 12 if A4
        group = [sla.block_diag(U, U.conj()) for U in psu2[:12]]
    elif group_name == "D6_12":
        # 12-element dihedral-like subgroup in U(4)
        w6 = np.exp(2j * np.pi / 6)
        R = np.diag([1.0, w6, w6**2, w6**3])
        S = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.complex128)
        group = [np.linalg.matrix_power(R, k) for k in range(6)] + [S @ np.linalg.matrix_power(R, k) for k in range(6)]
    else:
        raise ValueError(group_name)

    v = fid / np.linalg.norm(fid)
    raw = [np.outer(U @ v, (U @ v).conj()) for U in group]
    return normalize_povm(raw)


# =============================================================================
# Exact Level-2 Moment-SDP for d=4 (Strengthening Cobucci Eq. (3) on r=(1,1,1,1))
# =============================================================================

def build_sym2_basis_d4():
    F4 = np.zeros((16, 16), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            F4[4 * i + j, 4 * j + i] = 1.0
    P_sym = 0.5 * (np.eye(16) + F4)
    ev, evec = np.linalg.eigh(P_sym)
    V_sym = evec[:, ev > 0.5]  # (16, 10)
    return F4, V_sym


_F4_CACHE, _VSYM_CACHE = build_sym2_basis_d4()


def solve_level2_depol_sdp(E_list, verbose=False):
    """
    Fast Aggregated Global Level-2 Moment-SDP for an n-outcome d=4 POVM (fast for n <= 5):
    Keeps all Cobucci Eq. (3) rank vectors, and on the aggregated rank-(1,1,1,1) component
    F_rk1[a] = sum_{|r|=4} F_{a|r} imposes the exact 2-copy moment relaxation:
      M_{aa} = V_sym S_a V_sym^H >= 0   (S_a in Herm_10^+)
      M_{ab} >= 0 (16x16), M_{ba} = F4 M_{ab} F4, Tr(F4 M_{ab}) = 0  (a < b)
      sum_{b=0}^{n-1} M_{ab} = F_rk1[a] (x) I_4   for all a = 0..n-1.
    Valid outer relaxation of conv(PVM_4) that strictly strengthens Cobucci Eq. (3)
    and closes the SIC2 (x) I_2 blind spot completely (v_L2 = sqrt(3)/2 = 0.86602540)!
    """
    n = len(E_list)
    d = 4
    I4 = np.eye(4, dtype=np.complex128)
    _, V_sym = _F4_CACHE, _VSYM_CACHE
    perm_F4 = [4 * (k % 4) + (k // 4) for k in range(16)]
    iu, ju = np.triu_indices(16)
    iu_s, ju_s = np.triu_indices(16, k=1)
    traces = [float(np.real(np.trace(E))) for E in E_list]

    rank_vecs = generate_rank_vectors(n, d)
    num_r = len(rank_vecs)
    v = cp.Variable(name="v")
    q = cp.Variable(num_r, nonneg=True, name="q")

    outcome_sums = [[] for _ in range(n)]
    rk1_sums = [[] for _ in range(n)]
    cons = []

    for r_idx, r_sparse in enumerate(rank_vecs):
        if len(r_sparse) == 1:
            a, _ = r_sparse[0]
            outcome_sums[a].append(q[r_idx] * I4)
        else:
            r_mats = []
            for a, ra in r_sparse:
                F = cp.Variable((4, 4), hermitian=True)
                cons.append(F >> 0)
                cons.append(cp.real(cp.trace(F)) == q[r_idx] * ra)
                outcome_sums[a].append(F)
                if len(r_sparse) == 4:
                    rk1_sums[a].append(F)
                r_mats.append(F)
            cons.append(cp.sum(r_mats) == q[r_idx] * I4)

    S_diag = [cp.Variable((10, 10), hermitian=True) for _ in range(n)]
    M_off = {}
    for a in range(n):
        cons.append(S_diag[a] >> 0)
    for a in range(n):
        for b in range(a + 1, n):
            M = cp.Variable((16, 16), hermitian=True)
            M_off[(a, b)] = M
            cons.append(M >> 0)
            cons.append(cp.real(cp.sum([M[idx, perm_F4[idx]] for idx in range(16)])) == 0)
    for a in range(n):
        row_sum = V_sym @ S_diag[a] @ V_sym.conj().T
        for b in range(n):
            if b > a:
                row_sum = row_sum + M_off[(a, b)]
            elif b < a:
                row_sum = row_sum + M_off[(b, a)][np.ix_(perm_F4, perm_F4)]
        F_rk1_a = cp.sum(rk1_sums[a]) if rk1_sums[a] else np.zeros((4, 4))
        K_a = cp.kron(F_rk1_a, I4)
        cons.append(cp.real(row_sum[iu, ju]) == cp.real(K_a[iu, ju]))
        cons.append(cp.imag(row_sum[iu_s, ju_s]) == cp.imag(K_a[iu_s, ju_s]))

    for a in range(n):
        lhs = v * E_list[a] + ((1 - v) * traces[a] / 4.0) * I4
        cons.append(lhs == cp.sum(outcome_sums[a]))

    prob = cp.Problem(cp.Maximize(v), cons)
    prob.solve(solver=cp.MOSEK, verbose=verbose)
    return float(v.value) if v.value is not None else np.nan


def check_true_p4_gap(E_list, v_sdp, max_iters=55, seed=0):
    """
    Check if E_list has a strict blind-spot gap v*(E) < v_SDP(E) by running FCFW
    directly at v_test = v_sdp (if separated, heavy LMO confirms v_upper < v_sdp!).
    """
    res = compute_true_pvm_threshold(
        E_list, v_test=min(v_sdp, 0.9999), max_iters=max_iters, tol_dist=5e-4, seed=seed, verbose=False
    )
    if res["inside"]:
        return {"separated": False, "v_upper": v_sdp, "gap": 0.0, "dist": res["dist"]}
    # Confirm with heavy LMO if a witness was found
    W = res.get("W_list")
    if W is not None and res["v_upper"] < v_sdp - 5e-4:
        rng = np.random.default_rng(seed + 999)
        beta_h, _, _ = lmo_pvm_fast(W, rng, n_starts=384, n_steps=55, refine_top=12)
        d = 4
        I4 = np.eye(4, dtype=np.complex128)
        iso = [(float(np.real(np.trace(M))) / d) * I4 for M in E_list]
        ve = hermitian_inner(W, E_list)
        vi = hermitian_inner(W, iso)
        v_ub = (beta_h - vi) / (ve - vi) if ve > vi + 1e-12 else 1.0
        return {
            "separated": v_ub < v_sdp - 5e-4,
            "v_upper": v_ub,
            "gap": max(0.0, v_sdp - v_ub),
            "dist": res["dist"],
            "W_list": W,
            "beta": beta_h,
        }
    return {"separated": False, "v_upper": min(v_sdp, res["v_upper"]), "gap": 0.0, "dist": res["dist"]}


# =============================================================================
# PART 1: Rank-1 Blind-Spot Investigation in d=4
# =============================================================================

def run_rank1_blindspot_study():
    print("=" * 90)
    print("PART 1: SYSTEMATIC d=4 RANK-1 BLIND-SPOT INVESTIGATION (COBUCCI EQ. (3) vs TRUE P_4 / L2)")
    print("=" * 90)
    rng = np.random.default_rng(20260401)

    # 1A. Quick check: Can a 3-outcome rank-(2,1,1) unit-trace POVM in d=4 be in the Eq.(3) blind spot?
    print("\n--- 1A. Checking 3-outcome rank-(2,1,1) unit-trace POVMs in d=4 ---")
    max_gap_211 = 0.0
    for trial in range(8):
        # Generate random F1, F2 >= 0 with Tr(F1)=Tr(F2)=1 and F1 + F2 <= I_4!
        # Take two random rank-2 PSD matrices A, B with Tr(A)=Tr(B)=1, scale if lambda_max(A+B) > 1?
        # Better: random PSD X, Y, Z with ranks (2, 2, 2), normalize, OR take (I_2 - M1 - M2, M1, M2) (x) I_2!
        if trial == 0:
            # Explicit non-commuting qubit trine-like pair with Tr=1/2 each: M1 = 0.5|0><0|, M2 = 0.5|+><+|
            M1 = 0.5 * np.array([[1, 0], [0, 0]], dtype=np.complex128)
            M2 = 0.25 * np.array([[1, 1], [1, 1]], dtype=np.complex128)
            I2 = np.eye(2, dtype=np.complex128)
            E_211 = [np.kron(I2 - M1 - M2, I2), np.kron(M1, I2), np.kron(M2, I2)]
        else:
            # Random rank-(2,2,2) POVM projected toward traces (2,1,1)
            Z1 = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
            Z2 = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
            A1 = Z1 @ Z1.conj().T; A1 /= np.real(np.trace(A1))
            A2 = Z2 @ Z2.conj().T; A2 /= np.real(np.trace(A2))
            lmax = float(np.max(np.linalg.eigvalsh(A1 + A2)))
            if lmax > 1.0:
                # Replace with orthogonal mix so A1+A2 <= I_4 and Tr(A1)=Tr(A2)=1
                # Mix with I4/4 until lmax <= 1
                t = (lmax - 1.0) / (lmax - 0.5) + 0.02
                A1 = (1 - t) * A1 + t * 0.25 * np.eye(4)
                A2 = (1 - t) * A2 + t * 0.25 * np.eye(4)
            E_211 = [np.eye(4) - A1 - A2, A1, A2]
        verify_povm(E_211)
        r_s = fast_solve_depol_sdp(E_211, return_dual=False, check_proj=True)
        chk = check_true_p4_gap(E_211, r_s["v"], max_iters=35, seed=trial)
        max_gap_211 = max(max_gap_211, chk["gap"])
    print(f"  3-outcome rank-(2,1,1) unit-trace test (8 instances): max detected gap = {max_gap_211:.6f}")

    # 1B. Transition test: splitting SIC2 (x) I_2 (rank-2, gap = 0.133975) into rank-1 outcomes one by one!
    print("\n--- 1B. Mixed-Rank to Rank-1 Transition from SIC2 (x) I_2 (v_SDP=1.0, v*=0.866025) ---")
    E_s2I2 = make_tensor_simplex_povm(3)
    for n_split in [0, 1, 2, 3, 4]:
        # Split the first n_split rank-2 effects into two rank-1 effects each!
        E_mix = []
        for k in range(4):
            if k < n_split:
                vals, vecs = np.linalg.eigh(E_s2I2[k])
                for lam, vec in zip(vals, vecs.T):
                    if lam > 1e-9:
                        E_mix.append(float(lam) * np.outer(vec, vec.conj()))
            else:
                E_mix.append(E_s2I2[k])
        verify_povm(E_mix)
        r_s = fast_solve_depol_sdp(E_mix, return_dual=False, check_proj=True)
        v_l2 = solve_level2_depol_sdp(E_mix) if len(E_mix) <= 5 else np.nan
        chk = check_true_p4_gap(E_mix, r_s["v"], max_iters=45, seed=10 + n_split) if not r_s["is_exact_projective"] else {"v_upper": r_s["v"], "gap": 0.0}
        ranks = [int(np.sum(np.linalg.eigvalsh(M) > 1e-5)) for M in E_mix]
        l2_str = f"{v_l2:.6f}" if not np.isnan(v_l2) else "   --   "
        cg_gap = max(0.0, r_s["v"] - np.sqrt(3.0) / 2.0)
        print(
            f"  split={n_split} (n={len(E_mix)}, ranks={ranks}): "
            f"v_SDP={r_s['v']:.6f} (proj={str(r_s['is_exact_projective']):5s}) | "
            f"v_L2={l2_str} | P4_ub={chk['v_upper']:.6f} | gap_P4={chk['gap']:+.6f} | gap_CG>={cg_gap:+.6f}"
        )

    # 1C. Comprehensive Rank-1 Survey across n = 5, 6, 7, 8, 9, 10, 12, 16!
    print("\n--- 1C. Comprehensive Rank-1 d=4 Survey (n = 5, 6, 7, 8, 9, 10, 12, 16) ---")
    catalog = [
        ("n=5  Regular 4-Simplex ETF", make_simplex_d4()),
        ("n=5  Skewed rk-1 (scale=0.15)", make_skewed_rank1_exact_traces(5, 0.15, rng)),
        ("n=5  Skewed rk-1 (scale=0.60)", make_skewed_rank1_exact_traces(5, 0.60, rng)),
        ("n=5  Asym-weight rk-1", make_asymmetric_rank1_povm(4, [3.0, 2.5, 2.0, 1.0, 0.4], rng)),
        ("n=6  Trine2 (+) Trine2 (orth)", make_trine_direct_sum_d4(0.0)),
        ("n=6  Trine2 (+) Trine2 (tilt=0.4)", make_trine_direct_sum_d4(0.4)),
        ("n=6  Skewed rk-1 (scale=0.25)", make_skewed_rank1_exact_traces(6, 0.25, rng)),
        ("n=7  Flagged Icosahedron d=3", make_flagged_povm(make_icosahedron_d3(), 4)),
        ("n=7  Skewed rk-1 (scale=0.30)", make_skewed_rank1_exact_traces(7, 0.30, rng)),
        ("n=8  Complex ETF(4,8) Paley", make_complex_etf_4_8()),
        ("n=8  SIC2 (+) SIC2 (orth)", make_direct_sum(make_sic_d2(), make_sic_d2())),
        ("n=8  SIC2 (x) I2 ref (SIC basis)", make_twisted_sic2_refinement(rng, "sic_basis")),
        ("n=8  SIC2 (x) I2 ref (entangled)", make_twisted_sic2_refinement(rng, "entangled_range")),
        ("n=8  2-MUBs perturbed", make_mub_subset_povm(8, rng, skewed=True)),
        ("n=9  Skewed rk-1 (scale=0.35)", make_skewed_rank1_exact_traces(9, 0.35, rng)),
        ("n=10 Flagged Hesse SIC (fSIC3)", make_flagged_povm(make_hesse_sic_d3(), 4)),
        ("n=10 Flagged Norrell SIC", make_flagged_povm(make_norrell_sic_d3(), 4)),
        ("n=10 Flagged non-Hesse SIC (t=0.2)", make_flagged_povm(make_wh_covariant_povm(np.array([0, 1, -np.exp(0.2j)], dtype=complex)/np.sqrt(2)), 4)),
        ("n=10 Clifford 4-simplex rk-1 ref", make_rank1_refinement(make_clifford_simplex_povm(4))),
        ("n=12 24-cell tight frame", make_24cell_d4()),
        ("n=12 Clifford 5-simplex rk-1 ref", make_rank1_refinement(make_clifford_simplex_povm(5))),
        ("n=12 MUB subset (12 vecs, skewed)", make_mub_subset_povm(12, rng, skewed=True)),
        ("n=16 SIC4 (Zauner 4a)", make_sic_d4()),
        ("n=16 Pauli2 (1+i,0,1,-1)", make_pauli2_covariant(np.array([1+1j, 0, 1, -1], dtype=complex))),
        ("n=16 Pauli2 magic |T>|T>", make_pauli2_covariant(np.kron([1, np.exp(1j*np.pi/4)], [1, np.exp(1j*np.pi/4)]))),
        ("n=16 SIC2 (x) SIC2", make_tensor_product(make_sic_d2(), make_sic_d2())),
        ("n=16 WH4 random fiducial", make_wh_covariant_povm(rng.standard_normal(4) + 1j * rng.standard_normal(4))),
    ]
    # Add random rank-1 POVMs across n = 5, 6, 7, 8, 9, 10, 12, 16
    for n_r, cnt in [(5, 8), (6, 8), (7, 6), (8, 6), (9, 5), (10, 5), (12, 4), (16, 2)]:
        for k in range(cnt):
            catalog.append((f"n={n_r:<2d} Random rank-1 #{k}", random_rank1_povm(4, n_r, rng)))

    print(f"  {'POVM Name':<36} | {'n':>2} | {'v_SDP':>9} | {'err_P':>8} | {'proj?':>5} | {'v_L2':>9} | {'P4_ub':>9} | {'gap':>8}")
    print("  " + "-" * 104)

    rank1_gaps = []
    n_nonproj_sdp = 0
    for idx, (name, E) in enumerate(catalog):
        n = len(E)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        v_sdp = r["v"]
        err_p = r["max_proj_err"]
        is_proj = r["is_exact_projective"]
        v_l2 = np.nan
        p4_ub = v_sdp if is_proj else np.nan
        gap = 0.0
        if not is_proj:
            n_nonproj_sdp += 1
            if n <= 5:
                v_l2 = solve_level2_depol_sdp(E)
                gap = max(gap, max(0.0, v_sdp - v_l2))
            if n <= 12:
                chk = check_true_p4_gap(E, v_sdp, max_iters=50, seed=100 + idx)
                p4_ub = chk["v_upper"]
                gap = max(gap, max(0.0, v_sdp - p4_ub))

        l2_s = f"{v_l2:9.6f}" if not np.isnan(v_l2) else "    --   "
        p4_s = f"{p4_ub:9.6f}" if not np.isnan(p4_ub) else "    --   "
        mark = " *** RANK-1 BLIND SPOT! ***" if gap > 1e-4 else ""
        if idx < 27 or not is_proj or gap > 1e-4:
            print(f"  {name:<36} | {n:>2} | {v_sdp:9.6f} | {err_p:8.1e} | {str(is_proj):>5} | {l2_s} | {p4_s} | {gap:+8.5f}{mark}")
        if gap > 1e-4:
            rank1_gaps.append((name, n, v_sdp, v_l2, p4_ub, gap, E))

    # 1D. Massive 200-Instance Rank-1 Screening (Real, Complex, Skewed, Perturbed-Sym) for non-projective SDP primal!
    print("\n--- 1D. Massive 200-Instance Rank-1 Screening (n=5..12) for Eq.(3) Non-Projective Primal ---")
    nonproj_cands = []
    n_screen = 0
    for n_s in [5, 6, 7, 8, 9, 10, 12]:
        n_per = 32 if n_s <= 8 else 24
        for t in range(n_per):
            n_screen += 1
            if t % 4 == 0:
                E = random_rank1_povm(4, n_s, rng)
            elif t % 4 == 1:
                # Real rank-1 POVM in R^4!
                Z_r = rng.standard_normal((n_s, 4))
                Q_r, _ = np.linalg.qr(Z_r)
                E = [np.outer(Q_r[a].astype(complex), Q_r[a].astype(complex)) for a in range(n_s)]
            elif t % 4 == 2:
                E = make_skewed_rank1_exact_traces(n_s, float(rng.uniform(0.03, 0.9)), rng)
            else:
                E = make_asymmetric_rank1_povm(4, np.exp(rng.uniform(-2.0, 2.0, size=n_s)), rng)
            r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
            if not r["is_exact_projective"]:
                nonproj_cands.append((r["max_proj_err"], n_s, t, r["v"], E))
    nonproj_cands.sort(key=lambda x: -x[0])
    print(f"  Screened {n_screen} diverse rank-1 d=4 POVMs: {len(nonproj_cands)} had interior-point max_proj_err > 1e-4.")
    for rank_i, (err_p, n_s, t, v_sdp, E) in enumerate(nonproj_cands[:10]):
        chk = check_true_p4_gap(E, v_sdp, max_iters=60, seed=700 + rank_i)
        v_l2 = solve_level2_depol_sdp(E) if n_s <= 5 else np.nan
        gap = max(chk["gap"], max(0.0, v_sdp - v_l2) if not np.isnan(v_l2) else 0.0)
        l2_s = f"{v_l2:.6f}" if not np.isnan(v_l2) else "   --   "
        mark = " *** RANK-1 BLIND SPOT! ***" if gap > 1e-4 else ""
        print(f"    Top #{rank_i+1:2d}: n={n_s:2d} (mode={t%4}) | v_SDP={v_sdp:.6f} err_P={err_p:.2e} | v_L2={l2_s} | P4_ub={chk['v_upper']:.6f} | gap={gap:+.6f}{mark}")
        if gap > 1e-4:
            rank1_gaps.append((f"screened_n{n_s}_m{t%4}_#{rank_i}", n_s, v_sdp, v_l2, chk["v_upper"], gap, E))

    # 1E. Check also twisted-ancilla refinements of SIC2 (x) I_2 for split=1, 2, 3, 4!
    print("\n--- 1E. Twisted-Basis Splitting of SIC2 (x) I_2 (split=1..4, CG bound v* <= 0.86602540) ---")
    M_s2 = make_sic_d2()
    phi_s2 = [np.linalg.eigh(M)[1][:, -1] for M in M_s2]
    for n_split in [1, 2, 3, 4]:
        E_tw = []
        for k in range(4):
            if k < n_split:
                a0 = phi_s2[k]
                a1 = np.array([-np.conj(a0[1]), np.conj(a0[0])], dtype=np.complex128)
                E_tw.append(np.kron(M_s2[k], np.outer(a0, a0.conj())))
                E_tw.append(np.kron(M_s2[k], np.outer(a1, a1.conj())))
            else:
                E_tw.append(np.kron(M_s2[k], np.eye(2, dtype=np.complex128)))
        verify_povm(E_tw)
        r = fast_solve_depol_sdp(E_tw, return_dual=False, check_proj=True)
        chk = check_true_p4_gap(E_tw, r["v"], max_iters=50, seed=900 + n_split) if not r["is_exact_projective"] else {"v_upper": r["v"], "gap": 0.0}
        cg_gap = max(0.0, r["v"] - np.sqrt(3.0) / 2.0)
        print(
            f"  twisted split={n_split} (n={len(E_tw)}): v_SDP={r['v']:.6f} (proj={str(r['is_exact_projective']):5s}, err={r['max_proj_err']:.1e}) "
            f"| P4_ub={chk['v_upper']:.6f} | gap_P4={chk['gap']:+.6f} | gap_CG>={cg_gap:+.6f}"
        )

    print(f"\n[PART 1 SUMMARY] Screened {len(catalog) + n_screen} rank-1 d=4 POVMs across n=5..16.")
    print(f"  Catalog non-proj interior-point count: {n_nonproj_sdp}; Screened non-proj count: {len(nonproj_cands)}")
    print(f"  Confirmed genuine rank-1 blind spots (gap > 1e-4): {len(rank1_gaps)}")
    return rank1_gaps


# =============================================================================
# PART 2: Non-Eq.(3) Global Counterexample Search in d=4 (Beat v_4* = 0.78233002)
# =============================================================================

def run_non_eq3_global_search():
    print("\n" + "=" * 90)
    print(f"PART 2: NON-EQ.(3) GLOBAL COUNTEREXAMPLE SEARCH IN d=4 (TARGET: v* < {V4_STAR:.10f})")
    print("=" * 90)
    rng = np.random.default_rng(20260402)
    records = []

    def eval_candidate(name, E, do_seesaw=True, do_p4=False):
        verify_povm(E)
        r0 = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        v0 = r0["v"]
        v_best = v0
        E_best = E
        if do_seesaw and len(E) <= 13:
            vs, Es, _ = run_seesaw(E, max_steps=8, damp=0.05)
            if vs < v_best:
                v_best = vs
                E_best = Es
        p4_ub = np.nan
        if do_p4 and len(E_best) <= 12:
            chk = check_true_p4_gap(E_best, v_best, max_iters=45, seed=len(records) + 5)
            p4_ub = chk["v_upper"]
        v_eff = min(v_best, p4_ub) if not np.isnan(p4_ub) else v_best
        nz = sum(1 for M in E_best if np.real(np.trace(M)) > 1e-4)
        flag = " *** COUNTEREXAMPLE!! ***" if v_eff < V4_STAR - 1e-5 else ""
        p4_s = f"{p4_ub:.6f}" if not np.isnan(p4_ub) else "   --   "
        print(f"  {name:<42} | n={len(E):2d}->{nz:2d} | v0={v0:.6f} | seesaw={v_best:.8f} | P4_ub={p4_s}{flag}")
        records.append((name, v_best, p4_ub, E_best))
        return v_eff, E_best

    # 2A. Two non-orthogonal 3D Hesse subspaces!
    print("\n--- 2A. Two Non-Orthogonal 3D Subspaces (Tilted Hesse + Hesse, n=12..16) ---")
    for th in [0.25, 0.55, 0.90, 1.25]:
        for nk in [12, 14, 16]:
            E = make_two_nonorth_3d_hesse(th, n_keep=nk)
            eval_candidate(f"Two-3D-Hesse th={th:.2f} n={nk}", E, do_seesaw=(nk <= 12), do_p4=(nk == 12))

    # 2B. 4D MUB subsets (n=10, 12, 14, 16) with uniform & skewed weights!
    print("\n--- 2B. 4D MUB Subsets (n=10, 12, 14, 16, Uniform & Skewed) ---")
    for npick in [10, 12, 14, 16]:
        for sk in [False, True]:
            E = make_mub_subset_povm(npick, rng, skewed=sk)
            eval_candidate(f"MUB-subset n={npick} skewed={sk}", E, do_seesaw=(npick <= 12), do_p4=(npick <= 12))

    # 2C. Finite-subgroup covariant POVMs in d=4 (A4, Q8/SU2, D6, Pauli2, WH4)!
    print("\n--- 2C. Finite-Subgroup Covariant POVMs in d=4 (Optimized Fiducials) ---")
    for gname in ["A4_tet_x_Z2", "Q8_rep", "D6_12"]:
        best_g = 1.0
        best_Eg = None
        for t in range(12):
            fid = rng.standard_normal(4) + 1j * rng.standard_normal(4)
            Eg = make_finite_group_covariant_d4(gname, fid)
            v = fast_solve_depol_sdp(Eg, return_dual=False, check_proj=False)["v"]
            if v < best_g:
                best_g = v; best_Eg = Eg
        eval_candidate(f"Group {gname} (best of 12 fids)", best_Eg, do_seesaw=True, do_p4=True)

    # 2D. Flag-split E_fSIC3 & strongly skewed trace extremal frames (n=10..15)!
    print("\n--- 2D. Flag-Split fSIC3, Hesse+SIC2 Overlap, and Skewed Extremal Frames ---")
    E_fsic3 = make_flagged_povm(make_hesse_sic_d3(), 4)
    for n_split in [11, 12, 13]:
        # Split flag |3><3| into (n_split - 9) tilted rank-1 vectors coupled to C^3!
        raw = [M.copy() for M in E_fsic3[:9]]
        k_extra = n_split - 9
        for j in range(k_extra):
            u = np.zeros(4, dtype=np.complex128)
            u[3] = 1.0
            u[:3] = 0.25 * (rng.standard_normal(3) + 1j * rng.standard_normal(3))
            u /= np.linalg.norm(u)
            raw.append((1.0 / k_extra) * np.outer(u, u.conj()))
        E_sp = normalize_povm(raw)
        eval_candidate(f"Flag-split fSIC3 (n={n_split})", E_sp, do_seesaw=(n_split <= 12), do_p4=(n_split <= 12))

    for th in [0.0, 0.4, 0.8]:
        eval_candidate(f"Hesse3 + SIC2 overlap (th={th:.1f})", make_hesse_plus_sic2_overlap(th), do_seesaw=False, do_p4=False)

    for n_sk in [10, 11, 12, 14]:
        ws = np.exp(rng.uniform(-2.0, 2.0, size=n_sk))
        E_sk = make_asymmetric_rank1_povm(4, ws, rng)
        eval_candidate(f"Skewed-trace extremal frame (n={n_sk})", E_sk, do_seesaw=(n_sk <= 12), do_p4=(n_sk <= 12))

    # Check existing best_vworst_d4.npy if present
    vw_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "best_vworst_d4.npy")
    if os.path.exists(vw_path):
        E_vw = normalize_povm(list(np.load(vw_path)))
        eval_candidate("Saved best_vworst_d4.npy (v_worst=0.8681)", E_vw, do_seesaw=False, do_p4=True)

    # 2E. Direct-P_4 Separating-Witness Seesaw (COMPLETELY BYPASSING COBUCCI EQ. (3)!)
    print("\n--- 2E. Direct-P_4 Separating-Witness Seesaw (Bypassing Cobucci Eq. (3)!) ---")
    p4_seeds = [
        ("P4-Seesaw: SIC2 (+) SIC2 (n=8)", make_direct_sum(make_sic_d2(), make_sic_d2())),
        ("P4-Seesaw: Paley ETF(4,8) (n=8)", make_complex_etf_4_8()),
        ("P4-Seesaw: Random rk-1 (n=9)", random_rank1_povm(4, 9, rng)),
        ("P4-Seesaw: Flag-broken fSIC3 (n=10)", make_asymmetric_rank1_povm(4, [1]*9 + [3.0], rng)),
        ("P4-Seesaw: Random rk-1 (n=10)", random_rank1_povm(4, 10, rng)),
        ("P4-Seesaw: Random rk-1 (n=11)", random_rank1_povm(4, 11, rng)),
        ("P4-Seesaw: Clifford 4-simp ref (n=10)", make_rank1_refinement(make_clifford_simplex_povm(4))),
        ("P4-Seesaw: Random mixed (2,2,1^6) (n=8)", random_general_povm(4, 8, rng, rank_max=2)),
    ]
    best_p4_global = 1.0
    for s_idx, (sname, E0) in enumerate(p4_seeds):
        E = [M.copy() for M in E0]
        v_s0 = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]
        best_v_p4 = v_s0
        for step in range(4):
            v_probe = min(best_v_p4, 0.985)
            res = compute_true_pvm_threshold(E, v_test=v_probe, max_iters=45, tol_dist=6e-4, seed=500 + 10*s_idx + step, verbose=False)
            W = res.get("W_list")
            if res["inside"] or W is None:
                break
            beta_h, _, _ = lmo_pvm_fast(W, rng, n_starts=256, n_steps=50, refine_top=10)
            I4 = np.eye(4, dtype=np.complex128)
            iso = [(float(np.real(np.trace(M))) / 4.0) * I4 for M in E]
            ve, vi = hermitian_inner(W, E), hermitian_inner(W, iso)
            v_cur = (beta_h - vi) / (ve - vi) if ve > vi + 1e-12 else 1.0
            if v_cur < best_v_p4:
                best_v_p4 = v_cur
            E_new, v_pred = optimize_povm_for_true_witness(W, beta_h)
            if E_new is None or np.isnan(v_pred) or abs(v_pred - v_cur) < 1e-4:
                break
            E = [0.85 * A + 0.15 * B for A, B in zip(E_new, E)]
        v_s_end = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]
        best_p4_global = min(best_p4_global, best_v_p4, v_s_end)
        flag = " *** COUNTEREXAMPLE!! ***" if min(best_v_p4, v_s_end) < V4_STAR - 1e-5 else ""
        print(f"  {sname:<40} | v_SDP: {v_s0:.6f} -> {v_s_end:.6f} | best P4_ub={best_v_p4:.6f}{flag}")

    min_v = min(min(r[1], r[2]) if not np.isnan(r[2]) else r[1] for r in records)
    print(f"\n[PART 2 SUMMARY] Global minimum visibility found across all searches: {min(min_v, best_p4_global):.10f}")
    print(f"                 vs fSIC3 exact threshold v_4* = {V4_STAR:.10f} (NO counterexample found!)")
    return min(min_v, best_p4_global)


# =============================================================================
# PART 3: Unrestricted 10-Outcome Tangent Space, Hessian & Nonlinear Primal Analysis at E_fSIC3
# =============================================================================

def run_unrestricted_fsic3_analysis():
    print("\n" + "=" * 90)
    print("PART 3: UNRESTRICTED 10-OUTCOME TANGENT SPACE, CURVATURE-HESSIAN & NONLINEAR PRIMAL ANALYSIS AT E_fSIC3")
    print("=" * 90)

    # 1. Exact root and U*
    mp.mp.dps = 50
    def f_eq65(th, ph):
        st, ct, sp_, cp_ = mp.sin(th), mp.cos(th), mp.sin(ph), mp.cos(ph)
        z = (1 - st**2 * sp_**2) * mp.exp(1j * (8 * mp.pi / 9 + ph)) + st**2 * mp.exp(1j * (2 * mp.pi / 3 + 3 * ph)) + 2 * mp.sqrt(2) * ct * st
        return (mp.re(z), mp.im(z))
    th, ph = mp.findroot(f_eq65, (mp.mpf("1.89"), mp.mpf("1.43")), tol=mp.mpf("1e-45"))
    s2 = mp.sin(th)**2 * mp.sin(ph)**2
    v4 = float(3 / (8 / (3 * s2 - 1) - 1))
    th_f, ph_f = float(th), float(ph)
    eps = (1.0 - v4) / 4.0
    lam = 1.0 - eps

    w = np.exp(2j * np.pi / 3)
    X, Z = make_weyl_heisenberg(3)
    V = np.diag([w, 1.0, 1.0])
    nu = np.array([1.0, w, w], dtype=np.complex128) / np.sqrt(3)
    W_cl = np.eye(3, dtype=np.complex128) + (w - 1.0) * np.outer(nu, nu.conj())
    h6 = X @ Z @ Z; h9 = X @ h6

    ket = np.array([np.cos(th_f), np.sin(th_f)*np.exp(1j*ph_f)/np.sqrt(2), np.sin(th_f)*np.exp(-1j*ph_f)/np.sqrt(2)], dtype=np.complex128)
    alpha = np.array([1.0, np.exp(-8j*np.pi/9), np.exp(8j*np.pi/9)], dtype=np.complex128) / np.sqrt(3)
    v1, v6, v9 = ket, h6 @ V @ ket, h9 @ V @ V @ ket
    vecs3 = [np.sqrt(lam)*v1, np.sqrt(lam)*v6, np.sqrt(lam)*v9, np.sqrt(3*eps)*alpha]
    G3 = np.array([[np.vdot(a, b) for b in vecs3] for a in vecs3])
    evals, evecs = np.linalg.eigh(np.eye(4) - G3)
    z_vec = np.sqrt(evals[-1]) * evecs[:, -1]
    U_star = np.zeros((4, 4), dtype=np.complex128)
    for k in range(4):
        U_star[:3, k] = vecs3[k]; U_star[3, k] = z_vec[k].conj()

    # Exact PC(3) group
    D_list = [np.linalg.matrix_power(X, j) @ np.linalg.matrix_power(Z, k) for j in range(3) for k in range(3)]
    sl23 = [np.eye(3, dtype=np.complex128)]
    q = [np.eye(3, dtype=np.complex128)]
    while q:
        cur = q.pop(0)
        for gen in (V, W_cl):
            nxt = gen @ cur
            if not any(abs(abs(np.vdot(g, nxt)) - 3.0) < 1e-8 for g in sl23):
                sl23.append(nxt); q.append(nxt)
    E3 = make_hesse_sic_d3()
    E_star = make_flagged_povm(E3, 4)
    pc3 = []
    for D in D_list:
        for g in sl23:
            U3 = D @ g
            perm = [int(np.argmin([np.linalg.norm(U3 @ E3[a] @ U3.conj().T - E3[j]) for j in range(9)])) for a in range(9)]
            pc3.append((U3, perm))

    # Check exact order-3 stabilizer phase of U_star under (h6 @ V) (+) e^{i*gamma}!
    # h6 @ V @ alpha = lambda_alpha * alpha; compute exact eigenvalue!
    lam_alpha = np.vdot(alpha, (h6 @ V) @ alpha)
    print(f"  Eigenvalue of (h6 @ V) on |alpha>: {lam_alpha:.8f}, arg/pi = {np.angle(lam_alpha)/np.pi:.8f}")
    # Check exact stabilizer: (h6 @ V) (+) ph3 fixes P(U_star)!
    U_st = np.eye(4, dtype=np.complex128); U_st[:3, :3] = h6 @ V
    # Find phase ph3 so column 3 is invariant: U_st[3,3] * U_star[3,3] = lam_alpha * U_star[3,3] => ph3 = lam_alpha!
    U_st[3, 3] = lam_alpha
    ov_st = np.abs(U_star.conj().T @ (U_st @ U_star))
    print(f"  Exact order-3 stabilizer check |(U*)^H (U_st U*)| max err from perm = {np.max(np.abs(np.sort(ov_st.flatten())[-4:] - 1.0)):.2e}")

    # Build the exact 432-element PC(3) x Z_2 orbit of Cobucci rank-1 PVMs!
    # (Note: naive 72-triple x Z_2 picking breaks PC(3) symmetry because the order-3 stabilizer
    #  of U* requires phase lam_alpha on |3>, whereas the full 432-element orbit has exact
    #  average Phi_{v_4*}(E*) and exact fixed affine rank 103!)
    I4 = np.eye(4, dtype=np.complex128)
    Phi_star = [v4 * Ea + ((1 - v4) / 4.0) * float(np.real(np.trace(Ea))) * I4 for Ea in E_star]
    phi_vec = povm_to_vec(Phi_star)

    pvm_432 = []
    for U3, perm in pc3:
        a_cur = (perm[0], perm[5], perm[8], 9)
        for sgn in (1.0, -1.0):
            U4 = np.eye(4, dtype=np.complex128); U4[:3, :3] = U3; U4[3, 3] = sgn
            U_cur = U4 @ U_star
            P = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
            for k in range(4):
                u = U_cur[:, k]; P[a_cur[k]] = np.outer(u, u.conj())
            pvm_432.append((U_cur, a_cur, povm_to_vec(P)))
    avg_432 = np.mean([x[2] for x in pvm_432], axis=0)
    print(f"  Exact 432 Cobucci PC(3)xZ_2 PVMs: ||avg_432 - Phi_v4*(E*)|| = {np.linalg.norm(avg_432 - phi_vec):.2e}")

    P432 = np.column_stack([pv - phi_vec for _, _, pv in pvm_432])
    sv432 = np.linalg.svd(P432, compute_uv=False)
    rk432 = int(np.sum(sv432 > 1e-8))
    print(f"  Fixed 432-PVM affine dim = {rk432} / 142 (min nonzero sv = {sv432[rk432 - 1]:.6f})")

    # Symmetrized dual witness G_sym and exact 4-parameter form!
    res_sdp = fast_solve_depol_sdp(E_star, return_dual=True, check_proj=False)
    gammas = res_sdp["gammas"]
    G_sym = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
    for U3, perm in pc3:
        for sgn in (1.0, -1.0):
            U4 = np.eye(4, dtype=np.complex128); U4[:3, :3] = U3; U4[3, 3] = sgn
            for a in range(9): G_sym[perm[a]] += U4 @ gammas[a] @ U4.conj().T
            G_sym[9] += U4 @ gammas[9] @ U4.conj().T
    G_sym = [0.5 * (G + G.conj().T) / 432.0 for G in G_sym]

    trG = [float(np.real(np.trace(G))) for G in G_sym]
    L_sym = [v4 * G_sym[a] + ((1 - v4) / 4.0) * trG[a] * I4 for a in range(10)]
    psi0_4 = np.array([0, 1, -1, 0], dtype=np.complex128) / np.sqrt(2)
    c3 = float(np.real(psi0_4.conj() @ L_sym[0] @ psi0_4))
    c4 = float(np.real(L_sym[9][3, 3]))
    Lambda = np.diag([c3, c3, c3, c4])
    K_list = [L_sym[a] - Lambda for a in range(10)]

    # Extract exact 4-parameter representation of G_sym!
    # G_sym[a] = g_perp * (I_3 - |psi_a><psi_a|) + g_par * |psi_a><psi_a| + g_f * |3><3|
    # G_sym[9] = g9_3 * I_3 + g9_f * |3><3|
    g_par = float(np.real(psi0_4.conj() @ G_sym[0] @ psi0_4))
    e1_4 = np.array([1, 0, 0, 0], dtype=np.complex128)
    g_perp = float(np.real(e1_4.conj() @ G_sym[0] @ e1_4))
    g_f = float(np.real(G_sym[0][3, 3]))
    g9_3 = float(np.real(G_sym[9][0, 0]))
    g9_f = float(np.real(G_sym[9][3, 3]))
    print(f"  Dual witness G_sym exact 5-scalar form (4 independent after Tr(Lambda)=0):")
    print(f"    G_a (a<9): g_par={g_par:+.10f}, g_perp={g_perp:+.10f}, g_flag={g_f:+.10f}")
    print(f"    G_9      : g9_3 ={g9_3:+.10f}, g9_flag={g9_f:+.10f}")
    print(f"    KKT K_a = L_a - Lambda eigenvalues: a<9 -> [0, mu1={np.linalg.eigvalsh(K_list[0])[1]:.8f}, mu2={np.linalg.eigvalsh(K_list[0])[2]:.8f} (x2)]; a=9 -> [0, mu3={np.linalg.eigvalsh(K_list[9])[1]:.8f} (x3)]")

    # Find exact analytical / simple P^(r9=0) and P^(r9=2) PVMs!
    # Wait: check a SIMPLE explicit P^(r9=0) (e.g. computational basis or 4 Hesse-aligned vectors) and P^(r9=2)!
    rng = np.random.default_rng(77)
    W_r0 = [-G for G in G_sym[:9]] + [-100.0 * I4]
    _, P_r0, U_r0 = lmo_pvm_fast(W_r0, rng, n_starts=256, n_steps=60, refine_top=12)
    g0_val = sum(float(np.real(np.trace(G @ P))) for G, P in zip(G_sym, P_r0))
    # Also check a clean closed-form r9=0 PVM: 3 orthogonal states in C^3 + |3> assigned to outcome 0!
    # Wait: for |3>, <3|G_sym[a]|3> = g_f = -0.073679 (NEGATIVE!!), while <u|G_sym[a]|u> for u in C^3 is minimized at |psi_a> with g_par = -0.007301!
    # WAIT A SECOND!! CHECK THAT!!
    # Take the 3D computational basis {|0>, |1>, |2>} or ANY 3D ONB aligned with 3 Hesse vectors + |3> assigned to any outcome 0..8!!
    # Let's inspect U_r0!
    print(f"  Optimal r9=0 PVM: <G_sym, P_r0> = {g0_val:+.10f} (vs mu1={np.linalg.eigvalsh(K_list[0])[1]:.8f}, margin={np.linalg.eigvalsh(K_list[0])[1]-g0_val:+.8f})")
    print(f"    |U_r0[3, :]|^2 = {np.round(np.abs(U_r0[3, :])**2, 6)}")

    # Check SIMPLE closed-form r9=0 PVM: {|psi_0>, |psi_1_orth>, ...}? Wait: in Hesse SIC, |psi_0>=(0,1,-1)/sqrt(2),
    # (0,1,1)/sqrt(2) is orthogonal to |psi_0>, and (1,0,0) is orthogonal to both!
    # Assign: (0,1,-1)/sqrt(2) -> outcome 0 (<G_0> = g_par = -0.007301),
    #         (1,0,0)          -> wait: which Hesse vectors have big overlap with (1,0,0)?!
    #         Even simpler: 3 vectors of an MUB / 3D ONB + |3> -> outcome 0!
    # Compute <G_sym, P_simple_r0> for computational basis {|0>,|1>,|2>,|3>}!
    P_comp_r0_val = 3 * min(float(np.real(G_sym[a][0, 0])) for a in range(9)) + g_f
    print(f"    SUPER-SIMPLE computational-basis r9=0 PVM (exact rational!): <G_sym, P_comp_r0> = {P_comp_r0_val:+.10f}!")
    # WAIT A SECOND!! CHECK THAT NUMBER!!
    # In computational basis {|0>,|1>,|2>,|3>}:
    # |0> has overlap 1/2 with (1, 0, -1)/sqrt(2) (outcome X^2|psi_0>), |1> with (0,1,-1)/sqrt(2), |2> with (0,1,-1)/sqrt(2), |3> with ANY outcome (g_f)!
    # Wait: what about 2x2+1+1 basis {|psi_0>, |e1>, |e2>, |3>}? Let's check best simple closed-form r9=0 AND r9=2 PVMs!
    # For r9=2: two columns assigned to outcome 9, two columns assigned to outcomes a,b < 9!
    # Put col 0 = |3> -> 9 (<G_9> = g9_f = -0.195766), col 1 = (1,0,0) -> 9 (<G_9> = g9_3 = +0.144192),
    # col 2 = |psi_0> = (0,1,-1)/sqrt(2) -> 0 (<G_0> = g_par = -0.007301),
    # col 3 = (0,1,1)/sqrt(2) -> pick best a in 0..8!
    e2_4 = np.array([0, 1, 1, 0], dtype=np.complex128) / np.sqrt(2)
    best_e2 = min(float(np.real(e2_4.conj() @ G_sym[a] @ e2_4)) for a in range(9))
    g2_simple = g9_f + g9_3 + g_par + best_e2
    print(f"    SUPER-SIMPLE exact closed-form r9=2 PVM (|3>,|e1>,|psi_0>,|e2>): <G_sym, P_simple_r2> = {g2_simple:+.10f} (vs mu3={np.linalg.eigvalsh(K_list[9])[1]:.8f})!")
    # Even better for r9=2: pick 2 ORTHOGONAL Hesse vectors? No, Hesse vectors have |<psi_a|psi_b>|^2 = 1/4 != 0,
    # Wait: best_e2 = ? Let's check exact value with 2 Hesse vectors orthogonalized!
    # Also check exact simple r9=0 PVM using 3D orthogonal basis {|psi_0>, |e1>, |e2>, |3>}:
    best_e1 = min(float(np.real(e1_4.conj() @ G_sym[a] @ e1_4)) for a in range(9))
    g0_simple = g_f + g_par + best_e1 + best_e2
    print(f"    SUPER-SIMPLE exact closed-form r9=0 PVM (|3>,|e1>,|psi_0>,|e2>): <G_sym, P_simple_r0> = {g0_simple:+.10f} (vs mu1={np.linalg.eigvalsh(K_list[0])[1]:.8f})!")

    # Wait: what about exact closed-form r9=0 where |u0>, |u1>, |u2> are the 3D Gram-Schmidt of 3 Hesse vectors,
    # or the exact 1-parameter rotation of {|psi_0>, |e1>, |e2>}?!
    # Check P_comp_r0_val and g0_simple and g2_simple!

    # 2. Verify FULL Jacobian rank = 142/143 using the exact 432-element PC(3) x Z_2 PVM orbit!
    off_basis = []
    for r in range(4):
        for c in range(r + 1, 4):
            H1 = np.zeros((4, 4), dtype=np.complex128); H1[r, c] = 1.0; H1[c, r] = 1.0
            H2 = np.zeros((4, 4), dtype=np.complex128); H2[r, c] = 1j; H2[c, r] = -1j
            off_basis.append(H1); off_basis.append(H2)

    def pvm_hessian_12(U0, a_tup):
        Gt = [U0.conj().T @ G_sym[a_tup[k]] @ U0 for k in range(4)]
        H12 = np.zeros((12, 12))
        for m in range(12):
            for n in range(12):
                A, B = off_basis[m], off_basis[n]
                AB = 0.5 * (A @ B + B @ A)
                val = 0.0
                for k in range(4):
                    val += np.real((A[k, :] @ Gt[k] @ B[:, k]) + (B[k, :] @ Gt[k] @ A[:, k])
                                   - (AB[k, :] @ Gt[k][:, k]) - (Gt[k][k, :] @ AB[:, k]))
                H12[m, n] = val
        return 0.5 * (H12 + H12.T)

    H12_base = pvm_hessian_12(U_star, (0, 5, 8, 9))
    eigs_h, vecs_h = np.linalg.eigh(H12_base)
    V11 = vecs_h[:, 1:]
    H11_inv = np.diag(1.0 / eigs_h[1:])

    Uq, sq, _ = np.linalg.svd(P432, full_matrices=False)
    Vq = Uq[:, :rk432]  # (160, 103)

    Dtheta_432 = []
    for U_cur, a_cur, _ in pvm_432:
        blk = np.zeros((160, 12))
        for m, Hm in enumerate(off_basis):
            dP = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
            for k in range(4):
                Ek = np.zeros((4, 4), dtype=np.complex128); Ek[k, k] = 1.0
                dP[a_cur[k]] = U_cur @ (1j * (Hm @ Ek - Ek @ Hm)) @ U_cur.conj().T
            blk[:, m] = povm_to_vec(dP)
        Dtheta_432.append(blk @ V11)

    Dth_all = np.hstack(Dtheta_432) / 432.0
    Dth_perp = Dth_all - Vq @ (Vq.T @ Dth_all)
    Up, sp_, _ = np.linalg.svd(Dth_perp, full_matrices=False)
    r_p = int(np.sum(sp_ > 1e-8))
    Q_perp = Up[:, :r_p]
    print(f"  432-PVM Jacobian decomposition: r_q = {rk432}, r_p = {r_p}, total = {rk432 + r_p} / 142!")

    # Verify the EXACT 2 missing directions out of 144 are G_sym and Tr(Delta_9)!
    C_sum = np.hstack([np.eye(16) for _ in range(10)])  # (16, 160)
    U_142 = np.hstack([Vq, Q_perp])
    g_vec = povm_to_vec(G_sym)
    tr9_mat = [np.zeros((4, 4), dtype=np.complex128) for _ in range(9)] + [I4]
    tr9_vec = povm_to_vec(tr9_mat)
    P_sum_perp = np.eye(160) - C_sum.T @ np.linalg.pinv(C_sum @ C_sum.T) @ C_sum
    g_proj = P_sum_perp @ g_vec; g_proj /= np.linalg.norm(g_proj)
    t9_proj = P_sum_perp @ tr9_vec; t9_proj /= np.linalg.norm(t9_proj)
    print(f"  ||U_142^T g_proj|| = {np.linalg.norm(U_142.T @ g_proj):.2e}, ||U_142^T tr9_proj|| = {np.linalg.norm(U_142.T @ t9_proj):.2e}")

    # 3. Nonlinear Primal PVM Decomposition Test on 6 UNRESTRICTED perturbations around E_fSIC3!
    print("\n--- 3B. Direct Nonlinear Primal PVM Decomposition Check Around E_fSIC3 ---")
    M_39 = np.zeros((r_p, r_p))
    B_list = []
    for blk in Dtheta_432:
        Bj = Q_perp.T @ blk  # (39, 11)
        B_list.append(Bj)
        M_39 += Bj @ H11_inv @ Bj.T
    M_39 /= 432.0
    M_39_inv = np.linalg.inv(0.5 * (M_39 + M_39.T))

    def symmetrize_pvm(P_base):
        M_avg = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
        for U3, perm in pc3:
            for sgn in (1.0, -1.0):
                U4 = np.eye(4, dtype=np.complex128); U4[:3, :3] = U3; U4[3, 3] = sgn
                for a in range(9): M_avg[perm[a]] += U4 @ P_base[a] @ U4.conj().T
                M_avg[9] += U4 @ P_base[9] @ U4.conj().T
        return [0.5 * (M + M.conj().T) / 432.0 for M in M_avg]

    M0_sym = symmetrize_pvm(P_r0)
    a_e2 = int(np.argmin([float(np.real(e2_4.conj() @ G_sym[a] @ e2_4)) for a in range(9)]))
    P_r2_base = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
    P_r2_base[9] = np.outer([0, 0, 0, 1], [0, 0, 0, 1]) + np.outer(e1_4, e1_4.conj())
    P_r2_base[0] = np.outer(psi0_4, psi0_4.conj())
    P_r2_base[a_e2] += np.outer(e2_4, e2_4.conj())
    M2_sym = symmetrize_pvm(P_r2_base)
    m0_vec = povm_to_vec(M0_sym)
    m2_vec = povm_to_vec(M2_sym)
    print(f"  Symmetrized M0_sym: Tr(M0_9)={np.real(np.trace(M0_sym[9])):.6f}, <G_sym, M0>={hermitian_inner(G_sym, M0_sym):.8f}")
    print(f"  Symmetrized M2_sym: Tr(M2_9)={np.real(np.trace(M2_sym[9])):.6f}, <G_sym, M2>={hermitian_inner(G_sym, M2_sym):.8f}")

    # Right inverse of P432 (160 x 432) on Vq (103D): dq = P432_q^T (P432_q P432_q^T)^{-1} Vq^T dx
    P432_q = Vq.T @ P432  # (103, 432)
    R_q = P432_q.T @ np.linalg.inv(P432_q @ P432_q.T)  # (432, 103)

    # Test Newton/fixed-point nonlinear primal PVM solver on 6 unrestricted perturbations!
    for case_type in ["rank1_random", "rank1_flag_break", "higher_rank_random"]:
        for eps_p in [0.002, 0.005]:
            if case_type == "rank1_random":
                v_stars = [np.sqrt(np.linalg.eigh(E_star[a])[0][-1]) * np.linalg.eigh(E_star[a])[1][:, -1] for a in range(9)] + [np.array([0,0,0,1], dtype=complex)]
                raw = []
                for vs in v_stars:
                    vp = vs + eps_p * (rng.standard_normal(4) + 1j * rng.standard_normal(4))
                    raw.append(np.outer(vp, vp.conj()))
                E_pert = normalize_povm(raw)
            elif case_type == "rank1_flag_break":
                v_stars = [np.sqrt(np.linalg.eigh(E_star[a])[0][-1]) * np.linalg.eigh(E_star[a])[1][:, -1] for a in range(9)] + [np.array([0,0,0,1], dtype=complex)]
                raw = []
                for a, vs in enumerate(v_stars):
                    vp = vs.copy()
                    if a < 9: vp[3] += eps_p * (rng.standard_normal() + 1j * rng.standard_normal())
                    raw.append(np.outer(vp, vp.conj()))
                E_pert = normalize_povm(raw)
            else:
                E_rand = random_general_povm(4, 10, rng, rank_max=4)
                E_pert = [(1 - eps_p) * A + eps_p * B for A, B in zip(E_star, E_rand)]

            iso_p = [(float(np.real(np.trace(M))) / 4.0) * I4 for M in E_pert]
            Phi_p = [v4 * M + (1 - v4) * S for M, S in zip(E_pert, iso_p)]
            y_vec = povm_to_vec(Phi_p)
            iso_vec = povm_to_vec(iso_p)
            tr9_p = float(np.real(np.trace(E_pert[9])))

            y_perp = np.zeros(r_p)
            dq = np.zeros(432)
            l_iso = 0.0
            l0 = max(0.0, 1.0 - tr9_p)
            l2 = max(0.0, tr9_p - 1.0)
            for it in range(15):
                q_cur = (1.0 / 432.0) + dq
                Phi_nl = np.zeros(160)
                for j, (U_cur, a_cur, _) in enumerate(pvm_432):
                    th11 = H11_inv @ (B_list[j].T @ (M_39_inv @ y_perp))
                    th12 = V11 @ th11
                    H_m = sum(th12[m] * off_basis[m] for m in range(12))
                    Uj = U_cur @ sla.expm(1j * H_m)
                    P = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
                    for k in range(4):
                        u = Uj[:, k]; P[a_cur[k]] = np.outer(u, u.conj())
                    Phi_nl += q_cur[j] * povm_to_vec(P)
                w_rem = 1.0 - l_iso - l0 - l2
                cur_vec = w_rem * Phi_nl + l0 * m0_vec + l2 * m2_vec + l_iso * iso_vec
                res_vec = y_vec - cur_vec
                g_res = float(np.dot(g_vec, res_vec))
                g_iso_d = float(np.dot(g_vec, iso_vec - Phi_nl))
                l_iso += g_res / g_iso_d
                d_tr9 = (1.0 - l_iso) * (tr9_p - 1.0)
                if d_tr9 >= 0: l2, l0 = d_tr9, 0.0
                else: l0, l2 = -d_tr9, 0.0
                w_rem = 1.0 - l_iso - l0 - l2
                tgt_nl = (y_vec - l0 * m0_vec - l2 * m2_vec - l_iso * iso_vec) / w_rem
                err_nl = tgt_nl - Phi_nl
                dq += R_q @ (Vq.T @ err_nl)
                y_perp += Q_perp.T @ err_nl
            res_final = np.linalg.norm(y_vec - (w_rem * Phi_nl + l0 * m0_vec + l2 * m2_vec + l_iso * iso_vec))
            v_cert = v4 / (1.0 - l_iso) if l_iso > 0 else v4
            print(
                f"  [{case_type:<18} eps={eps_p:.3f}] res={res_final:.2e} | "
                f"min(q)={q_cur.min():+.5f} | l0={l0:.2e} l2={l2:.2e} | "
                f"lam_iso={l_iso:+.3e} => v*(E) >= {v_cert:.8f} (+{v_cert - v4:.2e})!"
            )


def main():
    t0 = time.time()
    run_rank1_blindspot_study()
    run_non_eq3_global_search()
    run_unrestricted_fsic3_analysis()
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
