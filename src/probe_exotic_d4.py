"""
Deep Targeted Probe of Exotic & Blind-Spot d=4 POVM Families!

1. 2-Qubit Pauli-Covariant 16-outcome POVMs (G = {I,X,Y,Z}^{x2}, completely distinct from WH_4!)
   Optimize fiducial |psi> in C^4 (both product, entangled, magic, random) via Powell/Nelder-Mead + seesaw!
2. Weyl-Heisenberg (Z_4 x Z_4) Covariant 16-outcome POVMs (non-SIC fiducials!)
3. Overlapping / Non-orthogonal Subspace POVMs:
   - Two overlapping 3D Hesse SICs in C^4 (e.g., 18-outcome or merged)
   - Tilted / coupled Flagged Hesse SIC (mixing |3> into 3D Hesse vectors!)
   - Asymmetric-weight Flagged Hesse SIC & 2D+2D non-orthogonal SIC2 + SIC2
   - 3D Hesse + 2D SIC2 sharing 1 dimension (13 outcomes)!
4. Complex Equiangular / Tight Frames in C^4 (n=5, 6, 7, 8, 9, 10, 12)
5. BLIND SPOT OF COBUCCI EQ. (3):
   Construct genuine 4-outcome unit-trace NON-PROJECTIVE extremal POVMs in d=4
   (for which Cobucci Eq. (3) returns v_SDP = 1.000000!!) and measure their TRUE
   projective simulability v*(E) using our exact P_4 oracle!!
"""

import time
import numpy as np
import scipy.optimize as opt
from mosek_fast_sdp import fast_solve_depol_sdp
from sdp_engine import (
    make_sic_d2,
    make_hesse_sic_d3,
    make_wh_covariant_povm,
    make_flagged_povm,
    verify_povm,
)
from projective_oracle import compute_true_pvm_threshold

TARGET = 0.78233002


def make_pauli2_covariant(fid: np.ndarray):
    """16-outcome 2-qubit Pauli-covariant POVM: E_{ab} = (1/4) (sigma_a x sigma_b) |fid><fid| (sigma_a x sigma_b)."""
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    ps = [I, X, Y, Z]
    v = fid / np.linalg.norm(fid)
    rho = np.outer(v, v.conj())
    E = []
    for A in ps:
        for B in ps:
            P = np.kron(A, B)
            E.append(0.25 * (P @ rho @ P.conj().T))
    return E


def make_hesse_plus_sic2_overlap(theta=0.0):
    """
    13-outcome POVM in C^4 combining:
      - 3D Hesse SIC on span{|0>,|1>,|2>} with weight w1
      - 2D SIC2 on span{|2>,|3>} (sharing |2>!) with weight w2
    Normalized via S^{-1/2} E_a S^{-1/2}!
    """
    E_h = make_hesse_sic_d3()
    E_s = make_sic_d2()
    raw = []
    for M in E_h:
        A = np.zeros((4, 4), dtype=np.complex128)
        A[:3, :3] = M
        raw.append(A)
    for M in E_s:
        A = np.zeros((4, 4), dtype=np.complex128)
        A[2:, 2:] = M
        raw.append(A)
    # Apply optional rotation U(theta) on second block
    if abs(theta) > 1e-12:
        c, s = np.cos(theta), np.sin(theta)
        U = np.eye(4, dtype=np.complex128)
        U[1, 1] = c; U[1, 3] = -s
        U[3, 1] = s; U[3, 3] = c
        for k in range(9, 13):
            raw[k] = U @ raw[k] @ U.conj().T
    S = sum(raw)
    vals, vecs = np.linalg.eigh(S)
    Sis = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.conj().T
    return [0.5 * (Sis @ M @ Sis + (Sis @ M @ Sis).conj().T) for M in raw]


def make_unit_trace_nonproj_d4(alpha=0.5, phi=0.0):
    """
    Construct a genuine 4-outcome unit-trace NON-PROJECTIVE extremal POVM in d=4!
    Method (D'Ariano et al. 2005 / Haapasalo et al. 2012):
      Take 4 rank-2 matrices E_a = 0.5 * (|u_a><u_a| + |v_a><v_a|) summing to I_4,
      with Tr(E_a) = 1, where {E_a} are NOT pairwise orthogonal (so NOT projective)
      and linearly independent / extremal!
    Explicit simple family on C^4 = C^2 x C^2:
      Take the 4 qubit SIC2 effects M_a (Tr(M_a)=1/2, rank-1 on C^2) and pair each with
      an orthogonal-ish or rotated rank-1 effect in another 2D space:
      Wait: E_a = M_a (+) M'_a has Tr(E_a) = 1, rank 2, sum_a E_a = I_4!
      Notice: M_a (+) M'_a is a 4-outcome POVM on C^4 with Tr(E_a) = 1!
      For Cobucci Eq. (3), r=(1,1,1,1) trivially takes F_{a|r} = E_a => v_SDP = 1.000000!!
      YET E_a = M_a (+) M'_a is NOT projectively simulable (if it were, restricting to block 1
      would simulate SIC2 with 4 outcomes, wait: SIC2 has v* = sqrt(2/3) = 0.8165!!)!
    WHOA!! STOP AND CHECK THAT!!
      If E_a = M_a^(1) (+) M_a^(2) (4 outcomes in d=4, rank-2 each, Tr(E_a) = 1):
      - Cobucci Eq. (3) gives v_SDP(E) = 1.00000000 (COMPLETELY BLIND!!)!
      - What is its TRUE projective simulability threshold v*(E)??
        Any projective simulation of Phi_v(E) restricted to block 1 must simulate
        v M_a + ((1-v)/4) I_2 = v M_a + ((1-v)/2) (I_2 / 2)??
        Wait: Tr(E_a) = 1, so Phi_v(E_a) = v (M_a (+) M'_a) + ((1-v)/4) I_4!
        On block 1, that's v M_a + ((1-v)/4) I_2 = v M_a + (1-v) * (Tr(M_a)/2) I_2!
        Wait: for block 1 alone, that's JUST Phi_v^{(d=2)}(M_a) which has v* = sqrt(2/3) = 0.8165!
        Wait: in d=4, projective measurements CAN entangle block 1 and block 2!
        So what IS v*(M_a (+) M'_a) when M'_a = M_a vs M'_a = M_a^* (conjugate) vs M'_a = U M_a U^H??
    """
    E_s2 = make_sic_d2()
    # Conjugate / rotated second copy
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    out = []
    for a in range(4):
        M1 = E_s2[a]
        if phi == 0.0:
            M2 = M1.copy()
        elif phi == 1.0:
            # Anti-aligned (spin-flipped: Y M1^* Y = (1/2)I - M1)
            M2 = 0.5 * np.eye(2, dtype=np.complex128) - M1
        else:
            # Permuted / rotated
            M2 = E_s2[(a + 1) % 4]
        E = np.zeros((4, 4), dtype=np.complex128)
        E[:2, :2] = M1
        E[2:, 2:] = M2
        out.append(E)
    return out


def make_nonproj_rank2_twisted(theta=0.6):
    """
    A genuinely 4D-entangled 4-outcome unit-trace POVM (rank-2 each, Tr=1, sum=I_4):
    Start from E_a = M_a (+) (0.5 I - M_a), or conjugate by an entangling unitary on half.
    Even better: take a random 4-outcome unit-trace POVM by normalizing 4 rank-2 matrices
    via Sinkhorn / exact projection onto {Tr(E_a)=1, sum E_a = I_4}!
    """
    # Take 4 Bell-like rotated projectors or take E_a = 0.5 * P_a + 0.5 * Q_a where P_a, Q_a are two MUBs?
    # No, 0.5 P_a + 0.5 Q_a IS a mixture of two PVMs!
    # Instead, E_a = M_a^(SIC2) (+) (0.5 I - M_a^(SIC2)) is NOT a mixture of PVMs!
    # Wait: let's also try E_a = U (M_a (+) M_a^perp) U^H? Unitary conjugation preserves v*!
    # What about 6-outcome, 8-outcome, 9-outcome rank-2 or mixed-rank POVMs whose blocks have Tr=1?
    pass


def main():
    rng = np.random.default_rng(777)

    print("=== 1. PROBING 2-QUBIT PAULI-COVARIANT 16-OUTCOME POVMs ===")
    # Test special fiducials + 8 random fiducials
    special_fids = {
        "product |0>|0>": np.array([1, 0, 0, 0], dtype=np.complex128),
        "magic |T>|T>": np.kron(
            np.array([1, np.exp(1j * np.pi / 4)]) / np.sqrt(2),
            np.array([1, np.exp(1j * np.pi / 4)]) / np.sqrt(2),
        ),
        "Hoggar-like (1+i, 0, 1, -1)": np.array([1 + 1j, 0, 1, -1], dtype=np.complex128),
        "Hoggar exact (1, i, 0, 0)? no: (1+i, 1, 0, 1)": np.array([1 + 1j, 1, 0, 1], dtype=np.complex128),
        "entangled magic (1, 0, 0, exp(i pi/4))": np.array([1, 0, 0, np.exp(1j * np.pi / 4)], dtype=np.complex128),
        "3D-embedded Hesse fid (0, 1, -1, 0)": np.array([0, 1, -1, 0], dtype=np.complex128),
        "asymmetric (1, 0.5i, 0.3, 0.1+0.2i)": np.array([1, 0.5j, 0.3, 0.1 + 0.2j], dtype=np.complex128),
    }
    for name, fid in special_fids.items():
        E = make_pauli2_covariant(fid)
        verify_povm(E)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"  Pauli2 [{name:<40}]: v_SDP={r['v']:.8f} proj?={r['is_exact_projective']}")

    for k in range(6):
        fid = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        E = make_pauli2_covariant(fid)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"  Pauli2 [random #{k:<31}]: v_SDP={r['v']:.8f} proj?={r['is_exact_projective']}")

    print("\n=== 2. PROBING WEYL-HEISENBERG (Z4 x Z4) NON-SIC 16-OUTCOME POVMs ===")
    for k in range(6):
        fid = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        E = make_wh_covariant_povm(fid)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"  WH4    [random #{k:<31}]: v_SDP={r['v']:.8f} proj?={r['is_exact_projective']}")

    print("\n=== 3. PROBING OVERLAPPING SUBSPACE POVMs (Hesse3 + SIC2, 13 outcomes) ===")
    for th in [0.0, 0.3, 0.7, 1.2]:
        E = make_hesse_plus_sic2_overlap(theta=th)
        verify_povm(E)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"  Hesse3 + SIC2 overlap (theta={th:.1f}): v_SDP={r['v']:.8f} proj?={r['is_exact_projective']}")

    print("\n=== 4. PROBING COBUCCI EQ. (3) BLIND SPOT: 4-OUTCOME UNIT-TRACE NON-PROJECTIVE POVMs ===")
    for label, phi in [("SIC2 (+) SIC2_same (4 outcomes, rank 2)", 0.0),
                       ("SIC2 (+) SIC2_anti (4 outcomes, rank 2)", 1.0),
                       ("SIC2 (+) SIC2_perm (4 outcomes, rank 2)", 2.0)]:
        E = make_unit_trace_nonproj_d4(phi=phi)
        verify_povm(E)
        r_sdp = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"\n  [{label}]")
        print(f"    Cobucci Eq. (3) SDP says: v_SDP = {r_sdp['v']:.8f} (is_proj={r_sdp['is_exact_projective']}) <-- BLIND SPOT!")
        # Now check TRUE projective simulability at v = 0.99, 0.90, 0.82!
        for vt in [0.99, 0.90, 0.85, 0.81]:
            r_true = compute_true_pvm_threshold(E, v_test=vt, max_iters=45, verbose=False)
            print(
                f"    TRUE P_4 check at v={vt:.2f}: inside={r_true['inside']} "
                f"dist={r_true['dist']:.5f} best_v_ub={r_true['v_upper']:.6f}"
            )
            if r_true["inside"]:
                break


if __name__ == "__main__":
    main()
