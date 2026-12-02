"""
CRITICAL HYPOTHESIS TEST: Does Cobucci Eq.(3) have a STRICT GAP (v* < v_SDP) on
Flagged 3D POVMs (t != 0, non-Hesse 3D SICs, or non-SIC 3D WH POVMs) that drops
BELOW fSIC3 = 0.78233002?!

Recall:
  - At t=0 (Flagged Hesse SIC), Cobucci Appendix E.2 proved v* == v_SDP == 0.78233002
    using the special 216-element Clifford symmetry of Hesse SIC.
  - For t != 0 (e.g. generic 3D SICs or non-SIC 3D WH POVMs), that Clifford symmetry
    is BROKEN! Cobucci Eq.(3) STILL returns proj?=False (non-projective unit-trace
    4-outcome blocks!).
  - Does v*(Flagged WH3(fid)) drop strictly below v_SDP, and potentially BELOW 0.78233002?!

We use our exact symmetry-reduced Column Generation on P_4 with the 9-element WH_3 group
(plus Z_3 Zauner / U(1) block phase twirl between C^3 and |3>), reducing 160D -> ~10-20D!
"""

import numpy as np
from sdp_engine import make_weyl_heisenberg, make_wh_covariant_povm, make_flagged_povm, verify_povm
from mosek_fast_sdp import fast_solve_depol_sdp
from sym_projective_oracle import compute_exact_sym_threshold


def make_wh3_flagged_group():
    """
    Build the exact 9-element Weyl-Heisenberg group WH_3 acting on C^3 (+) C:
      U_{a,b} = (X^a Z^b) (+) 1
    acting on the 9 WH3 outcomes (indexed c*3 + d for X^c Z^d |fid>) plus flag outcome 9.
    Note: (X^a Z^b)(X^c Z^d) = phase * X^{(a+c)%3} Z^{(b+d)%3}.
    """
    X3, Z3 = make_weyl_heisenberg(3)
    group = []
    for a in range(3):
        for b in range(3):
            D = np.linalg.matrix_power(X3, a) @ np.linalg.matrix_power(Z3, b)
            U = np.eye(4, dtype=np.complex128)
            U[:3, :3] = D
            perm = []
            for c in range(3):
                for d in range(3):
                    perm.append(((a + c) % 3) * 3 + ((b + d) % 3))
            perm.append(9)
            group.append((U, tuple(perm)))
    return group


def make_wh3_zauner_flagged_group(fid):
    """
    Include any additional order-3 Zauner/cyclic symmetries that preserve `fid` up to phase!
    For fid = (0, 1, -e^{it})/sqrt(2), the cyclic permutation matrix C = [[0,1,0],[0,0,1],[1,0,0]]?
    Actually the Zauner unitary Z_u (order 3) preserves EVERY fiducial in the 3D SIC family!
    Let's check standard order-3 Clifford unitary F_zauner and parity P_sym automatically!
    """
    base = make_wh3_flagged_group()
    E3 = make_wh_covariant_povm(fid)
    E4 = make_flagged_povm(E3, 4)

    # Candidate extra 3x3 Clifford unitaries (Zauner, V, W, etc.)
    w = np.exp(2j * np.pi / 3)
    # Standard qutrit Zauner matrix: U_Z (order 3), plus V = diag(w, 1, 1), F (DFT)
    F3 = np.array([[1, 1, 1], [1, w, w**2], [1, w**2, w]], dtype=np.complex128) / np.sqrt(3)
    P_swap = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
    S_phase = np.diag([1, w, w])  # note S_phase @ (0,1,-e^{it}) = (0, w, -w e^{it}) = w * fid!
    # Also check Zauner matrix U_Z = F3 @ diag(1, w, 1)? Let's test small Clifford subgroup!
    # Generate all 3x3 symmetries of E3 among products of {X, Z, F3, P_swap, diag(1,w,w), diag(1,1,w), diag(w,1,1)}
    X3, Z3 = make_weyl_heisenberg(3)
    gens = [X3, Z3, F3, P_swap, np.diag([1, w, w]), np.diag([w, 1, 1]), np.diag([1, 1, w]), np.diag([1, w, w**2])]

    def find_perm3(U3):
        p = []
        for i in range(9):
            M = U3 @ E3[i] @ U3.conj().T
            dists = [np.linalg.norm(M - E3[j]) for j in range(9)]
            j = int(np.argmin(dists))
            if dists[j] > 1e-8:
                return None
            p.append(j)
        if len(set(p)) != 9:
            return None
        return tuple(p)

    # Filter valid generators
    valid_gens = [g for g in gens if find_perm3(g) is not None]
    seen = {}
    queue = [np.eye(3, dtype=np.complex128)]
    while queue:
        U3 = queue.pop(0)
        p = find_perm3(U3)
        if p is None or p in seen:
            continue
        seen[p] = U3
        if len(seen) >= 216:
            break
        for g in valid_gens:
            queue.append(g @ U3)

    out = []
    for p, U3 in seen.items():
        U4 = np.eye(4, dtype=np.complex128)
        U4[:3, :3] = U3
        out.append((U4, p + (9,)))
    return out


def main():
    test_cases = [
        ("Flagged Hesse SIC (t=0, known 0.78233002)", np.array([0, 1, -1], dtype=np.complex128) / np.sqrt(2)),
        ("Flagged 3D SIC (t=0.05)", np.array([0, 1, -np.exp(0.05j)], dtype=np.complex128) / np.sqrt(2)),
        ("Flagged 3D SIC (t=0.1745, 3a)", np.array([0, 1, -np.exp(0.1745329j)], dtype=np.complex128) / np.sqrt(2)),
        ("Flagged Norrell SIC (t=pi/3)", np.array([0, 1, 1], dtype=np.complex128) / np.sqrt(2)),
        # Also test a non-SIC 3D WH fiducial!
        ("Flagged WH3 (1, 0.7, -0.7)", np.array([1.0, 0.7, -0.7], dtype=np.complex128)),
    ]

    for name, fid in test_cases:
        E3 = make_wh_covariant_povm(fid)
        E4 = make_flagged_povm(E3, 4)
        verify_povm(E4)
        r_sdp = fast_solve_depol_sdp(E4, return_dual=False, check_proj=True)
        G = make_wh3_zauner_flagged_group(fid)
        print(f"\n>>> {name}: v_SDP = {r_sdp['v']:.8f} (proj?={r_sdp['is_exact_projective']}), |G|={len(G)}")
        v_low, v_ub, _ = compute_exact_sym_threshold(
            E4, G, block_slices=[slice(0, 3), slice(3, 4)], name=name, verbose=True
        )
        print(f"    COMPARISON: v_SDP={r_sdp['v']:.8f} vs TRUE v*=[{v_low:.8f}, {v_ub:.8f}] | GAP={r_sdp['v'] - v_ub:+.6f}")
        if v_ub < 0.78233002 - 1e-5:
            print(f"    *** HUGE DISCOVERY!! TRUE v* BEATS fSIC3 (0.78233002)!! ***")


if __name__ == "__main__":
    main()
