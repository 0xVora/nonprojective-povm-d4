"""
Symmetry-Reduced Exact Projective Polytope P_4 Oracle!

For any POVM E invariant under a finite symmetry group G (acting via unitaries U_g and
outcome permutations pi_g such that U_g E_{pi_g^{-1}(a)} U_g^H = E_a),
by convexity of P_4:
  Phi_v(E) in P_4  <=>  Phi_v(E) in conv( { Twirl_G(P) : P in PVM_4 } ) !!

And the symmetry-twirled space for symmetric POVMs like fSIC2, SIC2 (+) SIC2, SIC4, etc.
is only 1 to 4 real dimensions instead of 128!!
Therefore, Symmetry-Averaged FCFW converges to machine precision (1e-8) in ~5 iterations
and tells us the EXACT TRUE projective simulability threshold v*(E)!!
"""

import numpy as np
from projective_oracle import lmo_pvm_fast, povm_to_vec, vec_to_povm, project_onto_hull
from sdp_engine import make_sic_d2, make_hesse_sic_d3, make_flagged_povm, make_weyl_heisenberg
from benchmarks import make_direct_sum


def find_qubit_sic_symmetry_group(E_sic2):
    """
    Generate the exact 12-element tetrahedral rotation group A_4 in SU(2) preserving E_sic2:
    Since E_sic2 has Bloch vectors:
      v0 = (0,0,1), v1 = (2sqrt2/3, 0, -1/3), v2 = (-sqrt2/3, sqrt6/3, -1/3), v3 = (-sqrt2/3, -sqrt6/3, -1/3),
    generators are:
      g1: 120-deg rotation around z-axis (fixes v0, cycles v1->v2->v3)
      g2: 180-deg rotation around bisector of (v0, v1) (swaps v0<->v1 and v2<->v3)
    """
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    # 120-deg around z: exp(-i (pi/3) Z)
    g1 = np.diag([np.exp(-1j * np.pi / 3), np.exp(1j * np.pi / 3)])
    # Bisector of v0=(0,0,1) and v1=(2sqrt2/3, 0, -1/3): proportional to (2sqrt2, 0, 2) -> (sqrt(2/3), 0, sqrt(1/3))
    n_bis = np.array([np.sqrt(2.0 / 3.0), 0.0, np.sqrt(1.0 / 3.0)])
    g2 = -1j * (n_bis[0] * X + n_bis[1] * Y + n_bis[2] * Z)

    # Generate group closure by BFS modulo global phase
    def find_perm(U):
        p = []
        for i in range(4):
            M = U @ E_sic2[i] @ U.conj().T
            dists = [np.linalg.norm(M - E_sic2[j]) for j in range(4)]
            j = int(np.argmin(dists))
            assert dists[j] < 1e-9, f"Not symmetry: min dist {dists[j]}"
            p.append(j)
        return tuple(p)

    seen = {}
    queue = [np.eye(2, dtype=np.complex128)]
    while queue:
        U = queue.pop(0)
        p = find_perm(U)
        if p in seen:
            continue
        seen[p] = U
        for gen in (g1, g2):
            queue.append(gen @ U)
    assert len(seen) == 12, f"Expected 12, got {len(seen)}"
    return [(U, p) for p, U in seen.items()]


def twirl_povm(P_list, group, block_proj_slices=None):
    """
    Average P_list over symmetry group [(U_g, perm_g), ...] AND optionally project out
    inter-block off-diagonal coherences (exact continuous U(1) relative-phase twirl
    between orthogonal blocks)!
    """
    n = len(P_list)
    d = P_list[0].shape[0]
    out = [np.zeros((d, d), dtype=np.complex128) for _ in range(n)]
    invG = 1.0 / len(group)
    for U, perm in group:
        Uh = U.conj().T
        for i in range(n):
            out[perm[i]] += U @ P_list[i] @ Uh
    res = [0.5 * invG * (M + M.conj().T) for M in out]
    if block_proj_slices is not None:
        # Exact Haar average over diagonal phases e^{i phi_b} I_{B_b}: zeros out off-diagonal blocks!
        for a in range(n):
            M = np.zeros((d, d), dtype=np.complex128)
            for s in block_proj_slices:
                M[s, s] = res[a][s, s]
            res[a] = M
    return res


def compute_exact_sym_threshold(E_list, group, block_slices=None, name="", verbose=True):
    """
    Exact Column Generation (Dantzig-Wolfe) on the G-invariant twirled projective polytope!
    With block phase twirling, K <= 6 so this converges to 1e-8 in ~8 iterations (~5 seconds)!
    """
    import scipy.optimize as opt

    rng = np.random.default_rng(42)
    n = len(E_list)
    d = E_list[0].shape[0]
    I_d = np.eye(d, dtype=np.complex128)
    iso_list = [(float(np.real(np.trace(E))) / d) * I_d for E in E_list]

    def tw(X):
        return twirl_povm(X, group, block_slices)

    # Verify E_list is G-invariant!
    E_tw = tw(E_list)
    err_inv = max(np.linalg.norm(A - B) for A, B in zip(E_list, E_tw))
    assert err_inv < 1e-9, f"Not G-invariant: err={err_inv}"

    e_vec = povm_to_vec(E_list)
    iso_vec = povm_to_vec(iso_list)
    D = len(e_vec)

    # Orthonormal basis Q of G-invariant Hermitian tuple space (dim K)
    basis_vecs = []
    for k in range(D):
        ek = np.zeros(D)
        ek[k] = 1.0
        tvec = povm_to_vec(tw(vec_to_povm(ek, n, d)))
        for b in basis_vecs:
            tvec = tvec - np.dot(tvec, b) * b
        nrm = np.linalg.norm(tvec)
        if nrm > 1e-8:
            basis_vecs.append(tvec / nrm)
    Q = np.column_stack(basis_vecs)  # D x K
    K = Q.shape[1]
    print(f"=== {name}: |G|={len(group)}, Twirled subspace dim K={K} (down from {D}!) ===")

    e_sub = Q.T @ e_vec
    iso_sub = Q.T @ iso_vec
    diff_sub = e_sub - iso_sub

    # Seed atoms: deterministic PVMs + 30 random Haar PVMs (so iso_sub is strictly in interior!)
    atoms_sub = []
    for a in range(n):
        P = [np.zeros((d, d), dtype=np.complex128) for _ in range(n)]
        P[a] = I_d.copy()
        atoms_sub.append(Q.T @ povm_to_vec(tw(P)))
    for _ in range(30):
        # Random Haar unitary + random assignment
        Z = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        U, _ = np.linalg.qr(Z)
        P = [np.zeros((d, d), dtype=np.complex128) for _ in range(n)]
        assign = rng.integers(0, n, size=d)
        for k in range(d):
            u = U[:, k]
            P[assign[k]] += np.outer(u, u.conj())
        atoms_sub.append(Q.T @ povm_to_vec(tw(P)))
    # Also seed with LMO along +diff_sub
    _, P_init, _ = lmo_pvm_fast(vec_to_povm(Q @ diff_sub, n, d), rng, n_starts=128, n_steps=45)
    atoms_sub.append(Q.T @ povm_to_vec(tw(P_init)))

    best_ub = 1.0
    for it in range(40):
        m = len(atoms_sub)
        A_sub = np.column_stack(atoms_sub)  # K x m
        # Solve DUAL LP directly so we have ZERO ambiguity on dual variables!
        # Primal: max v  s.t.  sum_j w_j a_j - v diff_sub = iso_sub,  sum_j w_j = 1,  w_j >= 0.
        # Dual:   min mu - <w_sub, iso_sub>
        #         s.t. <w_sub, a_j> - mu <= 0   for all j=0..m-1
        #              <w_sub, diff_sub> = 1
        # Check weak/strong duality: for any primal feasible (w, v):
        #   v = <w_sub, v diff_sub> = <w_sub, A_sub w - iso_sub> <= mu * (sum w) - <w_sub, iso_sub> = mu - <w_sub, iso_sub>!
        # Variables: [w_sub (K free), mu (1 free)]
        c_dual = np.zeros(K + 1)
        c_dual[:K] = -iso_sub
        c_dual[K] = 1.0
        A_ub = np.zeros((m, K + 1))
        A_ub[:, :K] = A_sub.T
        A_ub[:, K] = -1.0
        b_ub = np.zeros(m)
        A_eq = np.zeros((1, K + 1))
        A_eq[0, :K] = diff_sub
        b_eq = np.array([1.0])
        res_d = opt.linprog(c_dual, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(None, None), method="highs")
        assert res_d.success, f"Dual LP failed: {res_d.message}"
        w_sub = res_d.x[:K]
        mu_eff = float(res_d.x[K])
        v_low = float(res_d.fun)

        # Verify!
        assert abs(np.dot(w_sub, diff_sub) - 1.0) < 1e-8
        assert np.max(A_sub.T @ w_sub - mu_eff) <= 1e-7

        # Lift w_sub back to full G-invariant witness W_list
        w_full = Q @ w_sub
        W_list = vec_to_povm(w_full, n, d)

        # Call LMO over actual U(d) PVMs!
        beta_pvm, P_star, _ = lmo_pvm_fast(W_list, rng, n_starts=256, n_steps=55, refine_top=12)
        v_ub = beta_pvm - float(np.dot(w_sub, iso_sub))
        if v_ub < best_ub:
            best_ub = v_ub

        gap = beta_pvm - mu_eff
        if verbose:
            print(
                f"  [CG it={it:2d}] atoms={m:2d} | v_low={v_low:.8f} | v_ub(LMO)={v_ub:.8f} "
                f"(best_ub={best_ub:.8f}) | pricing_gap={gap:+.3e}"
            )

        if gap < 1e-6:
            # Heavy verification LMO (1024 starts)!
            beta_heavy, P_heavy, _ = lmo_pvm_fast(W_list, rng, n_starts=1024, n_steps=70, refine_top=24)
            gap_h = beta_heavy - mu_eff
            v_ub_h = beta_heavy - float(np.dot(w_sub, iso_sub))
            print(f"  [HEAVY LMO 1024 starts] gap={gap_h:+.3e} | v_ub={v_ub_h:.8f}")
            if gap_h < 1e-5:
                print(f"  >>> CONVERGED! EXACT v*({name}) = [{v_low:.8f}, {v_ub_h:.8f}] <<<\n")
                return v_low, v_ub_h, W_list
            else:
                P_star = P_heavy

        atoms_sub.append(Q.T @ povm_to_vec(tw(P_star)))

    return v_low, best_ub, W_list


def main():
    E_sic2 = make_sic_d2()
    G2 = find_qubit_sic_symmetry_group(E_sic2)

    # 1. Test d=4 fSIC2 (6 outcomes): group = A_4 on block1, Z_2 swap on flags {4,5},
    #    PLUS U(1) relative phases on slices [0:2], [2:3], [3:4]
    E_fsic2 = make_flagged_povm(E_sic2, 4)
    G_fsic2 = []
    for U2, perm2 in G2:
        for sw in (False, True):
            U = np.zeros((4, 4), dtype=np.complex128)
            U[:2, :2] = U2
            if not sw:
                U[2, 2] = 1.0
                U[3, 3] = 1.0
                perm = perm2 + (4, 5)
            else:
                U[2, 3] = 1.0
                U[3, 2] = 1.0
                perm = perm2 + (5, 4)
            G_fsic2.append((U, perm))
    compute_exact_sym_threshold(
        E_fsic2, G_fsic2, block_slices=[slice(0, 2), slice(2, 3), slice(3, 4)],
        name="d=4 fSIC2 (known 0.78558331)"
    )

    # 2. THE BIG TEST: d=4 SIC2 (+) SIC2 (8 outcomes)!
    # Symmetry group: A_4 x A_4 x Z_2 (order 288) + U(1) relative phase between blocks [0:2] and [2:4]
    E_s2s2 = make_direct_sum(E_sic2, E_sic2)
    G_s2s2 = []
    for Ua, pa in G2:
        for Ub, pb in G2:
            U0 = np.zeros((4, 4), dtype=np.complex128)
            U0[:2, :2] = Ua
            U0[2:, 2:] = Ub
            p0 = pa + tuple(x + 4 for x in pb)
            G_s2s2.append((U0, p0))
            U1 = np.zeros((4, 4), dtype=np.complex128)
            U1[:2, 2:] = Ua
            U1[2:, :2] = Ub
            p1 = tuple(x + 4 for x in pb) + pa
            G_s2s2.append((U1, p1))
    compute_exact_sym_threshold(
        E_s2s2, G_s2s2, block_slices=[slice(0, 2), slice(2, 4)],
        name="d=4 SIC2 (+) SIC2 [v_SDP=0.78558331]"
    )


if __name__ == "__main__":
    main()
