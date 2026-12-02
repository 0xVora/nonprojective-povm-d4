"""
Direct-P_4 Blind-Spot Exploration & True-Polytope Seesaw in d = 4!

We discovered that Cobucci et al. (PRL 2026) Eq. (3) is STRICTLY LOOSE (has a blind spot)
on rank-2 / mixed-rank d=4 POVMs (e.g., SIC2 (x) I_2 has v_SDP = 1.000000 vs true v* = sqrt(3)/2 = 0.866025).

Here we:
1. Test the Clifford/Dirac rank-2 polytope family in C^4:
     E_a = (1/n) * (I_4 + sum_{mu=1}^5 w_{a,mu} gamma_mu),   sum_a w_a = 0, ||w_a|| = 1
   for:
   - n=3 equilateral triangle in R^2 (3-outcome rank-(2,2,2))
   - n=4 tetrahedron in R^3 (using gamma_1,2,3 AND using X(x)I, Y(x)I, Z(x)I)
   - n=5 regular 4-simplex in R^4 (gamma_1..4, genuinely non-product!)
   - n=6 regular 5-simplex in R^5 (gamma_1..5, maximal equiclinic 2-planes in C^4!)
   - n=4 non-product random/equiclinic rank-(2,2,2,2) POVMs
   - n=5, 6, 7, 8, 9, 10 mixed-rank extremal POVMs (rank-3 + rank-1, rank-2 + rank-1)
2. Run a DIRECT-P_4 SEESAW (true projective polytope Column Generation/FCFW witness ->
   exact Charnes-Cooper fractional SDP POVM update!) that can discover witnesses and POVMs
   completely invisible to Cobucci Eq. (3)!!
"""

import os
import time
import numpy as np
from mosek_fast_sdp import fast_solve_depol_sdp, fast_optimize_povm_for_witness
from projective_oracle import compute_true_pvm_threshold, lmo_pvm_fast, hermitian_inner
from sdp_engine import make_sic_d2, make_hesse_sic_d3, make_flagged_povm, verify_povm


def get_dirac_gammas():
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g1 = np.kron(X, I2)
    g2 = np.kron(Y, I2)
    g3 = np.kron(Z, X)
    g4 = np.kron(Z, Y)
    g5 = np.kron(Z, Z)
    gammas = [g1, g2, g3, g4, g5]
    # Sanity check anticommutation
    for i in range(5):
        for j in range(5):
            ac = gammas[i] @ gammas[j] + gammas[j] @ gammas[i]
            expected = 2.0 * np.eye(4) if i == j else np.zeros((4, 4))
            assert np.linalg.norm(ac - expected) < 1e-12
    return gammas


def regular_simplex_vertices(k: int):
    """Return k+1 unit vectors in R^k with pairwise inner product -1/k and sum = 0."""
    # Standard construction via QR / Helmert matrix
    V = np.zeros((k + 1, k), dtype=np.float64)
    for i in range(k):
        # Set column i
        val = np.sqrt(1.0 - np.sum(V[i, :i] ** 2))
        V[i, i] = val
        for j in range(i + 1, k + 1):
            V[j, i] = (-1.0 / k - np.dot(V[i, :i], V[j, :i])) / val
    # Verify
    G = V @ V.T
    expected = (1.0 + 1.0 / k) * np.eye(k + 1) - (1.0 / k) * np.ones((k + 1, k + 1))
    assert np.linalg.norm(G - expected) < 1e-11
    assert np.linalg.norm(np.sum(V, axis=0)) < 1e-11
    return V


def make_clifford_simplex_povm(k: int):
    """k+1 rank-2 projectors in C^4 from regular k-simplex in R^k (k in {2,3,4,5})."""
    gammas = get_dirac_gammas()[:k]
    V = regular_simplex_vertices(k)
    n = k + 1
    I4 = np.eye(4, dtype=np.complex128)
    E = []
    for a in range(n):
        R = sum(V[a, mu] * gammas[mu] for mu in range(k))
        Pi = 0.5 * (I4 + R)
        E.append((2.0 / n) * Pi)
    verify_povm(E)
    return E


def make_tensor_simplex_povm(k: int):
    """Regular k-simplex in (X,Y,Z) (x) I_2 (k=2 trine (x) I_2, k=3 SIC2 (x) I_2)."""
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis = [np.kron(X, I2), np.kron(Y, I2), np.kron(Z, I2)][:k]
    V = regular_simplex_vertices(k)
    n = k + 1
    I4 = np.eye(4, dtype=np.complex128)
    E = []
    for a in range(n):
        R = sum(V[a, mu] * paulis[mu] for mu in range(k))
        E.append((1.0 / n) * (I4 + R))
    verify_povm(E)
    return E


def make_random_rank_tuple_povm(d: int, ranks, rng):
    """Build random POVM with exact rank tuple `ranks`."""
    A_list = []
    for r in ranks:
        Z = rng.standard_normal((d, r)) + 1j * rng.standard_normal((d, r))
        A_list.append(Z @ Z.conj().T)
    S = sum(A_list)
    vals, vecs = np.linalg.eigh(S)
    S_is = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.conj().T
    E = [0.5 * (S_is @ A @ S_is + (S_is @ A @ S_is).conj().T) for A in A_list]
    verify_povm(E)
    return E


def estimate_true_v_star(E_list, v_sdp, max_iters=70, seed=0):
    """
    Quickly bracket true v*(E) by testing v_test below v_sdp via FCFW.
    First tests v_test = min(v_sdp - 0.002, 0.995) to detect any blind-spot gap!
    """
    v_probe = min(v_sdp - 0.002, 0.995) if v_sdp > 0.998 else v_sdp
    res = compute_true_pvm_threshold(E_list, v_test=v_probe, max_iters=max_iters, tol_dist=5e-4, seed=seed, verbose=False)
    if res["inside"]:
        return v_probe, v_sdp, None, None
    v_ub = res["v_upper"]
    W = res["W_list"]
    beta = res["beta_pvm"]
    # If separated, probe slightly below v_ub to get tight bracket
    if v_ub < v_probe - 1e-3 and v_ub > 0.5:
        res2 = compute_true_pvm_threshold(E_list, v_test=max(0.5, v_ub - 0.005), max_iters=max_iters, tol_dist=5e-4, seed=seed + 1, verbose=False)
        if res2["inside"]:
            return v_ub - 0.005, v_ub, W, beta
        else:
            return None, min(v_ub, res2["v_upper"]), res2["W_list"] or W, res2["beta_pvm"] if res2["W_list"] else beta
    return None, v_ub, W, beta


def optimize_povm_for_true_witness(W_list, beta_pvm):
    """
    Exact Charnes-Cooper fractional SDP minimizing
      v_W(E) = (beta_pvm - <W, iso(E)>) / (<W, E> - <W, iso(E)>)
    subject to E_a >= 0, sum_a E_a = I_d!

    WAIT: Note that fast_optimize_povm_for_witness(gammas) solves:
      min Tr(sum_a gammas[a] E_a) / ... with the Cobucci normalization!
    Here let's write the exact Charnes-Cooper transformation for general (W_list, beta_pvm):
      Let iso(E)_a = (Tr(E_a)/d) * I_d, so
        <W, iso(E)> = sum_a (Tr(W_a)/d) * Tr(E_a).
      Define c_a = Tr(W_a) / d.
      Numerator:   N(E) = beta_pvm - sum_a c_a Tr(E_a)
      Denominator: D(E) = sum_a Tr((W_a - c_a I_d) E_a)
      We want min_{E POVM} N(E) / D(E) (over E with D(E) > 0).
      Set t = 1 / D(E) > 0 and F_a = t * E_a >= 0!
      Then:
        sum_a F_a = t * I_d,
        sum_a Tr((W_a - c_a I_d) F_a) = 1,
        Objective: min beta_pvm * t - sum_a c_a Tr(F_a)!!
    THAT IS A SINGLE TINY 10ms MOSEK SDP!!
    """
    import mosek
    n = len(W_list)
    d = W_list[0].shape[0]
    d2 = d * d
    dim2 = 2 * d
    I_d = np.eye(d, dtype=np.complex128)
    c_vals = [float(np.real(np.trace(W))) / d for W in W_list]
    W_traceless = [0.5 * ((W - c * I_d) + (W - c * I_d).conj().T) for W, c in zip(W_list, c_vals)]

    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            # 1 scalar var: t >= 0
            task.appendvars(1)
            task.putvarbound(0, mosek.boundkey.lo, 0.0, np.inf)
            task.putcj(0, float(beta_pvm))

            # n PSD matrix vars F_a (2d x 2d real symmetric J-form)
            task.appendbarvars([dim2] * n)

            # Constraints:
            # 0..d2-1: sum_a F_a - t * I_d = 0
            # d2:      sum_a Tr(W_traceless[a] F_a) = 1
            task.appendcons(d2 + 1)

            sym_comp = []
            for p in range(d):
                sym_comp.append(task.appendsparsesymmat(dim2, [p, p + d], [p, p + d], [0.5, 0.5]))
            for p in range(d):
                for q in range(p + 1, d):
                    sym_comp.append(task.appendsparsesymmat(dim2, [q, q + d], [p, p + d], [0.25, 0.25]))
            for p in range(d):
                for q in range(p + 1, d):
                    sym_comp.append(task.appendsparsesymmat(dim2, [p + d, q + d], [q, p], [0.25, -0.25]))

            for k in range(d2):
                for a in range(n):
                    task.putbaraij(k, a, [sym_comp[k]], [1.0])
                if k < d:
                    task.putaij(k, 0, -1.0)
            task.putconboundslice(0, d2, [mosek.boundkey.fx] * d2, [0.0] * d2, [0.0] * d2)

            # Normalization constraint d2: sum_a Tr(W_traceless[a] F_a) = 1
            for a in range(n):
                G = W_traceless[a]
                GR, GI = np.real(G), np.imag(G)
                MG = 0.5 * np.block([[GR, -GI], [GI, GR]])
                rl, cl, vl = [], [], []
                for col in range(dim2):
                    for row in range(col, dim2):
                        if abs(MG[row, col]) > 1e-15:
                            rl.append(row); cl.append(col); vl.append(float(MG[row, col]))
                if rl:
                    mid = task.appendsparsesymmat(dim2, rl, cl, vl)
                    task.putbaraij(d2, a, [mid], [1.0])
            task.putconbound(d2, mosek.boundkey.fx, 1.0, 1.0)

            # Objective: beta_pvm * t - sum_a c_a * Tr(F_a)
            # Note Tr(F_a) = 0.5 * Tr(M_a)
            sym_tr = task.appendsparsesymmat(dim2, list(range(dim2)), list(range(dim2)), [0.5] * dim2)
            for a in range(n):
                if abs(c_vals[a]) > 1e-15:
                    task.putbarcj(a, [sym_tr], [-c_vals[a]])

            task.putobjsense(mosek.objsense.minimize)
            task.optimize()
            if task.getsolsta(mosek.soltype.itr) != mosek.solsta.optimal:
                return None, np.nan
            t_val = float(task.getxx(mosek.soltype.itr)[0])
            obj_val = float(task.getprimalobj(mosek.soltype.itr))
            if t_val <= 1e-12:
                return None, np.nan
            out = []
            for a in range(n):
                barx = task.getbarxj(mosek.soltype.itr, a)
                M = np.zeros((dim2, dim2), dtype=np.float64)
                k = 0
                for col in range(dim2):
                    for row in range(col, dim2):
                        M[row, col] = barx[k]; M[col, row] = barx[k]; k += 1
                A = 0.5 * (M[:d, :d] + M[d:, d:])
                B = 0.5 * (M[d:, :d] - M[:d, d:])
                E_a = 0.5 * ((A + 1j * B) + (A + 1j * B).conj().T) / t_val
                out.append(E_a)
            return out, obj_val


def run_direct_p4_seesaw(name, E_init, n_outer=5, max_fcfw=60, seed=0):
    """
    Direct-P_4 Seesaw:
      1. Run FCFW on TRUE P_4 to get separating witness (W, beta_pvm) and v_upper.
      2. Globally optimize E over ALL POVMs for (W, beta_pvm) via Charnes-Cooper!
      3. Re-verify beta_pvm with heavy LMO and repeat!
    """
    rng = np.random.default_rng(seed)
    E = [0.5 * (M + M.conj().T) for M in E_init]
    v_sdp0 = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]
    best_v_true = v_sdp0
    best_E = E

    print(f"\n--- Direct-P_4 Seesaw [{name}] (n={len(E)}, init v_SDP={v_sdp0:.6f}) ---")
    for step in range(n_outer):
        # Probe just below current best_v_true (or 0.98 if v_sdp=1)
        v_probe = min(best_v_true, 0.985)
        res = compute_true_pvm_threshold(E, v_test=v_probe, max_iters=max_fcfw, tol_dist=5e-4, seed=seed + 10 * step, verbose=False)
        if res["inside"]:
            print(f"  step {step}: INSIDE P_4 at v_probe={v_probe:.6f} (no further drop)")
            break
        W = res["W_list"]
        if W is None:
            print(f"  step {step}: no separating witness found")
            break
        # Heavy LMO verification of beta_pvm!
        beta_heavy, _, _ = lmo_pvm_fast(W, rng, n_starts=384, n_steps=55, refine_top=12)
        d = E[0].shape[0]
        I_d = np.eye(d, dtype=np.complex128)
        iso = [(float(np.real(np.trace(M))) / d) * I_d for M in E]
        ve = hermitian_inner(W, E)
        vi = hermitian_inner(W, iso)
        v_cur = (beta_heavy - vi) / (ve - vi) if ve > vi + 1e-12 else 1.0
        v_sdp_cur = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]
        ranks = [int(np.sum(np.linalg.eigvalsh(M) > 1e-4)) for M in E if np.real(np.trace(M)) > 1e-4]
        print(f"  step {step}: v_SDP={v_sdp_cur:.6f} | TRUE v* <= {v_cur:.6f} (gap={v_sdp_cur - v_cur:+.6f}) ranks={ranks}")
        if v_cur < best_v_true:
            best_v_true = v_cur
            best_E = [M.copy() for M in E]
            if best_v_true < 0.78233002 - 1e-4:
                print(f"  *** POTENTIAL BLIND-SPOT COUNTEREXAMPLE!! TRUE v* <= {best_v_true:.6f} < 0.78233002 ***")
                results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
                os.makedirs(results_dir, exist_ok=True)
                np.save(os.path.join(results_dir, "blindspot_candidate.npy"), np.array(best_E))

        # Charnes-Cooper update on TRUE P_4 witness!
        E_new, v_pred = optimize_povm_for_true_witness(W, beta_heavy)
        if E_new is None or np.isnan(v_pred):
            print(f"  step {step}: Charnes-Cooper update failed")
            break
        # Verify v_pred with the same witness
        if abs(v_pred - v_cur) < 1e-4:
            print(f"  step {step}: converged (v_pred={v_pred:.6f})")
            break
        print(f"          -> Charnes-Cooper next E achieves v_W(E_new) = {v_pred:.6f}")
        E = [0.85 * A + 0.15 * B for A, B in zip(E_new, E)]

    return best_v_true, best_E


def main():
    rng = np.random.default_rng(4242)
    print("=== PART 1: CLIFFORD/DIRAC RANK-2 POLYTOPES & MIXED-RANK BLIND-SPOT PROBES ===\n")

    probes = [
        ("Trine (x) I_2 (n=3, rk 2,2,2)", make_tensor_simplex_povm(2)),
        ("SIC2 (x) I_2 (n=4, rk 2,2,2,2)", make_tensor_simplex_povm(3)),
        ("Clifford 2-simplex (n=3, rk 2^3)", make_clifford_simplex_povm(2)),
        ("Clifford 3-simplex (n=4, rk 2^4)", make_clifford_simplex_povm(3)),
        ("Clifford 4-simplex (n=5, rk 2^5)", make_clifford_simplex_povm(4)),
        ("Clifford 5-simplex (n=6, rk 2^6)", make_clifford_simplex_povm(5)),
        ("Random extremal rk (2,2,2,2) #1", make_random_rank_tuple_povm(4, [2, 2, 2, 2], rng)),
        ("Random extremal rk (2,2,2,2) #2", make_random_rank_tuple_povm(4, [2, 2, 2, 2], rng)),
        ("Random extremal rk (3,1^7)", make_random_rank_tuple_povm(4, [3] + [1] * 7, rng)),
        ("Random extremal rk (2,2,1^8)", make_random_rank_tuple_povm(4, [2, 2] + [1] * 8, rng)),
        ("Random extremal rk (2,1^6)", make_random_rank_tuple_povm(4, [2] + [1] * 6, rng)),
    ]

    for name, E in probes:
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        v_sdp = r["v"]
        proj = r["is_exact_projective"]
        v_lo, v_hi, W, beta = estimate_true_v_star(E, v_sdp, max_iters=65, seed=7)
        lo_s = f"{v_lo:.6f}" if v_lo is not None else "  ?     "
        gap = v_sdp - v_hi
        print(f"  {name:34s} | v_SDP={v_sdp:.6f} (proj={str(proj):5s}) | true v* in [{lo_s}, {v_hi:.6f}] | gap={gap:+.6f}")

    print("\n=== PART 2: DIRECT-P_4 TRUE-POLYTOPE SEESAW (BYPASSING EQ. 3 BLIND SPOT!) ===")
    seeds = [
        ("SIC2 (x) I_2 (n=4)", make_tensor_simplex_povm(3)),
        ("Clifford 4-simplex (n=5)", make_clifford_simplex_povm(4)),
        ("Clifford 5-simplex (n=6)", make_clifford_simplex_povm(5)),
        ("Random rk (2,2,2,2)", make_random_rank_tuple_povm(4, [2, 2, 2, 2], rng)),
        ("Random rk (2,2,1,1,1,1)", make_random_rank_tuple_povm(4, [2, 2, 1, 1, 1, 1], rng)),
        ("Random rk (3,1,1,1,1,1)", make_random_rank_tuple_povm(4, [3, 1, 1, 1, 1, 1], rng)),
    ]
    for idx, (name, E0) in enumerate(seeds):
        run_direct_p4_seesaw(name, E0, n_outer=5, max_fcfw=55, seed=100 + idx)


if __name__ == "__main__":
    main()
