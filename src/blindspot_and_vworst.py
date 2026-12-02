"""
Targeted Discovery Script:
1. Exact symmetry-reduced TRUE projective threshold v*(E) for Cobucci Eq. (3) BLIND-SPOT POVMs:
   - E_a = M_a^(SIC2) (+) M_a^(SIC2)       (4 outcomes, rank 2, Tr=1, v_SDP = 1.0!)
   - E_a = M_a^(SIC2) (+) (I/2 - M_a)      (4 outcomes, rank 2, Tr=1, v_SDP = 1.0!)
   - E_a = M_a^(SIC2) (+) M_{pi(a)}^(SIC2) (4 outcomes, rank 2, Tr=1, v_SDP = 1.0!)
   Using our exact symmetry-reduced column generation on P_4 (converges in ~5 seconds to 1e-7!).
2. Scan ALL 3D Weyl-Heisenberg covariant POVMs embedded with a flag in d=4:
   Does ANY non-Hesse 3D WH POVM beat flagged Hesse SIC (0.78233002) when flagged in d=4?!
3. Implement Cobucci et al. Appendix F `v_worst` SDP and discover the mysterious d=4 POVM
   that achieved v_worst = 0.8681 < fSIC3 (0.8704) in Table 2, then evaluate its v_depol!
"""

import os
import numpy as np
import mosek
from sdp_engine import make_sic_d2, make_hesse_sic_d3, make_wh_covariant_povm, make_flagged_povm, verify_povm
from mosek_fast_sdp import fast_solve_depol_sdp, generate_rank_vectors, hermitian_to_real_vec, dual_vec_to_hermitian
from sym_projective_oracle import find_qubit_sic_symmetry_group, compute_exact_sym_threshold
from probe_exotic_d4 import make_unit_trace_nonproj_d4


def test_blindspot_exact():
    print("=================================================================")
    print("PART 1: EXACT TRUE v*(E) OF COBUCCI EQ.(3) BLIND-SPOT POVMs (d=4)")
    print("=================================================================")
    E_sic2 = make_sic_d2()
    G2 = find_qubit_sic_symmetry_group(E_sic2)

    for label, phi in [
        ("4-outcome rank-2: SIC2 (+) SIC2_same [v_SDP=1.0]", 0.0),
        ("4-outcome rank-2: SIC2 (+) SIC2_anti [v_SDP=1.0]", 1.0),
    ]:
        E = make_unit_trace_nonproj_d4(phi=phi)
        verify_povm(E)
        r_sdp = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        print(f"\n[{label}]  Cobucci Eq.(3) v_SDP = {r_sdp['v']:.8f}")

        # Build diagonal A_4 symmetry group (U (+) U, same perm on 4 outcomes)
        # Note for SIC2_anti: U (I/2 - M_i) U^H = I/2 - U M_i U^H = I/2 - M_{perm[i]}, so SAME group!
        # Plus block swap if phi == 0.0 (not for anti, unless combined with spin flip)
        G_diag = []
        for U2, perm2 in G2:
            U = np.zeros((4, 4), dtype=np.complex128)
            U[:2, :2] = U2
            U[2:, 2:] = U2
            G_diag.append((U, perm2))
            if phi == 0.0:
                U_sw = np.zeros((4, 4), dtype=np.complex128)
                U_sw[:2, 2:] = U2
                U_sw[2:, :2] = U2
                G_diag.append((U_sw, perm2))
        compute_exact_sym_threshold(
            E, G_diag, block_slices=[slice(0, 2), slice(2, 4)], name=label
        )


def test_flagged_wh3_scan():
    print("=================================================================")
    print("PART 2: SCANNING FLAGGED 3D WEYL-HEISENBERG POVMs IN d=4")
    print("=================================================================")
    # Parametric scan of 3D SIC family (Zauner fiducials (0, 1, -e^{i t})/sqrt(2) for t in [0, pi/3])
    # PLUS random 3D WH fiducials flagged into d=4!
    print("--- 3D SIC continuous family (0, 1, -exp(i*t)) flagged into d=4 ---")
    best_v = 1.0
    best_t = None
    for t in np.linspace(0.0, np.pi / 3.0, 13):
        fid = np.array([0.0, 1.0, -np.exp(1j * t)], dtype=np.complex128) / np.sqrt(2.0)
        E3 = make_wh_covariant_povm(fid)
        E4 = make_flagged_povm(E3, 4)
        v3 = fast_solve_depol_sdp(E3, return_dual=False, check_proj=False)["v"]
        v4 = fast_solve_depol_sdp(E4, return_dual=False, check_proj=False)["v"]
        print(f"  t={t:.4f} rad | v3={v3:.8f} | v4(flagged)={v4:.8f}")
        if v4 < best_v:
            best_v = v4
            best_t = t

    print("--- Random 3D WH fiducials (non-SIC!) flagged into d=4 ---")
    rng = np.random.default_rng(12345)
    for k in range(20):
        fid = rng.standard_normal(3) + 1j * rng.standard_normal(3)
        E3 = make_wh_covariant_povm(fid)
        E4 = make_flagged_povm(E3, 4)
        v3 = fast_solve_depol_sdp(E3, return_dual=False, check_proj=False)["v"]
        v4 = fast_solve_depol_sdp(E4, return_dual=False, check_proj=False)["v"]
        if v4 < 0.790 or k < 5:
            print(f"  rand #{k:2d} | v3={v3:.8f} | v4(flagged)={v4:.8f}")
        if v4 < best_v:
            best_v = v4
    print(f"Best flagged WH3 in d=4: {best_v:.8f} (fSIC3 = 0.78233002)\n")


def solve_worst_case_sdp(E_list):
    """
    Cobucci et al. Appendix F Eq. (70): worst-case noise SDP!
      max v
      s.t. v E_a + E_noise_a = sum_r F_{a|r}
           sum_a E_noise_a = (1 - v) I_d,  E_noise_a >= 0
           sum_a F_{a|r} = q_r I_d,  Tr(F_{a|r}) = q_r r_a,  F_{a|r} >= 0
    Returns (v_worst, dual_gammas) where W(E) = 1 + sum Tr(Gamma_a E_a) = v_worst.
    """
    n = len(E_list)
    d = E_list[0].shape[0]
    d2 = d * d
    dim2 = 2 * d
    rank_vecs = generate_rank_vectors(n, d)
    num_r = len(rank_vecs)

    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, 1e-8)
            task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, 1e-8)
            task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-8)

            # Scalar vars: 0: v (free, obj +1), 1..num_r: q_r >= 0
            task.appendvars(1 + num_r)
            task.putvarbound(0, mosek.boundkey.fr, -np.inf, np.inf)
            task.putcj(0, 1.0)
            for r_idx in range(num_r):
                task.putvarbound(1 + r_idx, mosek.boundkey.lo, 0.0, np.inf)

            sym_comp = []
            for p in range(d):
                sym_comp.append(task.appendsparsesymmat(dim2, [p, p + d], [p, p + d], [0.5, 0.5]))
            for p in range(d):
                for q in range(p + 1, d):
                    sym_comp.append(task.appendsparsesymmat(dim2, [q, q + d], [p, p + d], [0.25, 0.25]))
            for p in range(d):
                for q in range(p + 1, d):
                    sym_comp.append(task.appendsparsesymmat(dim2, [p + d, q + d], [q, p], [0.25, -0.25]))
            sym_trace = task.appendsparsesymmat(dim2, list(range(dim2)), list(range(dim2)), [0.5] * dim2)

            # Barvars: first n are E_noise_a (0..n-1), then F_{a|r} for multi_r
            bar_dims = [dim2] * n
            bar_map = {}
            multi_r = []
            for r_idx, rs in enumerate(rank_vecs):
                if len(rs) > 1:
                    multi_r.append((r_idx, rs))
                    for a, ra in rs:
                        bar_map[(r_idx, a)] = len(bar_dims)
                        bar_dims.append(dim2)
            task.appendbarvars(bar_dims)

            # Constraints:
            # 1) n*d2 matching: sum_r F_{a|r} - E_noise_a - v E_a = 0
            # 2) d2 noise completeness: sum_a E_noise_a + v I_d = I_d
            # 3) multi_r completeness & trace
            n_match = n * d2
            n_noise = d2
            n_comp = len(multi_r) * d2
            n_tr = sum(len(rs) - 1 for _, rs in multi_r)
            task.appendcons(n_match + n_noise + n_comp + n_tr)

            a_rows, a_cols, a_vals = [], [], []
            bar_entries = []

            # Matching
            for a in range(n):
                e_vec = hermitian_to_real_vec(0.5 * (E_list[a] + E_list[a].conj().T))
                base = a * d2
                for k in range(d2):
                    if abs(e_vec[k]) > 1e-15:
                        a_rows.append(base + k)
                        a_cols.append(0)
                        a_vals.append(-e_vec[k])
                    bar_entries.append((base + k, a, sym_comp[k], -1.0))

            for r_idx, rs in enumerate(rank_vecs):
                if len(rs) == 1:
                    a, _ = rs[0]
                    base = a * d2
                    for p in range(d):
                        a_rows.append(base + p)
                        a_cols.append(1 + r_idx)
                        a_vals.append(1.0)
                else:
                    for a, _ in rs:
                        bj = bar_map[(r_idx, a)]
                        base = a * d2
                        for k in range(d2):
                            bar_entries.append((base + k, bj, sym_comp[k], 1.0))

            # Noise completeness: sum_a E_noise_a + v I_d = I_d
            row_n = n_match
            rhs_n = [0.0] * d2
            for k in range(d2):
                for a in range(n):
                    bar_entries.append((row_n + k, a, sym_comp[k], 1.0))
                if k < d:
                    a_rows.append(row_n + k)
                    a_cols.append(0)
                    a_vals.append(1.0)
                    rhs_n[k] = 1.0

            # Multi_r completeness & trace
            row = n_match + n_noise
            for r_idx, rs in multi_r:
                for k in range(d2):
                    for a, _ in rs:
                        bar_entries.append((row + k, bar_map[(r_idx, a)], sym_comp[k], 1.0))
                    if k < d:
                        a_rows.append(row + k)
                        a_cols.append(1 + r_idx)
                        a_vals.append(-1.0)
                row += d2
                for a, ra in rs[:-1]:
                    bar_entries.append((row, bar_map[(r_idx, a)], sym_trace, 1.0))
                    a_rows.append(row)
                    a_cols.append(1 + r_idx)
                    a_vals.append(-float(ra))
                    row += 1

            task.putaijlist(a_rows, a_cols, a_vals)
            for ci, bj, mid, w in bar_entries:
                task.putbaraij(ci, bj, [mid], [w])
            task.putconboundsliceconst(0, n_match, mosek.boundkey.fx, 0.0, 0.0)
            task.putconboundslice(n_match, n_match + n_noise, [mosek.boundkey.fx] * d2, rhs_n, rhs_n)
            task.putconboundsliceconst(n_match + n_noise, row, mosek.boundkey.fx, 0.0, 0.0)
            task.putobjsense(mosek.objsense.maximize)
            task.optimize()

            if task.getsolsta(mosek.soltype.itr) != mosek.solsta.optimal:
                return np.nan, None
            v_opt = float(task.getxx(mosek.soltype.itr)[0])
            y = np.array(task.gety(mosek.soltype.itr)[:n_match], dtype=np.float64)
            gammas = [dual_vec_to_hermitian(y[a * d2 : (a + 1) * d2], d) for a in range(n)]
            if abs((1.0 - sum(np.real(np.trace(G @ E)) for G, E in zip(gammas, E_list))) - v_opt) < abs(
                (1.0 + sum(np.real(np.trace(G @ E)) for G, E in zip(gammas, E_list))) - v_opt
            ):
                gammas = [-G for G in gammas]
            return v_opt, gammas


def optimize_povm_linear(gammas):
    """Minimize sum_a Tr(Gamma_a E_a) s.t. E_a >= 0, sum E_a = I_d."""
    import cvxpy as cp
    n = len(gammas)
    d = gammas[0].shape[0]
    E = [cp.Variable((d, d), hermitian=True) for _ in range(n)]
    cons = [e >> 0 for e in E] + [cp.sum(E) == np.eye(d)]
    prob = cp.Problem(cp.Minimize(cp.sum([cp.real(cp.trace(gammas[a] @ E[a])) for a in range(n)])), cons)
    prob.solve(solver=cp.MOSEK)
    return [0.5 * (e.value + e.value.conj().T) for e in E]


def test_vworst_mystery():
    print("=================================================================")
    print("PART 3: FINDING THE MYSTERIOUS d=4 POVM WITH v_worst = 0.8681 < fSIC3 (0.8704)")
    print("=================================================================")
    E_fsic3 = make_flagged_povm(make_hesse_sic_d3(), 4)
    vw_fsic3, _ = solve_worst_case_sdp(E_fsic3)
    print(f"  Verify fSIC3 v_worst = {vw_fsic3:.6f} (paper Table 2: 0.8704)")

    rng = np.random.default_rng(999)
    from global_search_d4 import random_rank1_povm
    best_vw = 1.0
    best_E = None
    for n in [8, 9, 10, 11, 12]:
        for trial in range(4):
            E = random_rank1_povm(4, n, rng)
            for step in range(10):
                vw, gammas = solve_worst_case_sdp(E)
                if np.isnan(vw):
                    break
                if vw < best_vw:
                    best_vw = vw
                    best_E = [M.copy() for M in E]
                E = optimize_povm_linear(gammas)
            vd = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]
            nz = sum(1 for M in E if np.real(np.trace(M)) > 1e-4)
            print(f"  n={n:2d} trial={trial} -> v_worst={vw:.6f} | v_depol={vd:.8f} (active={nz})")
    if best_E is not None:
        vd_best = fast_solve_depol_sdp(best_E, return_dual=False, check_proj=True)
        print(f"\n  BEST v_worst FOUND: {best_vw:.6f} | its v_depol = {vd_best['v']:.8f} (proj?={vd_best['is_exact_projective']})")
        results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
        os.makedirs(results_dir, exist_ok=True)
        np.save(os.path.join(results_dir, "best_vworst_d4.npy"), np.array(best_E))


if __name__ == "__main__":
    test_blindspot_exact()
    test_flagged_wh3_scan()
    test_vworst_mystery()
