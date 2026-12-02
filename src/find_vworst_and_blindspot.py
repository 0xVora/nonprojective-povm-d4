"""
Fast, crash-proof discovery of:
1. The mysterious d=4 POVM in Cobucci Table 2 with v_worst = 0.8681 < fSIC3 (0.8704),
   and its exact v_depol and projective tightness!
2. Blind-spot mixed-rank d=4 probes: what if we combine SIC2 (+) SIC2_same (rank-2 blind spot)
   or rank-2 elements with Hesse/SIC2/flags? Check both v_SDP and TRUE v* on P_4!
3. Also check if ANY non-SIC d=4 Weyl-Heisenberg covariant POVM beats SIC4 (0.8255)!
"""

import os
import numpy as np
import mosek
from mosek_fast_sdp import fast_solve_depol_sdp, generate_rank_vectors, hermitian_to_real_vec, dual_vec_to_hermitian
from sdp_engine import make_hesse_sic_d3, make_sic_d2, make_wh_covariant_povm, make_flagged_povm, verify_povm
from global_search_d4 import random_rank1_povm
from blindspot_and_vworst import solve_worst_case_sdp


def fast_linear_povm_opt(gammas):
    """Direct MOSEK linear SDP: min sum_a Tr(Gamma_a E_a) s.t. E_a >= 0, sum_a E_a = I_d."""
    n = len(gammas)
    d = gammas[0].shape[0]
    d2 = d * d
    dim2 = 2 * d
    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            task.appendbarvars([dim2] * n)
            task.appendcons(d2)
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
            rhs = [1.0 if k < d else 0.0 for k in range(d2)]
            task.putconboundslice(0, d2, [mosek.boundkey.fx] * d2, rhs, rhs)

            for a in range(n):
                G = 0.5 * (gammas[a] + gammas[a].conj().T)
                GR, GI = np.real(G), np.imag(G)
                MG = 0.5 * np.block([[GR, -GI], [GI, GR]])
                rl, cl, vl = [], [], []
                for col in range(dim2):
                    for row in range(col, dim2):
                        if abs(MG[row, col]) > 1e-15:
                            rl.append(row); cl.append(col); vl.append(float(MG[row, col]))
                if rl:
                    mid = task.appendsparsesymmat(dim2, rl, cl, vl)
                    task.putbarcj(a, [mid], [1.0])
            task.putobjsense(mosek.objsense.minimize)
            task.optimize()
            if task.getsolsta(mosek.soltype.itr) != mosek.solsta.optimal:
                return None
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
                E_a = 0.5 * ((A + 1j * B) + (A + 1j * B).conj().T)
                out.append(E_a)
            return out


def main():
    rng = np.random.default_rng(2026)

    print("=== 1. DISCOVERING THE MYSTERIOUS v_worst = 0.8681 < fSIC3 (0.8704) d=4 POVM ===")
    best_vw = 1.0
    best_E = None
    for n in [6, 7, 8, 9, 10, 11, 12]:
        best_n_vw = 1.0
        best_n_vd = 1.0
        best_n_act = 0
        for trial in range(4):
            E = random_rank1_povm(4, n, rng)
            for step in range(12):
                vw, gammas = solve_worst_case_sdp(E)
                if np.isnan(vw) or gammas is None:
                    break
                if vw < best_n_vw:
                    best_n_vw = vw
                if vw < best_vw:
                    best_vw = vw
                    best_E = [M.copy() for M in E]
                E_next = fast_linear_povm_opt(gammas)
                if E_next is None:
                    break
                # Small damping avoids collapse to degenerate 0 matrices
                E = [0.85 * A + 0.15 * B for A, B in zip(E_next, E)]
            r_vd = fast_solve_depol_sdp(E, return_dual=False, check_proj=False)
            act = sum(1 for M in E if np.real(np.trace(M)) > 1e-4)
            if best_n_vw == vw:
                best_n_vd = r_vd["v"]
                best_n_act = act
        print(f"  n={n:2d} -> best v_worst = {best_n_vw:.6f} | v_depol = {best_n_vd:.8f} (active={best_n_act})")

    if best_E is not None:
        r_vd = fast_solve_depol_sdp(best_E, return_dual=False, check_proj=True)
        trs = sorted([float(np.real(np.trace(M))) for M in best_E], reverse=True)
        ranks = [int(np.sum(np.linalg.eigvalsh(M) > 1e-4)) for M in best_E if np.real(np.trace(M)) > 1e-4]
        print(f"\n  >>> BEST v_worst = {best_vw:.6f} (fSIC3=0.8704, Table 2 most=0.8681)")
        print(f"      Its v_depol = {r_vd['v']:.8f} (proj?={r_vd['is_exact_projective']})")
        print(f"      Traces: {[round(x, 4) for x in trs if x > 1e-4]}")
        print(f"      Ranks:  {ranks}")
        results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
        os.makedirs(results_dir, exist_ok=True)
        np.save(os.path.join(results_dir, "best_vworst_d4.npy"), np.array(best_E))

    print("\n=== 2. CHECKING NON-SIC d=4 WH COVARIANT POVMs (DOES ANY BEAT SIC4=0.8255?) ===")
    # Optimize WH4 fiducial using coordinate/Nelder-Mead-like random search around good seeds
    best_wh4 = 0.82549282
    for k in range(12):
        # Try sparse/structured fiducials as well as random!
        if k == 0:
            fid = np.array([0, 1, -1, 0], dtype=np.complex128)
        elif k == 1:
            fid = np.array([1, 1, 1, -1], dtype=np.complex128)
        elif k == 2:
            fid = np.array([0, 1, np.exp(2j*np.pi/3), np.exp(4j*np.pi/3)], dtype=np.complex128)
        elif k == 3:
            fid = np.array([1, 1j, -1, 0], dtype=np.complex128)
        else:
            fid = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        E = make_wh_covariant_povm(fid)
        r = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
        tag = " *** BEATS SIC4!! ***" if r["v"] < best_wh4 - 1e-5 else ""
        print(f"  WH4 #{k:2d}: v_SDP = {r['v']:.8f} (proj?={r['is_exact_projective']}){tag}")


if __name__ == "__main__":
    main()
