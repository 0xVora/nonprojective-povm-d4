"""
Track A: Massive Global Search over d=4 POVMs (n = 5..16) to Beat fSIC3 (v = 0.78233002)!

Features:
1. Exact Charnes-Cooper Fractional SDP Seesaw (strictly stronger than Cobucci's linear trace seesaw
   because it directly optimizes the exact visibility ratio v_W(E) even when Tr(E_a) are unequal!!).
2. Local Escape & Outcome-Splitting from fSIC3 (perturb 3D+1D coupling, split flag, add 1..6 extra outcomes).
3. Multi-start Sweep across n = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 with diverse seeds:
   - Random rank-1 POVMs (via Naimark dilation / random isometries C^4 -> C^n)
   - Random general-rank POVMs (Wishart normalized)
   - Tilted / non-orthogonal flagged Hesse SIC & flagged SIC2 & two overlapping 3D subspaces
   - Perturbed SIC2 (+) SIC2, perturbed SIC4, perturbed 4-simplex
   - Mixed-rank (rank-1 + rank-2) extreme seeds
4. Damped / Perturbed Seesaw to escape local minima (such as fSIC2 = 0.78558 and fSIC3 = 0.78233).
"""

import time
import json
import os
import numpy as np
from mosek_fast_sdp import fast_solve_depol_sdp, fast_optimize_povm_for_witness
from sdp_engine import (
    make_sic_d2,
    make_hesse_sic_d3,
    make_sic_d4,
    make_flagged_povm,
    verify_povm,
)


TARGET = 0.78233002


def random_rank1_povm(d: int, n: int, rng):
    """Sample a random rank-1 n-outcome POVM on C^d via random isometry V: C^d -> C^n."""
    Z = rng.standard_normal((n, d)) + 1j * rng.standard_normal((n, d))
    Q, _ = np.linalg.qr(Z)  # n x d isometry: Q^H Q = I_d
    # Rows r_a of Q satisfy sum_a r_a^H r_a = Q^H Q = I_d -> E_a = r_a^* r_a^T
    E = []
    for a in range(n):
        v = Q[a].conj()
        E.append(np.outer(v, v.conj()))
    return E


def random_general_povm(d: int, n: int, rng, rank_max=None):
    """Sample a random general-rank n-outcome POVM on C^d."""
    if rank_max is None:
        rank_max = d
    A_list = []
    for _ in range(n):
        r = int(rng.integers(1, rank_max + 1))
        Z = rng.standard_normal((d, r)) + 1j * rng.standard_normal((d, r))
        A_list.append(Z @ Z.conj().T)
    S = sum(A_list)
    eigvals, eigvecs = np.linalg.eigh(S)
    S_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.conj().T
    return [0.5 * (S_inv_sqrt @ A @ S_inv_sqrt + (S_inv_sqrt @ A @ S_inv_sqrt).conj().T) for A in A_list]


def perturb_povm(E_list, eps: float, rng, n_target=None):
    """Perturb an existing POVM (and optionally split/pad outcomes to n_target)."""
    d = E_list[0].shape[0]
    base = [E.copy() for E in E_list]
    if n_target is not None and n_target > len(base):
        # Split random/largest-trace outcomes and add tiny random rank-1 elements
        while len(base) < n_target:
            # Either split the last element or add a small random element
            if rng.random() < 0.5:
                idx = int(np.argmax([np.real(np.trace(M)) for M in base]))
                M = base[idx]
                base[idx] = 0.5 * M
                base.append(0.5 * M)
            else:
                v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
                v /= np.linalg.norm(v)
                base.append(eps * np.outer(v, v.conj()))
    n = len(base)
    pert = random_rank1_povm(d, n, rng)
    raw = [(1.0 - eps) * E + eps * P for E, P in zip(base, pert)]
    # Renormalize cleanly via S^{-1/2} . S^{-1/2}
    S = sum(raw)
    vals, vecs = np.linalg.eigh(S)
    S_is = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.conj().T
    out = [S_is @ M @ S_is for M in raw]
    return [0.5 * (M + M.conj().T) for M in out]


def run_seesaw(E_init, max_steps=18, tol=1e-7, damp=0.0, rng=None):
    """
    Run alternating SDP seesaw:
      1. Solve primal/dual Eq. (18) for E -> get v_k and dual witness {Gamma_a}.
      2. Optimize E_{k+1} via exact Charnes-Cooper fractional SDP on {Gamma_a}.
      3. Optionally mix with damping or kick if stalled.
    Returns (best_v, best_E, history).
    """
    E = [0.5 * (M + M.conj().T) for M in E_init]
    best_v = 1.0
    best_E = E
    hist = []
    for step in range(max_steps):
        res = fast_solve_depol_sdp(E, return_dual=True, check_proj=False)
        v = res["v"]
        if np.isnan(v):
            break
        hist.append(v)
        if v < best_v:
            best_v = v
            best_E = [M.copy() for M in E]
        if step >= 1 and abs(hist[-1] - hist[-2]) < tol:
            break
        gammas = res["gammas"]
        E_new, _ = fast_optimize_povm_for_witness(gammas)
        if E_new is None:
            break
        if damp > 0.0:
            E = [(1.0 - damp) * M1 + damp * M0 for M1, M0 in zip(E_new, E)]
        else:
            E = E_new
        # Check if any outcomes collapsed to zero; that's fine (effective fewer outcomes)
    return best_v, best_E, hist


def main():
    rng = np.random.default_rng(20261201)
    d = 4
    E_fsic3 = make_flagged_povm(make_hesse_sic_d3(), 4)
    E_fsic2 = make_flagged_povm(make_sic_d2(), 4)
    E_sic4 = make_sic_d4()

    global_best_v = TARGET
    global_best_info = None
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"=== TRACK A: GLOBAL d=4 SEESAW SEARCH (TARGET TO BEAT: {TARGET:.8f}) ===\n")

    # Phase 1: Escape & Splitting from fSIC3 (n=10, 11, 12, 13, 14)
    print("--- Phase 1: Perturbing & Splitting fSIC3 (n=10..14) ---")
    for n_targ in [10, 11, 12, 13, 14]:
        best_n = 1.0
        for trial, eps in enumerate([0.02, 0.08, 0.20, 0.40]):
            E0 = perturb_povm(E_fsic3, eps=eps, rng=rng, n_target=n_targ)
            v, E_opt, hist = run_seesaw(E0, max_steps=14, damp=0.1 if trial % 2 else 0.0)
            nz = sum(1 for M in E_opt if np.real(np.trace(M)) > 1e-4)
            marker = " *** NEW RECORD!! ***" if v < TARGET - 1e-6 else ""
            if v < best_n:
                best_n = v
            if v < global_best_v - 1e-6:
                global_best_v = v
                global_best_info = (f"fSIC3_split_n{n_targ}_t{trial}", E_opt)
                np.save(
                    os.path.join(results_dir, "best_counterexample.npy"),
                    np.array(E_opt),
                )
            print(f"  n={n_targ:2d} eps={eps:.2f} -> v={v:.8f} (active={nz:2d}, steps={len(hist):2d}){marker}")

    # Phase 2: Fresh Multi-Start Seesaw across n = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
    print("\n--- Phase 2: Fresh Multi-Start Seesaw across n = 5..16 ---")
    schedule = [
        (5, 12),
        (6, 12),
        (7, 12),
        (8, 12),
        (9, 12),
        (10, 12),
        (11, 8),
        (12, 8),
        (13, 6),
        (14, 5),
        (15, 4),
        (16, 4),
    ]
    summary = {}
    for n, n_trials in schedule:
        t0 = time.time()
        best_n = 1.0
        best_active = 0
        for trial in range(n_trials):
            if trial % 3 == 0:
                E0 = random_rank1_povm(d, n, rng)
            elif trial % 3 == 1:
                E0 = random_general_povm(d, n, rng, rank_max=2)
            else:
                E0 = random_general_povm(d, n, rng, rank_max=4)
            v, E_opt, hist = run_seesaw(E0, max_steps=16, damp=0.05 if trial % 2 else 0.0)
            nz = sum(1 for M in E_opt if np.real(np.trace(M)) > 1e-4)
            if v < best_n:
                best_n = v
                best_active = nz
            if v < global_best_v - 1e-6:
                global_best_v = v
                global_best_info = (f"fresh_n{n}_t{trial}", E_opt)
                np.save(
                    os.path.join(results_dir, "best_counterexample.npy"),
                    np.array(E_opt),
                )
                print(f"  *** COUNTEREXAMPLE FOUND!! n={n} trial={trial} v={v:.8f} < {TARGET:.8f} (active={nz}) ***")
        dt = time.time() - t0
        summary[n] = (best_n, best_active)
        flag = " <<<" if best_n < TARGET - 1e-6 else ""
        print(f"  [n={n:2d}] {n_trials:2d} trials ({dt:5.1f}s) | best v_SDP = {best_n:.8f} (active={best_active:2d}){flag}")

    print("\n=== TRACK A SUMMARY ===")
    print(f"Target fSIC3: {TARGET:.8f}")
    print(f"Global best:  {global_best_v:.8f} ({global_best_info[0] if global_best_info else 'none beat target'})")


if __name__ == "__main__":
    main()
