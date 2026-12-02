"""
Self-contained exact verification of the Analytical Blind-Spot Theorem for Cobucci et al. (PRL 2026) Eq. (3):

THEOREM (Strict Incompleteness of Cobucci Eq. (3) in d = 4):
  Let E = SIC_2 (x) I_2 be the 4-outcome rank-2 ququart POVM on C^2_A (x) C^2_B:
      E_k = (1/4) (I_2 + n_k . sigma) (x) I_2,   k = 1, 2, 3, 4,
  where sqrt(3) * n_k in {(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)} are regular tetrahedral vertices.
  Then:
    1. Cobucci Eq. (3) SDP threshold:   v_SDP(SIC_2 (x) I_2) = 1.
       Proof: Tr(E_k) = 1 and sum_k E_k = I_4, so choosing the single rank-vector
       r = (1, 1, 1, 1) with q_r = 1 and F_{k|r} = E_k is feasible at v = 1.
    2. Exact projective simulability threshold:   v*(SIC_2 (x) I_2) = sqrt(3) / 2  (~= 0.86602540).
       Upper bound (4-line operator identity):
         Set w_k = sqrt(3) (n_k . sigma), W_k = w_k (x) I_2, and on (C^4)_1 (x) (C^4)_2 define
           Q_k := [ 2 P_sym^A - (w_k (x) I_2 + I_2 (x) w_k) ] (x) P_asym^B.
         (a) Q_k is supported on Sym^2(A) (x) Asym^2(B) subset Asym^2(C^4), so
             Tr(Q_k (P_k (x) P_k)) = 0 for every rank-1 projector P_k.
         (b) For every j != k, w_j + w_k = +/- 2 sigma_mu has eigenvalues +/- 2, so
             (w_j + w_k) (x) I_2 + I_2 (x) (w_j + w_k) <= 4 P_sym^A, hence Q_j + Q_k >= 0.
         (c) Tr_2(Q_k) = (3/2) I_4 - W_k.
         Hence for every rank-(1,1,1,1) PVM {P_k}:
           6 - sum_k Tr(W_k P_k) = sum_k Tr(Q_k (P_k (x) I_4))
                                 = sum_{j < k} Tr((Q_j + Q_k) (P_j (x) P_k)) >= 0.
         For every degenerate PVM (<= 3 nonzero outcomes), ||W_j - W_k||_inf = 2*sqrt(2)
         gives sum_k Tr(W_k P_k) <= 4*sqrt(2) < 6.
         Since sum_k Tr(W_k Phi_v(E_k)) = 4*sqrt(3)*v, we obtain v*(E) <= 6 / (4*sqrt(3)) = sqrt(3)/2.
       Lower bound (explicit 4-PVM entangled decomposition):
         Define M_k = (1 / (2*sqrt(2))) (I_2 + w_k) and |u_k> = vec(M_k) in C^4 (k=1..4).
         Then <u_j | u_k> = Tr(M_j^H M_k) = delta_{jk} (exact ONB of C^4, each state having
         concurrence C = 1/2), and Tr_B(|u_k><u_k|) = M_k M_k^H = (1/2)(I_2 + (sqrt(3)/2) n_k . sigma).
         Averaging the 4 entangled PVMs {(I_2 (x) sigma_mu)|u_k><u_k|(I_2 (x) sigma_mu)}_k
         uniformly over sigma_mu in {I, X, Y, Z} gives exact Phi_{sqrt(3)/2}(SIC_2 (x) I_2).
    3. Strict gap:   v_SDP - v* = 1 - sqrt(3)/2  (~= 0.13397460).
       Operationally, this also proves that an unknown / maximally mixed qubit ancilla strictly
       raises the projective simulability threshold of the qubit SIC-POVM from sqrt(2/3) (~= 0.8165)
       to sqrt(3)/2 (~= 0.8660), strictly below the clean-ancilla Naimark limit of 1.
"""

import numpy as np
from mosek_fast_sdp import fast_solve_depol_sdp


def verify_all():
    I2 = np.eye(2, dtype=np.complex128)
    I4 = np.eye(4, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis = [X, Y, Z]
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)

    w = [sum(signs[k, mu] * paulis[mu] for mu in range(3)) for k in range(4)]
    W = [np.kron(wk, I2) for wk in w]
    E = [0.25 * np.kron(I2 + wk / np.sqrt(3.0), I2) for wk in w]

    # 1. Verify Cobucci Eq. (3) SDP gives 1.00000000
    r_sdp = fast_solve_depol_sdp(E, return_dual=False, check_proj=True)
    assert abs(r_sdp["v"] - 1.0) < 1e-8
    print(f"[1] Cobucci Eq. (3) v_SDP = {r_sdp['v']:.10f} (exact = 1.0, proj?={r_sdp['is_exact_projective']})")

    # 2. Verify every step of the 4-line operator proof
    F2 = np.zeros((4, 4), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            F2[2 * i + j, 2 * j + i] = 1.0
    P_sym2 = 0.5 * (np.eye(4) + F2)
    P_asym2 = 0.5 * (np.eye(4) - F2)

    def perm_AB(M_A, M_B):
        T = np.kron(M_A, M_B).reshape(2, 2, 2, 2, 2, 2, 2, 2)
        T = np.transpose(T, (0, 2, 1, 3, 4, 6, 5, 7))
        return T.reshape(16, 16)

    F4 = perm_AB(F2, F2)
    Q = [perm_AB(2.0 * P_sym2 - (np.kron(w[k], I2) + np.kron(I2, w[k])), P_asym2) for k in range(4)]

    max_asym_err = max(np.linalg.norm(F4 @ Q[k] + Q[k]) for k in range(4))
    min_pair_eig = min(float(np.min(np.linalg.eigvalsh(Q[j] + Q[k]))) for j in range(4) for k in range(j + 1, 4))
    max_pt_err = 0.0
    for k in range(4):
        pt = sum(Q[k][np.ix_([4 * i + j for i in range(4)], [4 * i + j for i in range(4)])] for j in range(4))
        max_pt_err = max(max_pt_err, float(np.linalg.norm(pt - (1.5 * I4 - W[k]))))

    assert max_asym_err < 1e-13
    assert min_pair_eig > -1e-13
    assert max_pt_err < 1e-13
    print(f"[2] Upper-bound operator identity verified:")
    print(f"    ||F Q_k + Q_k||_max      = {max_asym_err:.2e}  (Q_k supported on Asym^2(C^4))")
    print(f"    min eig(Q_j + Q_k)       = {min_pair_eig:+.2e}  (Q_j + Q_k >= 0 for all j != k)")
    print(f"    ||Tr_2(Q_k) - (3/2-W)||  = {max_pt_err:.2e}")

    # Check degenerate PVM bound 4*sqrt(2) < 6
    max_diff_norm = max(float(np.linalg.norm(W[j] - W[k], ord=2)) for j in range(4) for k in range(j + 1, 4))
    assert abs(max_diff_norm - 2 * np.sqrt(2)) < 1e-13
    print(f"    Degenerate PVM bound     = 2 * ||W_j - W_k||_inf = {2*max_diff_norm:.6f} < 6.000000")

    # 3. Verify explicit 4-PVM decomposition at v = sqrt(3)/2
    Ms = [(I2 + w[k]) / (2.0 * np.sqrt(2.0)) for k in range(4)]
    U = np.column_stack([M.reshape(4) for M in Ms])
    unitarity_err = float(np.linalg.norm(U.conj().T @ U - I4))
    assert unitarity_err < 1e-14

    E_sim = [np.zeros((4, 4), dtype=np.complex128) for _ in range(4)]
    for g in [I2, X, Y, Z]:
        Ug = np.kron(I2, g) @ U
        for k in range(4):
            u = Ug[:, k]
            E_sim[k] += 0.25 * np.outer(u, u.conj())

    v_star = np.sqrt(3.0) / 2.0
    E_target = [v_star * E[k] + (1.0 - v_star) * (0.25 * I4) for k in range(4)]
    sim_err = max(float(np.linalg.norm(A - B)) for A, B in zip(E_sim, E_target))
    assert sim_err < 1e-14
    print(f"[3] Explicit 4-PVM entangled decomposition at v* = sqrt(3)/2 = {v_star:.10f}:")
    print(f"    Unitarity error          = {unitarity_err:.2e}")
    print(f"    Decomposition max error  = {sim_err:.2e}")
    print(f"[4] EXACT GAP v_SDP - v*     = {1.0 - v_star:.10f}")


if __name__ == "__main__":
    verify_all()
