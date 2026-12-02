"""
Exact Cobucci et al. (PRL 136, 060201, 2026) SDP relaxation for projective simulability
of d-dimensional n-outcome POVMs, implemented directly via CVXPY + MOSEK.

Key mathematical fact:
  E = {E_a}_{a=1}^n (E_a >= 0, sum_a E_a = I_d)
  Depolarized POVM: Phi_v(E_a) = v E_a + ((1 - v) / d) Tr(E_a) I_d.

  Necessary condition (exact for d=2, 3; outer relaxation for d >= 4):
    max v
    s.t. Phi_v(E_a) = sum_{r} F_{a|r}           for all a = 1..n
         sum_a F_{a|r} = q_r I_d                for all rank-vectors r (sum_a r_a = d, r_a >= 0)
         Tr(F_{a|r}) = q_r r_a                  for all a, r
         F_{a|r} >= 0                           for all a, r (with F_{a|r} = 0 whenever r_a = 0)
         q_r >= 0

  Optimizations:
  - Only allocate PSD matrices F_{a|r} when 1 <= r_a <= d - 1.
  - When r has a single nonzero entry r_a = d (deterministic outcome a), F_{a|r} = q_r I_d
    is represented by a single nonnegative scalar q_a >= 0!
  - When r has two nonzero entries (r_a, r_b), F_{b|r} = q_r I_d - F_{a|r}, so only ONE
    matrix variable F_{a|r} with 0 <= F_{a|r} <= q_r I_d is needed (actually keeping both
    or substituting gives identical value; we keep clean explicit PSD blocks with zero
    unnecessary blocks, and also support vectorized / sparse MOSEK construction).
"""

from itertools import combinations_with_replacement, permutations
from collections import Counter
import numpy as np
import cvxpy as cp


def generate_rank_vectors(n: int, d: int):
    """
    Generate all rank-vectors r = (r_0, ..., r_{n-1}) with r_a in Z_{>=0}, sum r_a = d,
    represented sparsely as tuples of (outcome_idx, rank) pairs with rank > 0.
    Total count is C(n + d - 1, d).
    """
    vecs = []
    for comb in combinations_with_replacement(range(n), d):
        cnt = Counter(comb)
        vecs.append(tuple(sorted(cnt.items())))
    return vecs


def solve_depol_sdp(E_list, solver=cp.MOSEK, verbose=False, return_dual=True):
    """
    Compute upper bound v_sdp(E) on the depolarizing projective-simulability threshold v*(E)
    using Cobucci et al. Eq. (18).

    Parameters
    ----------
    E_list : list of (d, d) complex Hermitian numpy arrays summing to I_d.

    Returns
    -------
    dict with keys:
      'v': float (optimal visibility upper bound)
      'status': str
      'gammas': list of (d, d) Hermitian dual witness matrices Gamma_a (if return_dual)
      'is_exact_projective': bool (whether primal F_{a|r} / q_r are all projectors)
      'max_proj_err': float (max ||P^2 - P||_F over active rank vectors)
      'active_rank_vectors': list of (r_sparse, q_r, [F_{a|r}])
    """
    n = len(E_list)
    d = E_list[0].shape[0]
    I_d = np.eye(d, dtype=np.complex128)
    traces = [float(np.real(np.trace(E))) for E in E_list]

    rank_vecs = generate_rank_vectors(n, d)
    num_r = len(rank_vecs)

    v = cp.Variable(name="v")
    q = cp.Variable(num_r, nonneg=True, name="q")

    # Build sparse F_{a|r} variables
    # For single-outcome r = ((a, d),), F_{a|r} = q[idx] * I_d (no matrix variable needed)
    outcome_sums = [[] for _ in range(n)]
    constraints = []
    F_vars = {}  # (r_idx, a) -> cp.Variable

    for r_idx, r_sparse in enumerate(rank_vecs):
        if len(r_sparse) == 1:
            a, ra = r_sparse[0]
            outcome_sums[a].append(q[r_idx] * I_d)
        else:
            r_mats = []
            for a, ra in r_sparse:
                F = cp.Variable((d, d), hermitian=True)
                F_vars[(r_idx, a)] = F
                constraints.append(F >> 0)
                constraints.append(cp.real(cp.trace(F)) == q[r_idx] * ra)
                outcome_sums[a].append(F)
                r_mats.append(F)
            constraints.append(cp.sum(r_mats) == q[r_idx] * I_d)

    # Matching depolarized POVM constraints (track them for dual extraction!)
    match_constrs = []
    for a in range(n):
        lhs = v * E_list[a] + ((1 - v) * traces[a] / d) * I_d
        rhs = cp.sum(outcome_sums[a])
        c = (lhs == rhs)
        match_constrs.append(c)
        constraints.append(c)

    prob = cp.Problem(cp.Maximize(v), constraints)
    prob.solve(solver=solver, verbose=verbose)

    res = {
        "v": float(v.value) if v.value is not None else np.nan,
        "status": prob.status,
    }

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return res

    if return_dual:
        # In CVXPY, dual of (lhs - rhs == 0) gives Hermitian matrix multiplier
        # Check sign convention via W(E) = sum Tr(Gamma_a E_a)
        gammas = []
        for c in match_constrs:
            G = np.array(c.dual_value, dtype=np.complex128)
            G = 0.5 * (G + G.conj().T)
            gammas.append(G)
        # Verify sign: in Cobucci Eq. (24), 1 + sum Tr(Gamma_a E_a) = v_opt
        # and (1/d) sum Tr(E_a) Tr(Gamma_a) = v_opt.
        val_pos = 1.0 + sum(np.real(np.trace(G @ E)) for G, E in zip(gammas, E_list))
        val_neg = 1.0 - sum(np.real(np.trace(G @ E)) for G, E in zip(gammas, E_list))
        if abs(val_neg - res["v"]) < abs(val_pos - res["v"]):
            gammas = [-G for G in gammas]
        res["gammas"] = gammas
        res["dual_check_v"] = 1.0 + sum(np.real(np.trace(G @ E)) for G, E in zip(gammas, E_list))

    # Check if primal solution is already an exact projective decomposition
    q_val = q.value
    max_proj_err = 0.0
    n_active = 0
    for r_idx, r_sparse in enumerate(rank_vecs):
        qr = float(q_val[r_idx])
        if qr > 1e-7:
            n_active += 1
            if len(r_sparse) > 1:
                for a, ra in r_sparse:
                    P = F_vars[(r_idx, a)].value / qr
                    err = float(np.linalg.norm(P @ P - P, "fro"))
                    if err > max_proj_err:
                        max_proj_err = err
    res["n_active"] = n_active
    res["max_proj_err"] = max_proj_err
    res["is_exact_projective"] = (max_proj_err < 1e-4)
    return res


def optimize_povm_for_witness(gammas, solver=cp.MOSEK):
    """
    Given a valid dual witness {Gamma_a}_{a=1}^n from Eq. (24), find the POVM E
    that minimizes W(Phi_v) or equivalently minimizes the visibility bound implied by Gamma:
    Recall from Eq. (26):
      W(Phi_v(E)) = v * sum Tr(Gamma_a E_a) + (1 - v)/d * sum Tr(E_a) Tr(Gamma_a) >= 0 for all projective E.
    For fixed {Gamma_a}, the visibility upper bound implied by this witness on any POVM E is:
      v_W(E) = [ (1/d) sum Tr(E_a) Tr(Gamma_a) ] / [ (1/d) sum Tr(E_a) Tr(Gamma_a) - sum Tr(Gamma_a E_a) ]
    Notice that minimizing W(E) = sum Tr(Gamma_a E_a) (Cobucci step (iii)) minimizes v_W(E) when
    Tr(Gamma_a) are equal, OR better yet: we can directly minimize the fractional linear objective
    v_W(E) via a Charnes-Cooper transformation as an EXACT SDP!
      Let S_a = (1/d) Tr(Gamma_a) I_d - Gamma_a.
      Then v_W(E) = (sum Tr( (Tr(Gamma_a)/d I_d) E_a )) / (sum Tr(S_a E_a)).
      Setting t * E_a = X_a >= 0, sum X_a = t I_d, sum Tr(S_a X_a) = 1:
      min_{t >= 0, X_a >= 0} (1/d) sum_a Tr(Gamma_a) Tr(X_a)   <-- EXACT fractional SDP!
    """
    n = len(gammas)
    d = gammas[0].shape[0]
    I_d = np.eye(d, dtype=np.complex128)

    trG = [float(np.real(np.trace(G))) / d for G in gammas]
    S_list = [trG[a] * I_d - gammas[a] for a in range(n)]

    t = cp.Variable(nonneg=True)
    X = [cp.Variable((d, d), hermitian=True) for _ in range(n)]
    constraints = [X[a] >> 0 for a in range(n)]
    constraints.append(cp.sum(X) == t * I_d)
    constraints.append(cp.sum([cp.real(cp.trace(S_list[a] @ X[a])) for a in range(n)]) == 1.0)
    obj = cp.Minimize(cp.sum([trG[a] * cp.real(cp.trace(X[a])) for a in range(n)]))
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=solver)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or t.value is None or t.value <= 1e-12:
        # Fallback: standard linear minimization of sum Tr(Gamma_a E_a)
        E_vars = [cp.Variable((d, d), hermitian=True) for _ in range(n)]
        cons = [E_vars[a] >> 0 for a in range(n)] + [cp.sum(E_vars) == I_d]
        prob2 = cp.Problem(cp.Minimize(cp.sum([cp.real(cp.trace(gammas[a] @ E_vars[a])) for a in range(n)])), cons)
        prob2.solve(solver=solver)
        E_out = [0.5 * (E.value + E.value.conj().T) for E in E_vars]
        return E_out, np.nan

    E_out = [0.5 * (X[a].value + X[a].value.conj().T) / float(t.value) for a in range(n)]
    return E_out, float(prob.value)


def make_sic_d2():
    """Tetrahedron qubit SIC-POVM (4 outcomes)."""
    vecs = [
        np.array([1, 0], dtype=np.complex128),
        np.array([1 / np.sqrt(3), np.sqrt(2 / 3)], dtype=np.complex128),
        np.array([1 / np.sqrt(3), np.sqrt(2 / 3) * np.exp(2j * np.pi / 3)], dtype=np.complex128),
        np.array([1 / np.sqrt(3), np.sqrt(2 / 3) * np.exp(4j * np.pi / 3)], dtype=np.complex128),
    ]
    return [0.5 * np.outer(v, v.conj()) for v in vecs]


def make_weyl_heisenberg(d: int):
    """Weyl-Heisenberg shift X and clock Z in dimension d."""
    w = np.exp(2j * np.pi / d)
    X = np.zeros((d, d), dtype=np.complex128)
    for j in range(d):
        X[(j + 1) % d, j] = 1.0
    Z = np.diag([w ** j for j in range(d)])
    return X, Z


def make_wh_covariant_povm(fiducial: np.ndarray):
    """Generate d^2-outcome rank-1 Weyl-Heisenberg covariant POVM from unit fiducial."""
    d = len(fiducial)
    fid = fiducial / np.linalg.norm(fiducial)
    X, Z = make_weyl_heisenberg(d)
    E = []
    for a in range(d):
        for b in range(d):
            D = np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)
            v = D @ fid
            E.append((1.0 / d) * np.outer(v, v.conj()))
    return E


def make_hesse_sic_d3():
    """Hesse SIC-POVM in d=3 (fiducial (0, 1, -1)/sqrt(2))."""
    fid = np.array([0, 1, -1], dtype=np.complex128) / np.sqrt(2)
    return make_wh_covariant_povm(fid)


def make_norrell_sic_d3():
    """Norrell SIC-POVM in d=3 (fiducial (0, 1, 1)/sqrt(2))."""
    fid = np.array([0, 1, 1], dtype=np.complex128) / np.sqrt(2)
    return make_wh_covariant_povm(fid)


def make_sic_d4():
    """Standard d=4 SIC-POVM (4a) from Cobucci et al. footnote / Zauner fiducial."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    z = np.exp(1j * np.pi / 4.0)
    # Use Cobucci et al. exact formula:
    # sqrt(2)|0> + [z(1-z)(phi^{3/2} + z_bar)]|1> + (2 - sqrt(2))i|2> + [z(1-z)(phi^{3/2} - z_bar)]|3>
    c0 = np.sqrt(2.0)
    c1 = z * (1.0 - z) * (phi ** 1.5 + np.conj(z))
    c2 = (2.0 - np.sqrt(2.0)) * 1j
    c3 = z * (1.0 - z) * (phi ** 1.5 - np.conj(z))
    fid = np.array([c0, c1, c2, c3], dtype=np.complex128)
    fid = fid / np.linalg.norm(fid)
    return make_wh_covariant_povm(fid)


def make_flagged_povm(E_sub, d_total: int):
    """Embed a d_sub-dimensional POVM into d_total dimensions with orthogonal flag projectors."""
    d_sub = E_sub[0].shape[0]
    assert d_total >= d_sub
    out = []
    for E in E_sub:
        M = np.zeros((d_total, d_total), dtype=np.complex128)
        M[:d_sub, :d_sub] = E
        out.append(M)
    for k in range(d_sub, d_total):
        M = np.zeros((d_total, d_total), dtype=np.complex128)
        M[k, k] = 1.0
        out.append(M)
    return out


def verify_povm(E_list, tol=1e-9):
    d = E_list[0].shape[0]
    S = sum(E_list)
    err_sum = np.linalg.norm(S - np.eye(d), "fro")
    min_eig = min(np.linalg.eigvalsh(0.5 * (E + E.conj().T)).min() for E in E_list)
    assert err_sum < tol, f"POVM sum error {err_sum}"
    assert min_eig > -tol, f"POVM not PSD: min_eig={min_eig}"
    return True
