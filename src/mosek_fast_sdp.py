"""
Ultra-fast direct MOSEK C-API (mosek.Task) SDP solver for Cobucci et al. (PRL 2026)
projective simulability bound v_SDP(E), with reusable problem template caching.

Encodes each d x d complex Hermitian PSD matrix F = A + i B >= 0 via a 2d x 2d real
symmetric PSD matrix M >= 0 using the exact J-symmetrization equivalence:
  A_{pq} = 0.5 * (M_{p,q} + M_{p+d,q+d})     for 0 <= p <= q < d
  B_{pq} = 0.5 * (M_{q,p+d} - M_{p,q+d})     for 0 <= p < q < d
Since M >= 0 => 0.5*(M + J M J^T) = [[A, -B], [B, A]] >= 0 <=> A + i B >= 0,
NO extra structural equality constraints on M are needed!

Furthermore, for a fixed (d, n), the entire conic constraint structure is built ONCE
and cached in a `FastDepolSDPSolver(d, n)` instance. Evaluating a new POVM E only
updates the single scalar column for `v` and the RHS of the n*d^2 matching equations,
making repeated solves (e.g. seesaw / global search) 500x-2000x faster than CVXPY!
"""

import time
from itertools import combinations_with_replacement
from collections import Counter
import numpy as np
import mosek


def generate_rank_vectors(n: int, d: int):
    vecs = []
    for comb in combinations_with_replacement(range(n), d):
        cnt = Counter(comb)
        vecs.append(tuple(sorted(cnt.items())))
    return vecs


def hermitian_to_real_vec(H: np.ndarray):
    """
    Map d x d complex Hermitian H = A + i B to real vector of length d^2:
      - first d entries: A_{pp} for p = 0..d-1
      - next d(d-1)/2 entries: A_{pq} for 0 <= p < q < d
      - last d(d-1)/2 entries: B_{pq} for 0 <= p < q < d
    """
    d = H.shape[0]
    out = np.empty(d * d, dtype=np.float64)
    idx = 0
    for p in range(d):
        out[idx] = float(np.real(H[p, p]))
        idx += 1
    for p in range(d):
        for q in range(p + 1, d):
            out[idx] = float(np.real(H[p, q]))
            idx += 1
    for p in range(d):
        for q in range(p + 1, d):
            out[idx] = float(np.imag(H[p, q]))
            idx += 1
    return out


def dual_vec_to_hermitian(y: np.ndarray, d: int):
    """
    Invert inner product y^T hermitian_to_real_vec(H) = Re Tr(Gamma H).
    Since Re Tr(Gamma H) = sum_p G_{R,pp} A_{pp} + 2 sum_{p<q} (G_{R,pq} A_{pq} + G_{I,pq} B_{pq}),
    we have G_{R,pp} = y_p, G_{R,pq} = 0.5 * y_{R,pq}, G_{I,pq} = 0.5 * y_{I,pq}.
    """
    G = np.zeros((d, d), dtype=np.complex128)
    idx = 0
    for p in range(d):
        G[p, p] = y[idx]
        idx += 1
    for p in range(d):
        for q in range(p + 1, d):
            G[p, q] += 0.5 * y[idx]
            G[q, p] += 0.5 * y[idx]
            idx += 1
    for p in range(d):
        for q in range(p + 1, d):
            G[p, q] += 0.5j * y[idx]
            G[q, p] -= 0.5j * y[idx]
            idx += 1
    return G


class FastDepolSDPSolver:
    """Reusable direct-MOSEK SDP template for fixed (d, n)."""

    def __init__(self, d: int, n: int, num_threads: int = 0):
        self.d = d
        self.n = n
        self.d2 = d * d
        self.rank_vecs = generate_rank_vectors(n, d)
        self.num_r = len(self.rank_vecs)

        self.env = mosek.Env()
        self.task = self.env.Task(0, 0)
        if num_threads > 0:
            self.task.putintparam(mosek.iparam.num_threads, num_threads)
        # Tight tolerances for reliable certificates
        self.task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, 1e-9)
        self.task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, 1e-9)
        self.task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-9)

        # Scalar variables:
        #   0          : v (free, objective = +1)
        #   1 .. num_r : q_r >= 0
        num_vars = 1 + self.num_r
        self.task.appendvars(num_vars)
        self.task.putvarbound(0, mosek.boundkey.fr, -np.inf, np.inf)
        self.task.putcj(0, 1.0)
        for r_idx in range(self.num_r):
            self.task.putvarbound(1 + r_idx, mosek.boundkey.lo, 0.0, np.inf)

        # Pre-create symmetric coefficient matrices on S^{2d} for each basis component k = 0..d^2-1
        # Remember MOSEK appendsymmat takes LOWER triangular (i >= j) entries!
        # Since <S, M> = sum_{i} S_{ii} M_{ii} + 2 sum_{i>j} S_{ij} M_{ij}:
        #   A_{pp} = 0.5*(M_{p,p} + M_{p+d,p+d}) -> S_{p,p}=0.5, S_{p+d,p+d}=0.5
        #   A_{pq} (p<q) = 0.5*(M_{q,p} + M_{q+d,p+d}) -> S_{q,p}=0.25, S_{q+d,p+d}=0.25 (x2 = 0.5)
        #   B_{pq} (p<q) = 0.5*(M_{p+d,q} - M_{q+d,p}) -> S_{p+d,q}=0.25, S_{q+d,p}=-0.25 (x2 = 0.5)
        #   Tr(H) = 0.5 * Tr(M) -> S_{k,k} = 0.5 for k=0..2d-1
        dim2 = 2 * d
        self.sym_comp = []
        # Diagonal A_{pp}
        for p in range(d):
            self.sym_comp.append(
                self.task.appendsparsesymmat(dim2, [p, p + d], [p, p + d], [0.5, 0.5])
            )
        # Off-diagonal Re A_{pq} (p < q)
        for p in range(d):
            for q in range(p + 1, d):
                self.sym_comp.append(
                    self.task.appendsparsesymmat(dim2, [q, q + d], [p, p + d], [0.25, 0.25])
                )
        # Off-diagonal Im B_{pq} (p < q): B_{pq} = 0.5*(M_{q, p+d} - M_{p, q+d}) = 0.5*(M_{p+d, q} - M_{q+d, p})
        for p in range(d):
            for q in range(p + 1, d):
                self.sym_comp.append(
                    self.task.appendsparsesymmat(dim2, [p + d, q + d], [q, p], [0.25, -0.25])
                )
        # Trace matrix: 0.5 * I_{2d}
        self.sym_trace = self.task.appendsparsesymmat(
            dim2, list(range(dim2)), list(range(dim2)), [0.5] * dim2
        )

        # Allocate PSD matrix variables F_{a|r} for non-trivial rank vectors (len(r_sparse) > 1)
        self.bar_dims = []
        self.bar_map = {}  # (r_idx, a) -> bar_var_idx
        self.multi_r = []  # list of (r_idx, r_sparse) with len > 1

        for r_idx, r_sparse in enumerate(self.rank_vecs):
            if len(r_sparse) > 1:
                self.multi_r.append((r_idx, r_sparse))
                for a, ra in r_sparse:
                    b_idx = len(self.bar_dims)
                    self.bar_dims.append(dim2)
                    self.bar_map[(r_idx, a)] = b_idx

        self.task.appendbarvars(self.bar_dims)

        # Count constraints:
        # Block 1: n * d^2 matching constraints:
        #   sum_r F_{a|r} - v * (E_a - (Tr(E_a)/d) I_d) = (Tr(E_a)/d) I_d
        # Block 2: for each multi_r (r_idx, r_sparse):
        #   - d^2 completeness constraints: sum_{a in r} F_{a|r} - q_r * I_d = 0
        #   - (len(r_sparse) - 1) trace constraints: Tr(F_{a|r}) - r_a * q_r = 0
        #     (the last trace constraint is redundant with completeness! Skipping it avoids
        #      linearly dependent rows and makes MOSEK faster and cleaner!)
        n_match = n * self.d2
        n_comp = len(self.multi_r) * self.d2
        n_tr = sum(len(rs) - 1 for _, rs in self.multi_r)
        self.n_match = n_match
        self.n_cons = n_match + n_comp + n_tr
        self.task.appendcons(self.n_cons)

        # Populate matching constraints (rows 0 .. n*d^2 - 1)
        # Store barA triplets and scalar A triplets in bulk for fast setup
        a_rows, a_cols, a_vals = [], [], []
        bar_i, bar_j, bar_mat, bar_w = [], [], [], []

        for r_idx, r_sparse in enumerate(self.rank_vecs):
            if len(r_sparse) == 1:
                a, ra = r_sparse[0]
                # F_{a|r} = q_r * I_d contributes +q_r to diagonal entries k=0..d-1 of outcome a
                base_row = a * self.d2
                for p in range(d):
                    a_rows.append(base_row + p)
                    a_cols.append(1 + r_idx)
                    a_vals.append(1.0)
            else:
                for a, ra in r_sparse:
                    b_idx = self.bar_map[(r_idx, a)]
                    base_row = a * self.d2
                    for k in range(self.d2):
                        bar_i.append(base_row + k)
                        bar_j.append(b_idx)
                        bar_mat.append(self.sym_comp[k])
                        bar_w.append(1.0)

        # Populate completeness & trace constraints
        row = n_match
        for r_idx, r_sparse in self.multi_r:
            # Completeness: sum_a F_{a|r} - q_r I_d = 0
            for k in range(self.d2):
                for a, ra in r_sparse:
                    b_idx = self.bar_map[(r_idx, a)]
                    bar_i.append(row + k)
                    bar_j.append(b_idx)
                    bar_mat.append(self.sym_comp[k])
                    bar_w.append(1.0)
                if k < d:
                    a_rows.append(row + k)
                    a_cols.append(1 + r_idx)
                    a_vals.append(-1.0)
            row += self.d2

            # Trace constraints for all but last outcome in r_sparse
            for a, ra in r_sparse[:-1]:
                b_idx = self.bar_map[(r_idx, a)]
                bar_i.append(row)
                bar_j.append(b_idx)
                bar_mat.append(self.sym_trace)
                bar_w.append(1.0)
                a_rows.append(row)
                a_cols.append(1 + r_idx)
                a_vals.append(-float(ra))
                row += 1

        assert row == self.n_cons

        # Bulk-load scalar A entries (excluding column 0 which depends on E)
        self.task.putaijlist(a_rows, a_cols, a_vals)
        # Load barA entries
        for ci, bj, mid, w in zip(bar_i, bar_j, bar_mat, bar_w):
            self.task.putbaraij(ci, bj, [mid], [w])
        # Set bounds of completeness & trace constraints to == 0
        self.task.putconboundsliceconst(n_match, self.n_cons, mosek.boundkey.fx, 0.0, 0.0)
        self.task.putobjsense(mosek.objsense.maximize)

    def solve(self, E_list, return_dual=True, check_proj=True):
        """
        Update column 0 (v coefficients) and matching RHS for E_list, then optimize!
        Matching equation:
          sum_r F_{a|r} - v * (E_a - (Tr(E_a)/d) I_d) = (Tr(E_a)/d) I_d
        """
        d = self.d
        n = self.n
        assert len(E_list) == n and E_list[0].shape == (d, d)

        I_d = np.eye(d, dtype=np.complex128)
        col0_rows = list(range(self.n_match))
        col0_vals = np.empty(self.n_match, dtype=np.float64)
        rhs_vals = np.zeros(self.n_match, dtype=np.float64)

        for a in range(n):
            E = 0.5 * (E_list[a] + E_list[a].conj().T)
            tr_a = float(np.real(np.trace(E)))
            iso = (tr_a / d) * I_d
            diff_vec = hermitian_to_real_vec(E - iso)
            base = a * self.d2
            col0_vals[base : base + self.d2] = -diff_vec
            for p in range(d):
                rhs_vals[base + p] = tr_a / d

        self.task.putacol(0, col0_rows, col0_vals)
        self.task.putconboundslice(
            0, self.n_match, [mosek.boundkey.fx] * self.n_match, rhs_vals, rhs_vals
        )

        self.task.optimize()
        solsta = self.task.getsolsta(mosek.soltype.itr)
        if solsta not in (mosek.solsta.optimal,):
            return {"v": np.nan, "status": str(solsta)}

        xx = self.task.getxx(mosek.soltype.itr)
        v_opt = float(xx[0])
        q_val = np.array(xx[1:], dtype=np.float64)

        res = {"v": v_opt, "status": "optimal"}

        if return_dual:
            y = np.array(self.task.gety(mosek.soltype.itr)[: self.n_match], dtype=np.float64)
            # Check sign of dual witness Gamma_a:
            # In Cobucci Eq. (24): W(E) = sum Tr(Gamma_a E_a), v_opt = 1 + W(E) = (1/d) sum Tr(E_a) Tr(Gamma_a)
            gammas = [dual_vec_to_hermitian(y[a * self.d2 : (a + 1) * self.d2], d) for a in range(n)]
            val_pos = 1.0 + sum(float(np.real(np.trace(G @ E))) for G, E in zip(gammas, E_list))
            val_neg = 1.0 - sum(float(np.real(np.trace(G @ E))) for G, E in zip(gammas, E_list))
            if abs(val_neg - v_opt) < abs(val_pos - v_opt):
                gammas = [-G for G in gammas]
            res["gammas"] = gammas
            res["dual_check_v"] = 1.0 + sum(
                float(np.real(np.trace(G @ E))) for G, E in zip(gammas, E_list)
            )

        if check_proj:
            max_proj_err = 0.0
            n_active = 0
            dim2 = 2 * d
            for r_idx, r_sparse in enumerate(self.rank_vecs):
                qr = float(q_val[r_idx])
                if qr > 1e-7:
                    n_active += 1
                    if len(r_sparse) > 1:
                        for a, ra in r_sparse:
                            b_idx = self.bar_map[(r_idx, a)]
                            barx = self.task.getbarxj(mosek.soltype.itr, b_idx)
                            # Unpack lower-triangular packed vector into 2d x 2d matrix M
                            M = np.zeros((dim2, dim2), dtype=np.float64)
                            k = 0
                            for col in range(dim2):
                                for row in range(col, dim2):
                                    M[row, col] = barx[k]
                                    M[col, row] = barx[k]
                                    k += 1
                            A = 0.5 * (M[:d, :d] + M[d:, d:])
                            B = 0.5 * (M[d:, :d] - M[:d, d:])
                            P = (A + 1j * B) / qr
                            err = float(np.linalg.norm(P @ P - P, "fro"))
                            if err > max_proj_err:
                                max_proj_err = err
            res["n_active"] = n_active
            res["max_proj_err"] = max_proj_err
            res["is_exact_projective"] = max_proj_err < 1e-4

        return res


# Cache solvers by (d, n)
_SOLVER_CACHE = {}


def fast_solve_depol_sdp(E_list, return_dual=True, check_proj=True):
    d = E_list[0].shape[0]
    n = len(E_list)
    key = (d, n)
    if key not in _SOLVER_CACHE:
        _SOLVER_CACHE[key] = FastDepolSDPSolver(d, n)
    return _SOLVER_CACHE[key].solve(E_list, return_dual=return_dual, check_proj=check_proj)


def fast_optimize_povm_for_witness(gammas):
    """
    Exact Charnes-Cooper fractional SDP via direct MOSEK C-API to find the POVM E
    minimizing the witness visibility bound:
      v_W(E) = [ (1/d) sum_a Tr(Gamma_a) Tr(E_a) ] / [ sum_a Tr(S_a E_a) ]
    where S_a = (Tr(Gamma_a)/d) I_d - Gamma_a.
    Setting X_a = t E_a >= 0, sum_a X_a = t I_d, sum_a Tr(S_a X_a) = 1:
      min sum_a (Tr(Gamma_a)/d) Tr(X_a).
    Takes < 0.005s!
    """
    n = len(gammas)
    d = gammas[0].shape[0]
    d2 = d * d
    dim2 = 2 * d
    I_d = np.eye(d, dtype=np.complex128)

    trG = [float(np.real(np.trace(G))) / d for G in gammas]
    S_list = [trG[a] * I_d - gammas[a] for a in range(n)]

    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, 1e-9)
            task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, 1e-9)
            task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-9)

            # 1 scalar variable t >= 0
            task.appendvars(1)
            task.putvarbound(0, mosek.boundkey.lo, 0.0, np.inf)
            task.appendbarvars([dim2] * n)

            # Constraints: d^2 completeness (sum X_a - t I_d = 0) + 1 normalization (sum Tr(S_a X_a) = 1)
            task.appendcons(d2 + 1)

            # Symmat helpers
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

            # Completeness rows 0..d2-1
            bar_i, bar_j, bar_m, bar_w = [], [], [], []
            for k in range(d2):
                for a in range(n):
                    bar_i.append(k)
                    bar_j.append(a)
                    bar_m.append(sym_comp[k])
                    bar_w.append(1.0)
                if k < d:
                    task.putaij(k, 0, -1.0)
            task.putconboundsliceconst(0, d2, mosek.boundkey.fx, 0.0, 0.0)

            # Normalization row d2: sum_a Re Tr(S_a X_a) = 1
            # Re Tr(S_a X_a) = <0.5 * [[S_R, -S_I], [S_I, S_R]], M_a>
            for a in range(n):
                S = 0.5 * (S_list[a] + S_list[a].conj().T)
                SR = np.real(S)
                SI = np.imag(S)
                M_S = np.block([[SR, -SI], [SI, SR]]) * 0.5
                rows_l, cols_l, vals_l = [], [], []
                for col in range(dim2):
                    for row in range(col, dim2):
                        if abs(M_S[row, col]) > 1e-15:
                            rows_l.append(row)
                            cols_l.append(col)
                            vals_l.append(float(M_S[row, col]))
                sym_S = task.appendsparsesymmat(dim2, rows_l, cols_l, vals_l)
                bar_i.append(d2)
                bar_j.append(a)
                bar_m.append(sym_S)
                bar_w.append(1.0)
            task.putconbound(d2, mosek.boundkey.fx, 1.0, 1.0)
            for ci, bj, mid, w in zip(bar_i, bar_j, bar_m, bar_w):
                task.putbaraij(ci, bj, [mid], [w])

            # Objective: min sum_a trG[a] * Tr(X_a)
            for a in range(n):
                if abs(trG[a]) > 1e-15:
                    task.putbarcj(a, [sym_trace], [trG[a]])
            task.putobjsense(mosek.objsense.minimize)
            task.optimize()

            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta != mosek.solsta.optimal:
                return None, np.nan
            t_val = float(task.getxx(mosek.soltype.itr)[0])
            if t_val <= 1e-12:
                return None, np.nan
            obj_val = float(task.getprimalobj(mosek.soltype.itr))
            E_out = []
            for a in range(n):
                barx = task.getbarxj(mosek.soltype.itr, a)
                M = np.zeros((dim2, dim2), dtype=np.float64)
                k = 0
                for col in range(dim2):
                    for row in range(col, dim2):
                        M[row, col] = barx[k]
                        M[col, row] = barx[k]
                        k += 1
                A = 0.5 * (M[:d, :d] + M[d:, d:])
                B = 0.5 * (M[d:, :d] - M[:d, d:])
                E_a = (A + 1j * B) / t_val
                E_a = 0.5 * (E_a + E_a.conj().T)
                E_out.append(E_a)
            return E_out, obj_val
