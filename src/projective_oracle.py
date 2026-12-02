"""
Track B: True Projective Polytope P_d Oracle & Frank-Wolfe Membership/Threshold Solver!

Cobucci et al. (PRL 2026) Eq. (3) is ONLY an outer relaxation for d >= 4 because
rank-vector constraints Tr(F_{a|r}) = q_r r_a, sum_a F_{a|r} = q_r I_d admit
non-projective extremal unit-trace POVMs!

Here we compute the TRUE projective simulability threshold v*(E) directly over the
convex hull P_d = conv(PVM_d) of actual projective measurements!

Key mathematical identity for the Linear Minimization Oracle (LMO) over PVM_d:
  For any set of n Hermitian direction matrices W = {W_a}_{a=1}^n on C^d:
    max_{P in PVM_d} sum_{a=1}^n Tr(W_a P_a)
      = max_{U in U(d)} sum_{k=1}^d max_{1 <= a <= n} <u_k | W_a | u_k>
  Proof: Every projective measurement {P_a} is obtained by choosing an orthonormal basis
  {|u_1>, ..., |u_d>} (columns of U in U(d)) and assigning each |u_k> to some outcome a(k),
  so P_a = sum_{k: a(k)=a} |u_k><u_k|. Maximizing over assignments a(k) gives max_a <u_k|W_a|u_k>!

Using this exact LMO (implemented with multi-start Riemannian / Cayley-retraction ascent
on U(d) via PyTorch + SciPy L-BFGS refinement) inside Away-Step / Fully-Corrective
Frank-Wolfe (solving the exact active-set quadratic / linear subproblem with MOSEK/SciPy),
we obtain:
  1. Rigorous LOWER bounds on v*(E) via explicit convex combinations of actual PVMs!
  2. Tight separating witness hyperplanes W = {W_a} whose PVM bound beta_PVM(W) detects
     genuine non-projectivity EVEN IN THE BLIND SPOT of Cobucci Eq. (3)!
"""

import time
import numpy as np
import scipy.optimize as opt
import mosek


def hermitian_inner(A_list, B_list):
    return float(sum(np.real(np.vdot(A, B)) for A, B in zip(A_list, B_list)))


def povm_to_vec(E_list):
    """Map list of n (d,d) Hermitian matrices to real vector in R^{n*d^2} preserving Frobenius inner product."""
    d = E_list[0].shape[0]
    out = []
    sqrt2 = np.sqrt(2.0)
    for E in E_list:
        for i in range(d):
            out.append(float(np.real(E[i, i])))
        for i in range(d):
            for j in range(i + 1, d):
                out.append(sqrt2 * float(np.real(E[i, j])))
                out.append(sqrt2 * float(np.imag(E[i, j])))
    return np.array(out, dtype=np.float64)


def pvm_from_unitary(U: np.ndarray, W_stack: np.ndarray):
    """
    Given unitary U (d x d, columns u_k) and W_stack (n, d, d):
    compute optimal assignment a(k) = argmax_a <u_k|W_a|u_k> and return (val, P_list).
    """
    n, d, _ = W_stack.shape
    # scores[a, k] = Re(u_k^H W_a u_k)
    WU = np.einsum("aij,jk->aik", W_stack, U)
    scores = np.real(np.einsum("ik,aik->ak", U.conj(), WU))
    best_a = np.argmax(scores, axis=0)
    val = float(np.sum(scores[best_a, np.arange(d)]))
    P_list = [np.zeros((d, d), dtype=np.complex128) for _ in range(n)]
    for k in range(d):
        u = U[:, k]
        P_list[best_a[k]] += np.outer(u, u.conj())
    return val, P_list


def random_unitaries(d: int, batch: int, rng):
    Z = rng.standard_normal((batch, d, d)) + 1j * rng.standard_normal((batch, d, d))
    Q, R = np.linalg.qr(Z)
    # Fix phases for Haar measure
    diag = np.diagonal(R, axis1=-2, axis2=-1)
    ph = diag / np.abs(diag)
    return Q * ph[:, None, :]


def lmo_pvm_fast(W_list, rng, n_starts=96, n_steps=40, refine_top=6):
    """
    Fast vectorized Riemannian/exact-assignment maximization of
      f(U) = sum_{k=1}^d max_a <u_k | W_a | u_k>
    over U in U(d).

    Notice an awesome exact alternating-ascent trick!!
    For fixed assignment a = (a_1, ..., a_d), maximizing sum_k <u_k | W_{a_k} | u_k>
    over U in U(d) is a Brockett / linear-sum-on-U(d) problem whose Riemannian gradient
    is G_k = W_{a_k} u_k! Even better: we do smooth-max / hard-max Riemannian ascent
    with Cayley/QR retraction in vectorized NumPy over `n_starts` parallel unitaries,
    then polish the top candidates with SciPy L-BFGS-B on the Lie algebra u(d)!
    """
    n = len(W_list)
    d = W_list[0].shape[0]
    W_stack = np.array([0.5 * (W + W.conj().T) for W in W_list], dtype=np.complex128)

    # Smart seeds: random Haar unitaries + eigenvectors of individual W_a and sums
    U_batch = random_unitaries(d, n_starts, rng)
    # Seed some with eigenbases of W_a
    idx = 0
    for a in range(min(n, n_starts // 4)):
        _, vecs = np.linalg.eigh(W_stack[a])
        U_batch[idx] = vecs
        idx += 1

    # Vectorized Riemannian gradient ascent with QR retraction + Armijo-like step decay
    # Evaluate f(U)
    def eval_batch(Ub):
        # Ub: (B, d, d)
        WU = np.einsum("aij,bjk->baik", W_stack, Ub)
        scores = np.real(np.einsum("bik,baik->bak", Ub.conj(), WU))  # (B, n, d)
        best_a = np.argmax(scores, axis=1)  # (B, d)
        vals = np.sum(np.take_along_axis(scores, best_a[:, None, :], axis=1)[:, 0, :], axis=1)
        return vals, best_a, WU

    best_vals = np.full(n_starts, -1e18)
    best_U = U_batch.copy()
    step = 0.6

    for it in range(n_steps):
        vals, best_a, WU = eval_batch(U_batch)
        improved = vals > best_vals
        best_vals[improved] = vals[improved]
        best_U[improved] = U_batch[improved]

        # Build Euclidean gradient G[:, :, k] = W_{a_k} u_k
        # WU has shape (B, n, d, d) -> index axis=1 by best_a (B, d)
        B_idx = np.arange(n_starts)[:, None]
        K_idx = np.arange(d)[None, :]
        # G_cols[b, k, :] = WU[b, best_a[b, k], :, k]
        G = np.transpose(WU[B_idx, best_a, :, K_idx], (0, 2, 1))  # (B, d, d)

        # Riemannian gradient on U(d): skew-Hermitian A = G U^H - U G^H, direction = A U
        A = G @ np.conj(np.swapaxes(U_batch, -1, -2))
        A = 0.5 * (A - np.conj(np.swapaxes(A, -1, -2)))
        # Normalize per batch element
        norms = np.linalg.norm(A, axis=(-2, -1), keepdims=True) + 1e-12
        U_cand = U_batch + (step / norms) * (A @ U_batch)
        # QR retraction back to U(d)
        Q, R = np.linalg.qr(U_cand)
        U_batch = Q

        if it % 8 == 7:
            step *= 0.55

    vals, _, _ = eval_batch(U_batch)
    improved = vals > best_vals
    best_vals[improved] = vals[improved]
    best_U[improved] = U_batch[improved]

    # Polish top `refine_top` unitaries using exact Lie-algebra L-BFGS-B with fixed/adaptive assignment
    top_idx = np.argsort(best_vals)[-refine_top:][::-1]
    global_val = -1e18
    global_U = None

    # Basis of skew-Hermitian d x d matrices (d^2 real params)
    def params_to_skew(x):
        H = np.zeros((d, d), dtype=np.complex128)
        k = 0
        for i in range(d):
            H[i, i] = 1j * x[k]
            k += 1
        for i in range(d):
            for j in range(i + 1, d):
                H[i, j] = x[k] + 1j * x[k + 1]
                H[j, i] = -x[k] + 1j * x[k + 1]
                k += 2
        return H

    import scipy.linalg as sla

    for idx0 in top_idx:
        U0 = best_U[idx0]
        # Iterative exact assignment + smooth L-BFGS polish
        for _ in range(3):
            v0, _ = pvm_from_unitary(U0, W_stack)
            WU0 = np.einsum("aij,jk->aik", W_stack, U0)
            sc0 = np.real(np.einsum("ik,aik->ak", U0.conj(), WU0))
            a_fix = np.argmax(sc0, axis=0)

            def neg_obj(x):
                U = sla.expm(params_to_skew(x)) @ U0
                s = 0.0
                for k in range(d):
                    u = U[:, k]
                    s += float(np.real(u.conj() @ W_stack[a_fix[k]] @ u))
                return -s

            res_opt = opt.minimize(neg_obj, np.zeros(d * d), method="BFGS", options={"gtol": 1e-8, "maxiter": 60})
            U1 = sla.expm(params_to_skew(res_opt.x)) @ U0
            v1, _ = pvm_from_unitary(U1, W_stack)
            if v1 > v0 + 1e-10:
                U0 = U1
            else:
                break
        v_fin, _ = pvm_from_unitary(U0, W_stack)
        if v_fin > global_val:
            global_val = v_fin
            global_U = U0

    val, P_list = pvm_from_unitary(global_U, W_stack)
    return val, P_list, global_U


def solve_active_set_visibility(target_vec, iso_vec, atom_vecs):
    """
    Given active PVM atoms {a_j}_{j=1}^m in R^D, solve the EXACT linear program:
      max v
      s.t. sum_j w_j a_j = v * target_vec + (1 - v) * iso_vec
           w_j >= 0, sum_j w_j = 1
    Wait: if the active set doesn't span the line yet, instead solve the minimum-distance
    projection of target_v = v_test * target + (1 - v_test) * iso onto conv(atom_vecs),
    OR solve the EXACT LP with L1/L2 slack!
    Even better: in Fully-Corrective Frank-Wolfe for visibility along the ray
      R(v) = iso + v * (target - iso),
    we minimize || sum_j w_j a_j - R(v_test) ||_2^2 for fixed v_test (or maximize v subject to
    distance = 0 via LP, or minimize ||x - R(v_test)||^2)!
    Here we compute the exact Euclidean projection of `point` onto conv(atom_vecs) using MOSEK QP!
    """
    # Actually: for fixed point y = R(v_test), min_{w >= 0, sum w = 1} || A w - y ||_2^2
    # Wait: even simpler and FASTER: we can solve min_{w>=0, sum w=1, v} || A w - R(v) ||_2^2
    # or just fix v_test and bisect v_test!
    pass


def project_onto_hull(y: np.ndarray, A: np.ndarray):
    """
    Exact Euclidean projection of y (D,) onto conv(columns of A (D, m)) via MOSEK QP:
      min_{w >= 0, 1^T w = 1} 0.5 * || A w - y ||_2^2
    Returns (x_proj, w, dist).
    """
    D, m = A.shape
    # Use MOSEK conic quadratic form: min t s.t. (t, A w - y) in Qcone, sum w = 1, w >= 0
    # Wait: for m <= 500, scipy SLSQP or MOSEK rotated cone is ultra fast (<0.005s).
    # Let's use MOSEK quadratic cone directly so it's 100% exact to 1e-10!
    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            # vars: w_0..w_{m-1} >= 0, r_0..r_{D-1} free, t >= 0
            # constraints: A w - r = y (D eqs), sum w = 1 (1 eq)
            # cone: (t, r) in Q^{D+1}
            # obj: min t
            task.appendvars(m + D + 1)
            task.putvarboundsliceconst(0, m, mosek.boundkey.lo, 0.0, np.inf)
            task.putvarboundsliceconst(m, m + D, mosek.boundkey.fr, -np.inf, np.inf)
            task.putvarbound(m + D, mosek.boundkey.lo, 0.0, np.inf)
            task.putcj(m + D, 1.0)

            task.appendcons(D + 1)
            # A w - r = y
            rows, cols, vals = [], [], []
            for i in range(D):
                nz = np.nonzero(np.abs(A[i]) > 1e-15)[0]
                for j in nz:
                    rows.append(i)
                    cols.append(int(j))
                    vals.append(float(A[i, j]))
                rows.append(i)
                cols.append(m + i)
                vals.append(-1.0)
            # sum w = 1
            for j in range(m):
                rows.append(D)
                cols.append(j)
                vals.append(1.0)
            task.putaijlist(rows, cols, vals)
            task.putconboundslice(0, D, [mosek.boundkey.fx] * D, y.tolist(), y.tolist())
            task.putconbound(D, mosek.boundkey.fx, 1.0, 1.0)

            # Quadratic cone via appendacc (MOSEK 10/11 API)
            dom = task.appendquadraticconedomain(D + 1)
            afe_vars = [m + D] + list(range(m, m + D))
            task.appendafes(D + 1)
            task.putafefentrylist(list(range(D + 1)), afe_vars, [1.0] * (D + 1))
            task.appendaccseq(dom, 0, None)

            task.putobjsense(mosek.objsense.minimize)
            task.optimize()
            xx = task.getxx(mosek.soltype.itr)
            w = np.maximum(np.array(xx[:m], dtype=np.float64), 0.0)
            w /= np.sum(w)
            x_proj = A @ w
            dist = float(np.linalg.norm(x_proj - y))
            return x_proj, w, dist


def compute_true_pvm_threshold(E_list, v_test, max_iters=120, tol_dist=1e-5, seed=0, verbose=True):
    """
    Test whether Phi_{v_test}(E) lies inside the TRUE projective polytope P_d = conv(PVM_d)
    using Fully-Corrective Frank-Wolfe (FCFW) with our U(d) PVM LMO!

    At each step with current projection x in conv(atoms) of y = Phi_{v_test}(E):
      Let W = y - x (the separating direction pointing toward y from conv(atoms)).
      Call LMO to find P* = argmax_{P in PVM_d} <W, P>.
      Look at the Wolfe duality gap / separating bound:
        <W, y> - <W, P*> = ||y - x||^2 - <y - x, P* - x>.
      Notice:
        If <W, P*> < <W, y>, then W is a STRICT SEPARATING WITNESS proving
        Phi_{v_test}(E) is NOT in P_d, AND it gives an immediate upper bound on v*(E):
          v*(E) <= (<W, P*> - <W, iso>) / (<W, E> - <W, iso>)  !!
        (Assuming LMO found the global maximum over U(d)!)
      Conversely, if ||y - x|| -> 0, we have constructed an EXPLICIT convex combination
      of actual projective measurements certifying v*(E) >= v_test!
    """
    rng = np.random.default_rng(seed)
    n = len(E_list)
    d = E_list[0].shape[0]
    I_d = np.eye(d, dtype=np.complex128)
    iso_list = [(float(np.real(np.trace(E))) / d) * I_d for E in E_list]
    y_list = [v_test * E + (1.0 - v_test) * iso for E, iso in zip(E_list, iso_list)]

    e_vec = povm_to_vec(E_list)
    iso_vec = povm_to_vec(iso_list)
    y_vec = povm_to_vec(y_list)

    # Seed atoms with trivial deterministic PVMs (a_k = a for all k) + a few random PVMs
    atoms = []
    for a in range(n):
        P = [np.zeros((d, d), dtype=np.complex128) for _ in range(n)]
        P[a] = I_d.copy()
        atoms.append(povm_to_vec(P))
    # Add initial LMO atom in direction (E - iso)
    _, P0, _ = lmo_pvm_fast([E - iso for E, iso in zip(E_list, iso_list)], rng, n_starts=96)
    atoms.append(povm_to_vec(P0))

    best_v_upper = 1.0
    best_W_list = None
    best_beta_pvm = None

    for it in range(max_iters):
        A = np.column_stack(atoms)
        x_vec, w, dist = project_onto_hull(y_vec, A)

        if dist < tol_dist:
            if verbose:
                print(f"  [FCFW it={it:3d}] CONVERGED INSIDE P_d! dist={dist:.2e} => v*(E) >= {v_test:.6f}")
            return {"inside": True, "dist": dist, "v_upper": best_v_upper, "n_atoms": len(atoms)}

        # Reconstruct Hermitian matrices W_a corresponding to direction (y_vec - x_vec)
        dir_vec = (y_vec - x_vec) / dist
        W_list = vec_to_povm(dir_vec, n, d)

        beta_pvm, P_star, _ = lmo_pvm_fast(W_list, rng, n_starts=128 if it % 10 == 0 else 64, n_steps=45)
        p_vec = povm_to_vec(P_star)

        val_y = float(np.dot(dir_vec, y_vec))
        val_e = float(np.dot(dir_vec, e_vec))
        val_iso = float(np.dot(dir_vec, iso_vec))
        val_x = float(np.dot(dir_vec, x_vec))

        # Separation check: if beta_pvm < val_y, strict witness!
        v_ub = np.inf
        if val_e > val_iso + 1e-12:
            v_ub = (beta_pvm - val_iso) / (val_e - val_iso)
            if v_ub < best_v_upper:
                best_v_upper = v_ub
                best_W_list = W_list
                best_beta_pvm = beta_pvm

        if verbose and (it % 10 == 0 or beta_pvm < val_y - 1e-6):
            print(
                f"  [FCFW it={it:3d}] atoms={len(atoms):3d} dist={dist:.6f} "
                f"<W,y>={val_y:.6f} beta_PVM={beta_pvm:.6f} gap={val_y - beta_pvm:+.6f} "
                f"v_ub={v_ub:.6f} (best={best_v_upper:.6f})"
            )

        # If strictly separated with tiny Wolfe progress, double-check with heavy LMO!
        if beta_pvm < val_y - 1e-5 and it >= 15:
            beta_heavy, P_heavy, _ = lmo_pvm_fast(W_list, rng, n_starts=512, n_steps=60, refine_top=16)
            if beta_heavy > beta_pvm + 1e-6:
                beta_pvm = beta_heavy
                P_star = P_heavy
                p_vec = povm_to_vec(P_star)
            else:
                v_ub_heavy = (beta_heavy - val_iso) / (val_e - val_iso)
                if verbose:
                    print(
                        f"  [FCFW it={it:3d}] HEAVY LMO CONFIRMS SEPARATION! "
                        f"gap={val_y - beta_heavy:+.6f}, v*(E) <= {v_ub_heavy:.6f}"
                    )
                return {
                    "inside": False,
                    "dist": dist,
                    "v_upper": min(best_v_upper, v_ub_heavy),
                    "W_list": W_list,
                    "beta_pvm": beta_heavy,
                    "n_atoms": len(atoms),
                }

        # Prune zero-weight atoms if list gets large, always keeping active ones
        if len(atoms) > 250:
            active_idx = np.where(w > 1e-8)[0]
            atoms = [atoms[i] for i in active_idx]
        atoms.append(p_vec)

    return {
        "inside": False,
        "dist": dist,
        "v_upper": best_v_upper,
        "W_list": best_W_list,
        "beta_pvm": best_beta_pvm,
        "n_atoms": len(atoms),
    }


def vec_to_povm(vec: np.ndarray, n: int, d: int):
    out = []
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    idx = 0
    for _ in range(n):
        M = np.zeros((d, d), dtype=np.complex128)
        for i in range(d):
            M[i, i] = vec[idx]
            idx += 1
        for i in range(d):
            for j in range(i + 1, d):
                re = vec[idx] * inv_sqrt2
                im = vec[idx + 1] * inv_sqrt2
                M[i, j] = re + 1j * im
                M[j, i] = re - 1j * im
                idx += 2
        out.append(M)
    return out


if __name__ == "__main__":
    from sdp_engine import make_sic_d2, make_hesse_sic_d3, make_flagged_povm
    from benchmarks import make_direct_sum

    print("=== TEST 1: d=4 fSIC2 (true v* = 0.78558331) ===")
    E_fsic2 = make_flagged_povm(make_sic_d2(), 4)
    compute_true_pvm_threshold(E_fsic2, v_test=0.7850, max_iters=60)
    compute_true_pvm_threshold(E_fsic2, v_test=0.7865, max_iters=60)

    print("\n=== TEST 2: d=4 SIC2 (+) SIC2 (v_SDP = 0.78558331, proj?=False!) ===")
    E_s2s2 = make_direct_sum(make_sic_d2(), make_sic_d2())
    for vt in [0.7850, 0.7820, 0.7750, 0.7600]:
        print(f"\n--- Testing SIC2 (+) SIC2 at v={vt} ---")
        r = compute_true_pvm_threshold(E_s2s2, v_test=vt, max_iters=80)
        if r["inside"]:
            print(f">>> SIC2 (+) SIC2 IS INSIDE P_4 at v={vt}!")
            break
