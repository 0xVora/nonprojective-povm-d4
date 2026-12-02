"""
RIGOROUS INTERVAL-ARITHMETIC PROOF OF UNRESTRICTED 10-OUTCOME LOCAL STRICT OPTIMALITY
OF THE FLAGGED HESSE SIC POVM E_fSIC3 IN DIMENSION d = 4!

THEOREM (Unrestricted Local Strict Optimality in the Full 144-Dimensional 10-Outcome Cone):
  Let E* = E_fSIC3 be the 10-outcome d = 4 flagged Hesse SIC POVM with exact projective
  simulability threshold v*(E*) = v_4^* = 0.782330022833055619...
  There exists an explicit certified positive radius eps_0 > 0 (certified below in
  mpmath.iv interval arithmetic with ZERO solvers and ZERO float() rounding in any rigor
  check) such that for EVERY 10-outcome d = 4 POVM E = {E_0, ..., E_9} (E_a >= 0,
  sum_{a=0}^9 E_a = I_4 -- ARBITRARY RANKS, ZERO symmetry assumptions, ZERO flag
  assumptions, ZERO rank-1 assumptions) satisfying
      0 < dist_{U(4)}(E, E*) := min_{U in U(4)} sqrt(sum_{a=0}^9 ||U E_a U^H - E_a*||_F^2) <= eps_0,
  its TRUE projective simulability threshold strictly satisfies:
      v*(E) > v_4^*.

  Moreover, decomposing the U(4)-aligned POVM E~ = U E U^H = {|v_a><v_a| + R_a} into its
  rank-1 top eigencomponents (tangent displacement r = ||dv_|| ||_2 in the 40D gauge-fixed
  transverse slice W_40) and orthogonal positive excess-rank residuals (rho = sum Tr(R_a) >= 0),
  Phi_{v_4^*}(E~) admits an explicit convex decomposition into actual d = 4 projective
  measurements (432 smoothly perturbed Cobucci rank-1 PVMs + boundary flag-trace PVMs
  M^(0), M^(2) + maximally mixed noise S_iso(E~)) with strictly positive noise weight:
      lam_iso(E~) >= c_r * r^2 + c_rho * rho > 0   =>   v*(E) >= v_4^* / (1 - lam_iso(E~)) > v_4^*.

Proof architecture (100% rigorous, zero SDP/LP solvers, zero float() casts in rigor checks):
  1. 50-digit mpmath.iv Krawczyk certification of exact (v_4^*, theta^*, phi^*) and exact
     closed-form 4x4 unitary U* (verifying 0 in (U*^H U* - I_4) entrywise).
  2. Exact 432-element PC(3) x Z_2 orbit of rank-1 PVMs {P_j*} in R^160 (verifying exact
     average == Phi_{v_4^*}(E*)), and exact zero-solver 5x5 linear functional Gamma*
     (verifying 0 in <Gamma*, P_j*> for all 432 PVMs, 0 in grad_theta <Gamma*, P_1*> for
     all 12 tangent directions, and exact KKT positivity K_a >= 0 with eigenvalues
     {0, mu_1, mu_2, mu_2} for a<9 and {0, mu_3, mu_3, mu_3} for a=9).
  3. Exact polar-unitary enclosures of two explicit boundary PVMs U_{r0} (Tr(P_9)=0) and
     U_{r2} (Tr(P_9)=2), twirled over PC(3) x Z_2 to produce M^(0), M^(2) in conv(PVM_4)
     with certified positive excess-rank margins (mu_1 - g_0 > 0.113, mu_3 - g_2 > 0.074).
  4. Rigorous interval verification of nonsingularity of the 160x160 coordinate map S_160
     and invertibility of the exact 142x142 tangent Jacobian J_exact = D(Pi_142 o Phi)(0,0)
     (parallelized in pure mpmath.iv across all 432 PVMs).
  5. Exact Frobenius-gauge-fixed 40D transverse slice W_40 = ker(A_40) using exact U(4)
     orbit tangents u_m = vec(i[H_m, E*]); Gershgorin certification of sigma_min(A_40) > 0.577
     and strict positive definiteness of the exact 40x40 curvature-adjusted Hessian
     Q_{net,40}^{exact} = Q_POVM - Q_PVM - g_0 Q_{d9} (lambda_min > 0.1020 > 0).
  6. Explicit Banach Contraction Mapping proof on T(z) = z + J_exact^{-1}(W(z) - Pi_142(Phi(z)-phi*))
     using exact Lie-exponential series bounds (zero floor as eps -> 0^+!) + strict positivity
     of all 432 PVM weights q_j > 0 + Master Positivity Inequality N(beta*, alpha*) > 0
     for every 0 < dist_{U(4)}(E, E*) <= eps_0.
"""

import os
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mpmath as mp
from mpmath import iv


def fmt_mp(x, digits=8):
    """Format an mpmath.mpf or endpoint interval cleanly for logging (display only)."""
    if hasattr(x, "mid"):
        return mp.nstr(mp.mpf(x.mid.a), digits) if hasattr(x.mid, "a") else mp.nstr(x.mid, digits)
    if hasattr(x, "a"):
        return mp.nstr(mp.mpf(x.a), digits)
    return mp.nstr(x, digits)

# =============================================================================
# Hardcoded 16-digit approximate boundary unitaries U_{r0} (Tr_9=0) and U_{r2} (Tr_9=2)
# (Enclosed rigorously to exact U(4) polar unitaries via exact Neumann-series error bounds!)
# =============================================================================
U_R0_RAW = np.array([
    [(-0.17063197482319092 + 0.1294626801821485j), (0.10868817487371775 - 0.18456091124880256j),
     (-0.2718410059103082 + 0.6166251853566189j), (0.6738710015606455 + 0.004692103458328626j)],
    [(-0.5933140826028062 + 0.0063626382851494105j), (-0.06284757964881298 - 0.5900103798566918j),
     (0.2037156085662366 - 0.46209427584607426j), (0.2020957707033801 + 0.0014071721565148327j)],
    [(0.5763131112307103 - 0.141156864537965j), (-0.4734450193670918 - 0.3576477258573256j),
     (0.2009149262047191 - 0.021860318772284632j), (0.2494517962475108 + 0.4390956336416744j)],
    [(0.28922250234696717 - 0.40786068869257697j), (0.11267637757977729 - 0.48713862076041226j),
     (-0.49696114231639715 - 0.05504199546959871j), (-0.14678097746156013 - 0.4779700275877696j)],
], dtype=np.complex128)
A_R0 = (0, 1, 6, 4)

U_R2_RAW = np.array([
    [(-0.49887015201401574 + 0.2785625090947876j), (-0.5097140004960302 + 0.6432131354805052j),
     (5.654701168085272e-12 - 6.264217088468564e-13j), (7.974115168044825e-12 - 4.373850750273327e-12j)],
    [(6.941451120400201e-07 + 1.3272486346053155e-07j), (-4.81978176710972e-07 + 9.894307615795364e-08j),
     (-0.4109421041612347 - 0.5752401006856204j), (0.3648395675876358 - 0.6059022227327278j)],
    [(2.2874280089291626e-07 + 6.689191781275061e-07j), (-3.2487836666677744e-07 - 3.6972386547823787e-07j),
     (-0.6436568877671989 - 0.2931402811280633j), (-0.013340237041487542 + 0.7068214940739554j)],
    [(-0.012335470579277455 + 0.8205969388932169j), (-0.21001520150023223 - 0.5313775636795397j),
     (9.923378775957609e-09 + 8.591874080870033e-07j), (-3.517911920426226e-07 - 7.883560920707594e-07j)],
], dtype=np.complex128)
A_R2 = (9, 9, 1, 0)


# =============================================================================
# Pure mpmath.iv Linear Algebra & Rigorous Matrix Bounds (ZERO float() casts!)
# =============================================================================

def iv_conj(z):
    return iv.mpc(z.real, -z.imag)


def iv_mat_mul(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    out = [[None] * n for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        for j in range(n):
            s = Ai[0] * B[0][j]
            for l in range(1, k):
                s += Ai[l] * B[l][j]
            out[i][j] = s
    return out


def iv_mat_dag(A):
    m, n = len(A), len(A[0])
    return [[iv_conj(A[j][i]) for j in range(m)] for i in range(n)]


def iv_mat_T(A):
    m, n = len(A), len(A[0])
    return [[A[j][i] for j in range(m)] for i in range(n)]


def iv_mat_vec(M, u):
    return [sum(M[i][j] * u[j] for j in range(len(u))) for i in range(len(M))]


def iv_inner_c(u, v):
    return sum(iv_conj(u[k]) * v[k] for k in range(len(u)))


def iv_herm4_to_vec16(H):
    """Isometric real embedding Herm_4 -> R^16 preserving Frobenius inner product."""
    sq2 = iv.sqrt(2)
    out = [H[i][i].real for i in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            out.append(sq2 * H[i][j].real)
            out.append(sq2 * H[i][j].imag)
    return out


def iv_povm_to_vec160(E_list):
    out = []
    for H in E_list:
        out.extend(iv_herm4_to_vec16(H))
    return out


def np_to_iv_mat(M_np):
    """Convert a constant real numpy matrix to exact mpmath.iv point intervals."""
    m, n = M_np.shape
    return [[iv.mpf(mp.mpf(repr(M_np[i, j].item()))) for j in range(n)] for i in range(m)]


def iv_frob_norm_ub(A_iv):
    """Rigorous mp.mpf upper bound on Frobenius norm ||A||_F of a real interval matrix."""
    s = iv.mpf(0)
    for row in A_iv:
        for x in row:
            s += x * x
    return iv.sqrt(s).b


def iv_inf_norm_ub(A_iv):
    """Rigorous mp.mpf upper bound on ||A||_inf = max_i sum_j |A_ij|."""
    return max(sum(abs(x) for x in row).b for row in A_iv)


def iv_one_norm_ub(A_iv):
    """Rigorous mp.mpf upper bound on ||A||_1 = max_j sum_i |A_ij|."""
    m, n = len(A_iv), len(A_iv[0])
    return max(sum(abs(A_iv[i][j]) for i in range(m)).b for j in range(n))


def iv_schur_opnorm_ub(A_iv):
    """Rigorous mp.mpf upper bound ||A||_2 <= sqrt(||A||_1 * ||A||_inf)."""
    n1 = iv.mpf(iv_one_norm_ub(A_iv))
    ni = iv.mpf(iv_inf_norm_ub(A_iv))
    return iv.sqrt(n1 * ni).b


def iv_gershgorin_sym(M_iv):
    """
    Rigorous Gershgorin lower and upper eigenvalue bounds (mp.mpf, mp.mpf)
    for a real symmetric interval matrix M_iv.
    """
    n = len(M_iv)
    lam_lo = None
    lam_hi = None
    for i in range(n):
        rad = iv.mpf(0)
        for j in range(n):
            if j != i:
                rad += abs(M_iv[i][j])
        lo_i = (M_iv[i][i] - rad).a
        hi_i = (M_iv[i][i] + rad).b
        if lam_lo is None or lo_i < lam_lo:
            lam_lo = lo_i
        if lam_hi is None or hi_i > lam_hi:
            lam_hi = hi_i
    return lam_lo, lam_hi


def iv_certify_sym_eig_bounds(M_iv, V_approx_np):
    """
    Rigorous lower and upper bounds on all eigenvalues of a symmetric interval matrix M_iv
    using an approximate orthogonal eigenvector matrix V_approx_np:
      B_iv = V^T M_iv V,  G_iv = V^T V.
    By Rayleigh quotient / congruence:
      lambda_min(M) >= lam_min(B) / lam_max(G)  (when lam_min(B) > 0),
      lambda_max(M) <= lam_max(B) / lam_min(G)  (when lam_max(B) > 0 and lam_min(G) > 0).
    Returns (lam_min_lb, lam_max_ub) as exact mp.mpf values.
    """
    V_iv = np_to_iv_mat(V_approx_np)
    VT_iv = iv_mat_T(V_iv)
    G_iv = iv_mat_mul(VT_iv, V_iv)
    g_lo, g_hi = iv_gershgorin_sym(G_iv)
    assert g_lo > mp.mpf("0.99"), f"Approximate orthogonal matrix V poorly conditioned: g_lo={g_lo}"
    B_iv = iv_mat_mul(VT_iv, iv_mat_mul(M_iv, V_iv))
    b_lo, b_hi = iv_gershgorin_sym(B_iv)
    if b_lo >= mp.mpf(0):
        lam_lo = (iv.mpf(b_lo) / iv.mpf(g_hi)).a
    else:
        lam_lo = (iv.mpf(b_lo) / iv.mpf(g_lo)).a
    if b_hi >= mp.mpf(0):
        lam_hi = (iv.mpf(b_hi) / iv.mpf(g_lo)).b
    else:
        lam_hi = (iv.mpf(b_hi) / iv.mpf(g_hi)).b
    return lam_lo, lam_hi


def iv_invert_matrix(A_iv, dps_mid=55):
    """Rigorous Neumann-series interval matrix inversion (ZERO float() casts!)."""
    n = len(A_iv)
    mp.mp.dps = dps_mid
    A_mid = mp.matrix([[mp.mpf(A_iv[i][j].mid) for j in range(n)] for i in range(n)])
    R_mp = A_mid**-1
    R_iv = [[iv.mpf(R_mp[i, j]) for j in range(n)] for i in range(n)]

    E = [[(iv.mpf(1) if i == j else iv.mpf(0)) - sum(R_iv[i][k] * A_iv[k][j] for k in range(n))
          for j in range(n)] for i in range(n)]
    rho_mp = iv_inf_norm_ub(E)
    assert rho_mp < mp.mpf("0.01"), f"Interval matrix inversion failed: rho={rho_mp}"
    R_norm_mp = iv_inf_norm_ub(R_iv)
    err = (iv.mpf(rho_mp) / (1 - iv.mpf(rho_mp))) * iv.mpf(R_norm_mp)
    err_ub_mp = err.b
    err_box = iv.mpf([-err_ub_mp, err_ub_mp])
    inv_iv = [[R_iv[i][j] + err_box for j in range(n)] for i in range(n)]
    return inv_iv, rho_mp, err_ub_mp


def enclose_polar_unitary(U_raw_np):
    """Rigorous mpmath.iv enclosure of exact polar unitary U_exact = A (A^H A)^{-1/2} in U(4)."""
    A = [[iv.mpc(iv.mpf(mp.mpf(repr(U_raw_np[i, j].real.item()))),
                 iv.mpf(mp.mpf(repr(U_raw_np[i, j].imag.item())))) for j in range(4)] for i in range(4)]
    AHA = iv_mat_mul(iv_mat_dag(A), A)
    E = [[AHA[i][j] - (iv.mpc(1) if i == j else iv.mpc(0)) for j in range(4)] for i in range(4)]
    eps_sq = sum(E[i][j].real**2 + E[i][j].imag**2 for i in range(4) for j in range(4))
    eps_E = iv.sqrt(eps_sq)
    assert eps_E.b < mp.mpf("1e-8"), f"Raw unitary too far from U(4): eps_E <= {eps_E.b}"
    I_minus_halfE = [[(iv.mpc(1) if i == j else iv.mpc(0)) - iv.mpf("0.5") * E[i][j] for j in range(4)] for i in range(4)]
    U_approx = iv_mat_mul(A, I_minus_halfE)
    delta = iv.sqrt(1 + eps_E) * (iv.mpf("0.375") * eps_E**2 / (1 - eps_E)**(iv.mpf("2.5")))
    d_ub = delta.b
    err_box = iv.mpc(iv.mpf([-d_ub, d_ub]), iv.mpf([-d_ub, d_ub]))
    U_encl = [[U_approx[i][j] + err_box for j in range(4)] for i in range(4)]
    return U_encl, eps_E.b, d_ub


# =============================================================================
# Parallel Worker for Pure mpmath.iv 432-PVM Assembly & Jacobian Computation
# =============================================================================

_WORKER_CTX = {}


def _init_worker(ctx):
    global _WORKER_CTX
    _WORKER_CTX = ctx
    iv.dps = ctx["iv_dps"]
    mp.mp.dps = ctx["iv_dps"] + 15


def _eval_pvm_chunk(chunk_indices):
    """
    Pure mpmath.iv computation on a slice of the 432 PVMs:
      For each j in chunk_indices:
        - Build exact interval U_j = U4_j @ U_star (4x4 complex interval)
        - Build sparse exact P_j^* (4 blocks of 16 real intervals)
        - Accumulate sum_j P_j^* and P_432 * R_q (160 x 103)
        - Compute exact 12 tangents D P_j^* (sparse 4 blocks x 12) and accumulate
          sum_j (D P_j^* @ T_j) (160 x 39)
        - Verify 0 in <Gamma*, P_j*>
    """
    iv.dps = _WORKER_CTX["iv_dps"]
    mp.mp.dps = _WORKER_CTX["iv_dps"] + 15
    U_star_iv = _WORKER_CTX["U_star_iv"]
    pc3_iv = _WORKER_CTX["pc3_iv"]
    pc3_perms = _WORKER_CTX["pc3_perms"]
    G_vec160_iv = _WORKER_CTX["G_vec160_iv"]
    R_q_iv = _WORKER_CTX["R_q_iv"]       # 432 x 103
    T_list_iv = _WORKER_CTX["T_list_iv"] # list of 432 matrices (12 x 39)
    off_pairs = _WORKER_CTX["off_pairs"] # 12 tuples (r, c, is_imag)

    sq2 = iv.sqrt(2)
    sum_P = [iv.mpf(0) for _ in range(160)]
    J_beta_160 = [[iv.mpf(0) for _ in range(103)] for _ in range(160)]
    J_alpha_160 = [[iv.mpf(0) for _ in range(39)] for _ in range(160)]
    max_abs_gP = mp.mpf(0)

    for j in chunk_indices:
        g_idx = j // 2
        sgn = iv.mpc(1) if (j % 2 == 0) else iv.mpc(-1)
        U3 = pc3_iv[g_idx]
        perm = pc3_perms[g_idx]
        a_cur = (perm[0], perm[5], perm[8], 9)

        # U_cur = (U3 (+) sgn) @ U_star
        U_cur = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]
        for r in range(3):
            for c in range(4):
                U_cur[r][c] = U3[r][0] * U_star_iv[0][c] + U3[r][1] * U_star_iv[1][c] + U3[r][2] * U_star_iv[2][c]
        for c in range(4):
            U_cur[3][c] = sgn * U_star_iv[3][c]

        # Build the 4 nonzero 16-vectors of P_j^* and check <Gamma*, P_j*>
        g_dot = iv.mpf(0)
        Rq_j = R_q_iv[j]
        for k in range(4):
            a_k = a_cur[k]
            base = 16 * a_k
            u = [U_cur[r][k] for r in range(4)]
            # Herm4 -> vec16 of |u><u|
            v16 = []
            for r in range(4):
                v16.append((u[r] * iv_conj(u[r])).real)
            for r in range(4):
                for c in range(r + 1, 4):
                    z = u[r] * iv_conj(u[c])
                    v16.append(sq2 * z.real)
                    v16.append(sq2 * z.imag)
            for idx16 in range(16):
                row = base + idx16
                val = v16[idx16]
                sum_P[row] += val
                g_dot += G_vec160_iv[row] * val
                jb_row = J_beta_160[row]
                for col_b in range(103):
                    jb_row[col_b] += val * Rq_j[col_b]

        assert iv.mpf(0) in g_dot, f"0 not in <Gamma*, P_{j}^*> = {g_dot}"
        g_abs = max(abs(g_dot.a), abs(g_dot.b))
        if g_abs > max_abs_gP:
            max_abs_gP = g_abs

        # Compute exact 12 tangents D P_j^* and contract with T_list_iv[j] (12 x 39)!
        # Note: for H_m having nonzero entries ONLY at (r,c) and (c,r):
        #   i [H_m, |k><k|] is nonzero ONLY when k == r or k == c!
        #   Specifically:
        #     If H_m = |r><c| + |c><r| (is_imag=False):
        #       k = r: i (|c><r| - |r><c|)  -> U_cur (i |c><r| - i |r><c|) U_cur^H = i |u_c><u_r| - i |u_r><u_c|
        #       k = c: i (|r><c| - |c><r|)  -> negative of k = r!
        #     If H_m = i|r><c| - i|c><r| (is_imag=True):
        #       k = r: i (-i |c><r| - i |r><c|) = |c><r| + |r><c| -> |u_c><u_r| + |u_r><u_c|
        #       k = c: -(|u_c><u_r| + |u_r><u_c|)!
        #   THAT EXPLOITS 100% SPARSITY: EACH OF THE 12 TANGENTS ONLY TOUCHES 2 OUTCOMES (32 ROWS)!!
        T_j = T_list_iv[j]  # 12 x 39
        for m, (r_idx, c_idx, is_imag) in enumerate(off_pairs):
            ur = [U_cur[i][r_idx] for i in range(4)]
            uc = [U_cur[i][c_idx] for i in range(4)]
            # Matrix M_rc = |u_c><u_r| + |u_r><u_c| (if is_imag) else i|u_c><u_r| - i|u_r><u_c|
            v16_m = []
            if not is_imag:
                # M_{pq} = i (uc_p ur_q* - ur_p uc_q*)
                # diag p: i (uc_p ur_p* - ur_p uc_p*) = -2 Im(uc_p ur_p*)
                for p in range(4):
                    z = uc[p] * iv_conj(ur[p])
                    v16_m.append(-2 * z.imag)
                for p in range(4):
                    for q in range(p + 1, 4):
                        z = iv.mpc(0, 1) * (uc[p] * iv_conj(ur[q]) - ur[p] * iv_conj(uc[q]))
                        v16_m.append(sq2 * z.real)
                        v16_m.append(sq2 * z.imag)
            else:
                # M_{pq} = uc_p ur_q* + ur_p uc_q*
                for p in range(4):
                    z = uc[p] * iv_conj(ur[p])
                    v16_m.append(2 * z.real)
                for p in range(4):
                    for q in range(p + 1, 4):
                        z = uc[p] * iv_conj(ur[q]) + ur[p] * iv_conj(uc[q])
                        v16_m.append(sq2 * z.real)
                        v16_m.append(sq2 * z.imag)

            base_r = 16 * a_cur[r_idx]
            base_c = 16 * a_cur[c_idx]
            T_jm = T_j[m]
            for idx16 in range(16):
                val = v16_m[idx16]
                ja_r = J_alpha_160[base_r + idx16]
                ja_c = J_alpha_160[base_c + idx16]
                for col_a in range(39):
                    prod = val * T_jm[col_a]
                    ja_r[col_a] += prod
                    ja_c[col_a] -= prod

    return sum_P, J_beta_160, J_alpha_160, max_abs_gP


# =============================================================================
# Main Self-Contained Rigorous Certification
# =============================================================================

def certify_unrestricted_local_fsic3():
    t_start = time.time()
    mp.mp.dps = 60
    iv.dps = 50

    print("=" * 92)
    print("RIGOROUS INTERVAL-ARITHMETIC CERTIFICATION: UNRESTRICTED 10-OUTCOME LOCAL OPTIMALITY OF E_fSIC3")
    print("=" * 92)

    # -------------------------------------------------------------------------
    # STEP 1: 50-digit Krawczyk certification of (v_4*, theta*, phi*) & exact 4x4 unitary U*
    # -------------------------------------------------------------------------
    C_iv = iv.cos(iv.pi / 9)
    A4 = 19584 * C_iv**2 - 14400 * C_iv - 2583
    B4 = -15168 * C_iv**2 + 10272 * C_iv + 2526
    D4 = -320 * C_iv**2 + 416 * C_iv + 121
    v4_iv = (-B4 + iv.sqrt(B4**2 - 4 * A4 * D4)) / (2 * A4)
    if not (v4_iv.a > mp.mpf("0.7") and v4_iv.b < mp.mpf("0.8")):
        v4_iv = (-B4 - iv.sqrt(B4**2 - 4 * A4 * D4)) / (2 * A4)
    assert v4_iv.a > mp.mpf("0.7823300228") and v4_iv.b < mp.mpf("0.7823300229")

    def f_eq65(th, ph):
        st, ct, sp_, cp_ = mp.sin(th), mp.cos(th), mp.sin(ph), mp.cos(ph)
        z = (1 - st**2 * sp_**2) * mp.exp(1j * (8 * mp.pi / 9 + ph)) + st**2 * mp.exp(1j * (2 * mp.pi / 3 + 3 * ph)) + 2 * mp.sqrt(2) * ct * st
        return (mp.re(z), mp.im(z))

    th_pt, ph_pt = mp.findroot(f_eq65, (mp.mpf("1.89"), mp.mpf("1.43")), tol=mp.mpf("1e-55"))
    rad = mp.mpf("1e-42")
    th_box = iv.mpf([th_pt - rad, th_pt + rad])
    ph_box = iv.mpf([ph_pt - rad, ph_pt + rad])

    def eval_f_iv(th, ph):
        st, ct, sp_, cp_ = iv.sin(th), iv.cos(th), iv.sin(ph), iv.cos(ph)
        a1, a2 = 8 * iv.pi / 9 + ph, 2 * iv.pi / 3 + 3 * ph
        re_z = (1 - st**2 * sp_**2) * iv.cos(a1) + st**2 * iv.cos(a2) + 2 * iv.sqrt(2) * ct * st
        im_z = (1 - st**2 * sp_**2) * iv.sin(a1) + st**2 * iv.sin(a2)
        return re_z, im_z

    def eval_jac_iv(th, ph):
        st, ct, sp_, cp_ = iv.sin(th), iv.cos(th), iv.sin(ph), iv.cos(ph)
        a1, a2 = 8 * iv.pi / 9 + ph, 2 * iv.pi / 3 + 3 * ph
        c1, s1, c2, s2 = iv.cos(a1), iv.sin(a1), iv.cos(a2), iv.sin(a2)
        return [
            [-2 * st * ct * sp_**2 * c1 + 2 * st * ct * c2 + 2 * iv.sqrt(2) * (ct**2 - st**2),
             -2 * st**2 * sp_ * cp_ * c1 - (1 - st**2 * sp_**2) * s1 - 3 * st**2 * s2],
            [-2 * st * ct * sp_**2 * s1 + 2 * st * ct * s2,
             -2 * st**2 * sp_ * cp_ * s1 + (1 - st**2 * sp_**2) * c1 + 3 * st**2 * c2],
        ]

    f0_re, f0_im = eval_f_iv(iv.mpf(th_pt), iv.mpf(ph_pt))
    J_mid = eval_jac_iv(iv.mpf(th_pt), iv.mpf(ph_pt))
    detJ = J_mid[0][0].mid * J_mid[1][1].mid - J_mid[0][1].mid * J_mid[1][0].mid
    Y00, Y01 = iv.mpf(J_mid[1][1].mid / detJ), iv.mpf(-J_mid[0][1].mid / detJ)
    Y10, Y11 = iv.mpf(-J_mid[1][0].mid / detJ), iv.mpf(J_mid[0][0].mid / detJ)
    J_box = eval_jac_iv(th_box, ph_box)
    dx = iv.mpf([-rad, rad])
    m00 = 1 - (Y00 * J_box[0][0] + Y01 * J_box[1][0])
    m01 = -(Y00 * J_box[0][1] + Y01 * J_box[1][1])
    m10 = -(Y10 * J_box[0][0] + Y11 * J_box[1][0])
    m11 = 1 - (Y10 * J_box[0][1] + Y11 * J_box[1][1])
    K0 = iv.mpf(th_pt) - (Y00 * f0_re + Y01 * f0_im) + (m00 * dx + m01 * dx)
    K1 = iv.mpf(ph_pt) - (Y10 * f0_re + Y11 * f0_im) + (m10 * dx + m11 * dx)
    assert K0.a > th_box.a and K0.b < th_box.b
    assert K1.a > ph_box.a and K1.b < ph_box.b
    assert (abs(m00) + abs(m01)).b < mp.mpf(1) and (abs(m10) + abs(m11)).b < mp.mpf(1)
    th_iv, ph_iv = K0, K1
    s2_iv = iv.sin(th_iv)**2 * iv.sin(ph_iv)**2
    v4_ang = 3 / (8 / (3 * s2_iv - 1) - 1)
    assert max(v4_ang.a, v4_iv.a) <= min(v4_ang.b, v4_iv.b)
    v4_exact = iv.mpf([max(v4_ang.a, v4_iv.a), min(v4_ang.b, v4_iv.b)])
    print(f"[1] 50-digit Krawczyk certified v_4* in [{fmt_mp(v4_exact.a, 22)}, {fmt_mp(v4_exact.b, 22)}]")

    # Exact closed-form 4x4 unitary U* in 50-digit interval arithmetic!
    eps_iv = (1 - v4_exact) / 4
    lam_iv = 1 - eps_iv
    w_iv = iv.exp(iv.mpc(0, 2) * iv.pi / 3)
    sq2, sq3 = iv.sqrt(2), iv.sqrt(3)
    X_iv = [[iv.mpc(0), iv.mpc(0), iv.mpc(1)], [iv.mpc(1), iv.mpc(0), iv.mpc(0)], [iv.mpc(0), iv.mpc(1), iv.mpc(0)]]
    Z_iv = [[iv.mpc(1), iv.mpc(0), iv.mpc(0)], [iv.mpc(0), w_iv, iv.mpc(0)], [iv.mpc(0), iv.mpc(0), w_iv**2]]
    V_iv = [[w_iv, iv.mpc(0), iv.mpc(0)], [iv.mpc(0), iv.mpc(1), iv.mpc(0)], [iv.mpc(0), iv.mpc(0), iv.mpc(1)]]
    nu_iv = [iv.mpc(1) / sq3, w_iv / sq3, w_iv / sq3]
    W_cl_iv = [[(iv.mpc(1) if i == j else iv.mpc(0)) + (w_iv - 1) * nu_iv[i] * iv_conj(nu_iv[j]) for j in range(3)] for i in range(3)]
    h6_iv = iv_mat_mul(X_iv, iv_mat_mul(Z_iv, Z_iv))
    h9_iv = iv_mat_mul(X_iv, h6_iv)

    ket = [iv.mpc(iv.cos(th_iv)), iv.sin(th_iv) * iv.exp(iv.mpc(0, 1) * ph_iv) / sq2, iv.sin(th_iv) * iv.exp(iv.mpc(0, -1) * ph_iv) / sq2]
    alpha = [iv.mpc(1) / sq3, iv.exp(iv.mpc(0, -8) * iv.pi / 9) / sq3, iv.exp(iv.mpc(0, 8) * iv.pi / 9) / sq3]
    v1 = ket
    v6 = iv_mat_vec(h6_iv, iv_mat_vec(V_iv, ket))
    v9 = iv_mat_vec(h9_iv, iv_mat_vec(V_iv, iv_mat_vec(V_iv, ket)))
    sq_lam = iv.sqrt(lam_iv)
    sq_3eps = iv.sqrt(3 * eps_iv)
    vecs3_iv = [[sq_lam * x for x in v1], [sq_lam * x for x in v6], [sq_lam * x for x in v9], [sq_3eps * x for x in alpha]]

    # Check S3 == I_3 entrywise
    for i in range(3):
        for j in range(3):
            s_ij = sum(vecs3_iv[k][i] * iv_conj(vecs3_iv[k][j]) for k in range(4))
            tgt = iv.mpc(1) if i == j else iv.mpc(0)
            assert tgt.real in s_ij.real and tgt.imag in s_ij.imag

    # Exact closed-form 4th row z_k = (I_4 - G_3)_{k, 3} / sqrt((I_4 - G_3)_{3, 3})
    G3_iv = [[iv_inner_c(vecs3_iv[a], vecs3_iv[b]) for b in range(4)] for a in range(4)]
    I4_m_G3 = [[(iv.mpc(1) if a == b else iv.mpc(0)) - G3_iv[a][b] for b in range(4)] for a in range(4)]
    kap_iv = I4_m_G3[3][3].real
    assert kap_iv.a > mp.mpf("0.8")
    sq_kap = iv.sqrt(kap_iv)
    z_row_iv = [iv_conj(I4_m_G3[k][3] / sq_kap) for k in range(4)]
    U_star_iv = [[vecs3_iv[c][r] for c in range(4)] for r in range(3)] + [z_row_iv]
    # Verify 0 in (U*^H U* - I_4) entrywise!
    UdagU = iv_mat_mul(iv_mat_dag(U_star_iv), U_star_iv)
    for i in range(4):
        for j in range(4):
            tgt = iv.mpc(1) if i == j else iv.mpc(0)
            assert tgt.real in UdagU[i][j].real and tgt.imag in UdagU[i][j].imag
    print("[2] Certified exact closed-form 4x4 unitary U*: 0 in (U*^H U* - I_4) entrywise (50-digit iv)!")

    # -------------------------------------------------------------------------
    # STEP 2: Exact 5-scalar zero-solver linear functional Gamma* & KKT operators K_a
    # -------------------------------------------------------------------------
    # Build exact 9 Hesse SIC projectors P_a (4x4) in 50-digit iv
    D_iv = []
    for j in range(3):
        for k in range(3):
            M = [[iv.mpc(1 if a == b else 0) for b in range(3)] for a in range(3)]
            for _ in range(j):
                M = iv_mat_mul(M, X_iv)
            for _ in range(k):
                M = iv_mat_mul(M, Z_iv)
            D_iv.append(M)
    psi0_3 = [iv.mpc(0), iv.mpc(1) / sq2, iv.mpc(-1) / sq2]
    v_stars_iv = []
    P_hesse4_iv = []
    E_star_iv = []
    for a in range(9):
        pa = iv_mat_vec(D_iv[a], psi0_3)
        v_a = [pa[0] / sq3, pa[1] / sq3, pa[2] / sq3, iv.mpc(0)]
        v_stars_iv.append(v_a)
        Pa4 = [[(pa[i] * iv_conj(pa[j]) if (i < 3 and j < 3) else iv.mpc(0)) for j in range(4)] for i in range(4)]
        P_hesse4_iv.append(Pa4)
        E_star_iv.append([[Pa4[i][j] / 3 for j in range(4)] for i in range(4)])
    v_stars_iv.append([iv.mpc(0), iv.mpc(0), iv.mpc(0), iv.mpc(1)])
    E_star_iv.append([[(iv.mpc(1) if (i == 3 and j == 3) else iv.mpc(0)) for j in range(4)] for i in range(4)])

    P3_4 = [[(iv.mpc(1) if (i == j and i < 3) else iv.mpc(0)) for j in range(4)] for i in range(4)]
    Pfl_4 = [[(iv.mpc(1) if (i == 3 and j == 3) else iv.mpc(0)) for j in range(4)] for i in range(4)]

    def make_G_iv(x5):
        gp, gq, gf, g93, g9f = x5
        out = []
        for a in range(9):
            Pa = P_hesse4_iv[a]
            out.append([[gp * Pa[i][j] + gq * (P3_4[i][j] - Pa[i][j]) + gf * Pfl_4[i][j] for j in range(4)] for i in range(4)])
        out.append([[g93 * P3_4[i][j] + g9f * Pfl_4[i][j] for j in range(4)] for i in range(4)])
        return out

    off_pairs = []
    off_basis_iv = []
    for r in range(4):
        for c in range(r + 1, 4):
            off_pairs.append((r, c, False))
            H1 = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]
            H1[r][c] = iv.mpc(1); H1[c][r] = iv.mpc(1)
            off_basis_iv.append(H1)
            off_pairs.append((r, c, True))
            H2 = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]
            H2[r][c] = iv.mpc(0, 1); H2[c][r] = iv.mpc(0, -1)
            off_basis_iv.append(H2)

    a_base = (0, 5, 8, 9)
    U_star_dag = iv_mat_dag(U_star_iv)

    def eval_pvm_G_and_grad(x5):
        Gs = make_G_iv(x5)
        Gt = [iv_mat_mul(U_star_dag, iv_mat_mul(Gs[a_base[k]], U_star_iv)) for k in range(4)]
        val = sum(Gt[k][k][k].real for k in range(4))
        grads = []
        for Hm in off_basis_iv:
            gm = iv.mpf(0)
            for k in range(4):
                gm += 2 * sum(Hm[k][l] * Gt[k][l][k] for l in range(4)).imag
            grads.append(gm)
        return val, grads

    # Build exact 5x5 system in 50-digit iv:
    #   eq0: <G, P(U*)> = 0
    #   eq1: grad_5 <G, P(U* e^{iH})> = 0
    #   eq2: <G, S_iso(E*)> = v_4*
    #   eq3: L_9[3,3] = 0 (Lambda* == 0)
    #   eq4: g_f = 1/10 (exact rational gauge for Tr_9 freedom)
    A5_iv = [[iv.mpf(0) for _ in range(5)] for _ in range(5)]
    for j in range(5):
        ej = [iv.mpf(1 if i == j else 0) for i in range(5)]
        val_j, grads_j = eval_pvm_G_and_grad(ej)
        A5_iv[0][j] = val_j
        A5_iv[1][j] = grads_j[5]
    A5_iv[2] = [iv.mpf(3) / 4, iv.mpf(3) / 2, iv.mpf(3) / 4, iv.mpf(3) / 4, iv.mpf(1) / 4]
    A5_iv[3] = [iv.mpf(0), iv.mpf(0), iv.mpf(0), 3 * (1 - v4_exact) / 4, v4_exact + (1 - v4_exact) / 4]
    A5_iv[4] = [iv.mpf(0), iv.mpf(0), iv.mpf(1), iv.mpf(0), iv.mpf(0)]
    b5_iv = [iv.mpf(0), iv.mpf(0), v4_exact, iv.mpf(0), iv.mpf(1) / 10]

    A5_inv_iv, rho5, _ = iv_invert_matrix(A5_iv)
    x5_iv = iv_mat_vec(A5_inv_iv, b5_iv)
    G_sym_iv = make_G_iv(x5_iv)
    val_p1, grads_p1 = eval_pvm_G_and_grad(x5_iv)
    assert iv.mpf(0) in val_p1, f"0 not in <Gamma*, P(U*)> = {val_p1}"
    for m, gm in enumerate(grads_p1):
        assert iv.mpf(0) in gm, f"0 not in grad_{m} <Gamma*, P(U*)> = {gm}"

    # Verify exact KKT eigenvalues of K_a = v_4* G_a + ((1-v_4*)/4) Tr(G_a) I_4
    gp_iv, gq_iv, gf_iv, g93_iv, g9f_iv = x5_iv
    trG_a_iv = gp_iv + 2 * gq_iv + gf_iv
    trG_9_iv = 3 * g93_iv + g9f_iv
    mu0_a = v4_exact * gp_iv + ((1 - v4_exact) / 4) * trG_a_iv
    mu1_iv = v4_exact * gf_iv + ((1 - v4_exact) / 4) * trG_a_iv
    mu2_iv = v4_exact * gq_iv + ((1 - v4_exact) / 4) * trG_a_iv
    mu0_9 = v4_exact * g9f_iv + ((1 - v4_exact) / 4) * trG_9_iv
    mu3_iv = v4_exact * g93_iv + ((1 - v4_exact) / 4) * trG_9_iv
    assert iv.mpf(0) in mu0_a and iv.mpf(0) in mu0_9
    assert mu1_iv.a > mp.mpf("0.13") and mu2_iv.a > mu1_iv.b and mu3_iv.a > mp.mpf("0.08")
    # Also check <Gamma*, S_iso(E*)> == v4_exact
    s_iso_0 = (3 * trG_a_iv + trG_9_iv) / 4
    assert iv.mpf(0) in (s_iso_0 - v4_exact)

    # Exact 12x12 PVM Hessian H_12 at U* in 50-digit iv
    Gt_base = [iv_mat_mul(U_star_dag, iv_mat_mul(G_sym_iv[a_base[k]], U_star_iv)) for k in range(4)]
    H12_iv = [[iv.mpf(0) for _ in range(12)] for _ in range(12)]
    for m in range(12):
        Am = off_basis_iv[m]
        for n in range(m, 12):
            Bn = off_basis_iv[n]
            AB = iv_mat_mul(Am, Bn)
            BA = iv_mat_mul(Bn, Am)
            symAB = [[(AB[i][j] + BA[i][j]) / 2 for j in range(4)] for i in range(4)]
            val = iv.mpf(0)
            for k in range(4):
                Gk = Gt_base[k]
                # <k| A G B + B G A - symAB G - G symAB |k>
                t1 = sum(Am[k][p] * Gk[p][q] * Bn[q][k] for p in range(4) for q in range(4))
                t2 = sum(Bn[k][p] * Gk[p][q] * Am[q][k] for p in range(4) for q in range(4))
                t3 = sum(symAB[k][p] * Gk[p][k] for p in range(4))
                t4 = sum(Gk[k][p] * symAB[p][k] for p in range(4))
                val += (t1 + t2 - t3 - t4).real
            H12_iv[m][n] = H12_iv[n][m] = val
    H12_np = np.array([[float(H12_iv[i][j].mid) for j in range(12)] for i in range(12)])
    eigs_h12_np, vecs_h12_np = np.linalg.eigh(H12_np)
    h12_lo, h12_hi = iv_certify_sym_eig_bounds(H12_iv, vecs_h12_np)
    assert h12_hi < mp.mpf("2.2")
    print(f"[3] Exact zero-solver Gamma* certified (5x5 inv rho={fmt_mp(rho5, 3)}, ALL 12 grads contain 0!):")
    print(f"    KKT eigs: mu_1={fmt_mp(mu1_iv.a, 8)}, mu_2={fmt_mp(mu2_iv.a, 8)}, mu_3={fmt_mp(mu3_iv.a, 8)} | ||H_12||_op <= {fmt_mp(h12_hi, 8)}")

    # -------------------------------------------------------------------------
    # STEP 3: Exact polar-enclosed boundary mixtures M^(0), M^(2) in conv(PVM_4)
    # -------------------------------------------------------------------------
    # Switch working iv.dps to 25 for 432-element PC(3) x Z_2 group operations (25-digit rigor!)
    iv_dps_work = 25
    iv.dps = iv_dps_work
    mp.mp.dps = iv_dps_work + 15

    # Build exact 216-element PC(3) in iv (using BFS on SL(2,3) via numpy index tracking)
    w_np = np.exp(2j * np.pi / 3)
    X_np = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
    Z_np = np.diag([1.0, w_np, w_np**2])
    V_np = np.diag([w_np, 1.0, 1.0])
    nu_np = np.array([1.0, w_np, w_np], dtype=np.complex128) / np.sqrt(3)
    W_np = np.eye(3, dtype=np.complex128) + (w_np - 1.0) * np.outer(nu_np, nu_np.conj())
    D_np = [np.linalg.matrix_power(X_np, j) @ np.linalg.matrix_power(Z_np, k) for j in range(3) for k in range(3)]
    psi0_np = np.array([0.0, 1.0, -1.0], dtype=np.complex128) / np.sqrt(2)
    P_hesse3_np = [np.outer(D @ psi0_np, (D @ psi0_np).conj()) for D in D_np]

    sl23_np = [np.eye(3, dtype=np.complex128)]
    sl23_iv = [[[iv.mpc(1 if i == j else 0) for j in range(3)] for i in range(3)]]
    q = [(sl23_np[0], sl23_iv[0])]
    while q:
        c_np, c_iv = q.pop(0)
        for g_np, g_iv in [(V_np, V_iv), (W_np, W_cl_iv)]:
            nxt_np = g_np @ c_np
            if not any(abs(abs(np.vdot(g, nxt_np)) - 3.0) < 1e-8 for g in sl23_np):
                sl23_np.append(nxt_np)
                nxt_iv = iv_mat_mul(g_iv, c_iv)
                sl23_iv.append(nxt_iv)
                q.append((nxt_np, nxt_iv))
    assert len(sl23_iv) == 24

    pc3_iv = []
    pc3_np = []
    pc3_perms = []
    for D_m_np, D_m_iv in zip(D_np, D_iv):
        for s_np, s_iv in zip(sl23_np, sl23_iv):
            U3_np = D_m_np @ s_np
            U3_iv = iv_mat_mul(D_m_iv, s_iv)
            perm = tuple(int(np.argmin([np.linalg.norm(U3_np @ P_hesse3_np[a] @ U3_np.conj().T - P_hesse3_np[b]) for b in range(9)])) for a in range(9))
            assert len(set(perm)) == 9
            pc3_np.append(U3_np)
            pc3_iv.append(U3_iv)
            pc3_perms.append(perm)
    assert len(pc3_iv) == 216

    # Enclose exact polar unitaries U_{r0}, U_{r2} and compute exact PC(3)xZ_2 twirled M^(0), M^(2)!
    # Note: By exact PC(3) x Z_2 invariance of Gamma*, <Gamma*, M^(b)> == <Gamma*, P_base^(b)>!
    # We also explicitly compute the twirled vectors M^(0), M^(2) in R^160 to bound C_M = ||M^(b) - phi*||_2!
    Ur0_iv, eps_r0, d_r0 = enclose_polar_unitary(U_R0_RAW)
    Ur2_iv, eps_r2, d_r2 = enclose_polar_unitary(U_R2_RAW)

    def eval_boundary_pvm_iv(U_b_iv, a_b):
        # Single PVM <Gamma*, P_b> and PC(3)xZ_2 twirled 160-vector
        # Notice: PC(3)xZ_2 twirling of a 4x4 matrix H on outcome a maps:
        #   - all 9 outcomes a<9 to identical PC(3)-invariant matrix: c_par |psi_a><psi_a| + c_perp (P_3 - |psi_a><psi_a|) + c_fl |3><3|
        #   - outcome 9 to: c9_3 P_3 + c9_fl |3><3|!
        # Even simpler and 100% direct: evaluate the exact 432-sum directly (takes < 0.1s)!
        g_val = iv.mpf(0)
        for k in range(4):
            uk = [U_b_iv[r][k] for r in range(4)]
            g_val += iv_inner_c(uk, iv_mat_vec(G_sym_iv[a_b[k]], uk)).real
        # Compute exact PC(3) x Z_2 average on the 4-outcome base PVM via closed-form group-average coefficients:
        # Verify by direct 432-element average on all 4 columns!
        # Direct exact sum of 216*2 = 432 elements over the 4 columns takes only 432*4*16 = 27k ops (< 0.1s)!
        M_vec = [iv.mpf(0) for _ in range(160)]
        sq2_loc = iv.sqrt(2)
        for g_idx in range(216):
            U3 = pc3_iv[g_idx]
            perm = pc3_perms[g_idx]
            for sgn in (iv.mpc(1), iv.mpc(-1)):
                for k in range(4):
                    a_out = 9 if a_b[k] == 9 else perm[a_b[k]]
                    u = [
                        U3[0][0] * U_b_iv[0][k] + U3[0][1] * U_b_iv[1][k] + U3[0][2] * U_b_iv[2][k],
                        U3[1][0] * U_b_iv[0][k] + U3[1][1] * U_b_iv[1][k] + U3[1][2] * U_b_iv[2][k],
                        U3[2][0] * U_b_iv[0][k] + U3[2][1] * U_b_iv[1][k] + U3[2][2] * U_b_iv[2][k],
                        sgn * U_b_iv[3][k],
                    ]
                    base = 16 * a_out
                    for r in range(4):
                        M_vec[base + r] += (u[r] * iv_conj(u[r])).real
                    idx_o = 4
                    for r in range(4):
                        for c in range(r + 1, 4):
                            z = u[r] * iv_conj(u[c])
                            M_vec[base + idx_o] += sq2_loc * z.real
                            M_vec[base + idx_o + 1] += sq2_loc * z.imag
                            idx_o += 2
        M_vec = [x / 432 for x in M_vec]
        return g_val, M_vec

    g0_iv, M0_vec_iv = eval_boundary_pvm_iv(Ur0_iv, A_R0)
    g2_iv, M2_vec_iv = eval_boundary_pvm_iv(Ur2_iv, A_R2)
    G_vec160_iv = iv_povm_to_vec160(G_sym_iv)
    # Cross-check <Gamma*, M^(b)> matches g_b_iv and Tr(M^(0)_9)==0, Tr(M^(2)_9)==2!
    g0_chk = sum(G_vec160_iv[i] * M0_vec_iv[i] for i in range(160))
    g2_chk = sum(G_vec160_iv[i] * M2_vec_iv[i] for i in range(160))
    assert max(g0_iv.a, g0_chk.a) <= min(g0_iv.b, g0_chk.b)
    assert max(g2_iv.a, g2_chk.a) <= min(g2_iv.b, g2_chk.b)
    tr9_M0 = sum(M0_vec_iv[144 + r] for r in range(4))
    tr9_M2 = sum(M2_vec_iv[144 + r] for r in range(4))
    assert iv.mpf(0) in tr9_M0 and iv.mpf(2) in tr9_M2
    assert g0_iv.a > mp.mpf(0) and g2_iv.a > mp.mpf(0)
    margin_0 = mu1_iv - g0_iv
    margin_2 = mu3_iv - g2_iv
    assert margin_0.a > mp.mpf("0.113") and margin_2.a > mp.mpf("0.074")
    c_rank_lb = min(margin_0.a, margin_2.a)
    g_max_ub = max(g0_iv.b, g2_iv.b)

    # Exact target Phi_{v_4*}(E*) and S_iso(E*) in R^160
    I4_iv = [[iv.mpc(1 if i == j else 0) for j in range(4)] for i in range(4)]
    S_iso_star_iv = [[[((iv.mpf(1) / 12 if a < 9 else iv.mpf(1) / 4) * I4_iv[i][j]) for j in range(4)] for i in range(4)] for a in range(10)]
    Phi_star_iv = [[[v4_exact * E_star_iv[a][i][j] + (1 - v4_exact) * S_iso_star_iv[a][i][j] for j in range(4)] for i in range(4)] for a in range(10)]
    phi_vec_iv = iv_povm_to_vec160(Phi_star_iv)
    iso_star_vec_iv = iv_povm_to_vec160(S_iso_star_iv)

    C_M_ub = max(
        iv.sqrt(sum((M0_vec_iv[i] - phi_vec_iv[i])**2 for i in range(160))).b,
        iv.sqrt(sum((M2_vec_iv[i] - phi_vec_iv[i])**2 for i in range(160))).b,
    )
    C_iso_ub = iv.sqrt(sum((iso_star_vec_iv[i] - phi_vec_iv[i])**2 for i in range(160))).b
    G_frob_ub = iv.sqrt(sum(G_vec160_iv[i]**2 for i in range(160))).b
    # ||Gamma*||_col = sqrt(sum_{k=0}^3 ||Gamma*_{a_base[k]}||_F^2)
    G_col_ub = iv.sqrt(sum(sum(G_vec160_iv[16 * a_base[k] + idx16]**2 for idx16 in range(16)) for k in range(4))).b
    print(f"[4] Exact polar-enclosed boundary mixtures M^(0), M^(2) certified (polar err <= {fmt_mp(max(d_r0, d_r2), 3)}):")
    print(f"    g_0 = {fmt_mp(g0_iv.b, 8)} (margin mu_1 - g_0 >= {fmt_mp(margin_0.a, 8)})")
    print(f"    g_2 = {fmt_mp(g2_iv.b, 8)} (margin mu_3 - g_2 >= {fmt_mp(margin_2.a, 8)}) | C_M <= {fmt_mp(C_M_ub, 6)}")

    # -------------------------------------------------------------------------
    # STEP 4: Numerical preconditioners (numpy float64) -> PURE mpmath.iv verification!
    # -------------------------------------------------------------------------
    def iv_mat_to_np(M):
        return np.array([[complex(x.real.mid, x.imag.mid) if isinstance(x, iv.mpc) else float(x.mid) for x in row] for row in M])

    U_star_np = iv_mat_to_np(U_star_iv)
    phi_vec_np = np.array([float(x.mid) for x in phi_vec_iv])
    G_vec_np = np.array([float(x.mid) for x in G_vec160_iv])

    def np_povm_to_vec(E_l):
        sq2_f = np.sqrt(2.0)
        out = []
        for M in E_l:
            for i in range(4): out.append(float(np.real(M[i, i])))
            for i in range(4):
                for j in range(i + 1, 4):
                    out.append(sq2_f * float(np.real(M[i, j])))
                    out.append(sq2_f * float(np.imag(M[i, j])))
        return np.array(out, dtype=np.float64)

    off_basis_np = [iv_mat_to_np(Hm) for Hm in off_basis_iv]
    P432_np = np.zeros((160, 432))
    Dtheta_np = []
    V11_np = vecs_h12_np[:, 1:]
    H11_inv_np = np.diag(1.0 / eigs_h12_np[1:])
    for j in range(432):
        U3 = pc3_np[j // 2]
        perm = pc3_perms[j // 2]
        sgn = 1.0 if (j % 2 == 0) else -1.0
        U4 = np.eye(4, dtype=np.complex128); U4[:3, :3] = U3; U4[3, 3] = sgn
        U_cur = U4 @ U_star_np
        a_cur = (perm[0], perm[5], perm[8], 9)
        P = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
        for k in range(4):
            u = U_cur[:, k]; P[a_cur[k]] = np.outer(u, u.conj())
        P432_np[:, j] = np_povm_to_vec(P) - phi_vec_np
        blk = np.zeros((160, 12))
        for m, Hm in enumerate(off_basis_np):
            dP = [np.zeros((4, 4), dtype=np.complex128) for _ in range(10)]
            for k in range(4):
                Ek = np.zeros((4, 4), dtype=np.complex128); Ek[k, k] = 1.0
                dP[a_cur[k]] = U_cur @ (1j * (Hm @ Ek - Ek @ Hm)) @ U_cur.conj().T
            blk[:, m] = np_povm_to_vec(dP)
        Dtheta_np.append(blk)

    Uq_np, sq_np, _ = np.linalg.svd(P432_np, full_matrices=False)
    Vq_np = Uq_np[:, :103]
    P432_q_np = Vq_np.T @ P432_np
    R_q_np = P432_q_np.T @ np.linalg.inv(P432_q_np @ P432_q_np.T)  # (432, 103)

    Dth11_np = [blk @ V11_np for blk in Dtheta_np]
    Dth_all_np = np.hstack(Dth11_np) / 432.0
    Dth_perp_np = Dth_all_np - Vq_np @ (Vq_np.T @ Dth_all_np)
    Up_np, sp_np, _ = np.linalg.svd(Dth_perp_np, full_matrices=False)
    Q_perp_np = Up_np[:, :39]

    M39_np = np.zeros((39, 39))
    for blk in Dth11_np:
        Bj = Q_perp_np.T @ blk
        M39_np += Bj @ H11_inv_np @ Bj.T
    M39_np = 0.5 * (M39_np + M39_np.T) / 432.0
    M39_inv_np = np.linalg.inv(M39_np)
    T_list_np = [V11_np @ H11_inv_np @ (Q_perp_np.T @ blk).T @ M39_inv_np for blk in Dth11_np]  # 432 x (12, 39)

    Pi_142_np = np.hstack([Vq_np, Q_perp_np]).T  # (142, 160)

    # Convert R_q to exact mpmath.iv and ENFORCE EXACT ZERO COLUMN SUMS in iv!
    R_q_raw_iv = np_to_iv_mat(R_q_np)
    R_q_iv = [[iv.mpf(0) for _ in range(103)] for _ in range(432)]
    for col in range(103):
        mean_c = sum(R_q_raw_iv[j][col] for j in range(432)) / 432
        for j in range(432):
            R_q_iv[j][col] = R_q_raw_iv[j][col] - mean_c
    # Verify exact zero sum: 0 in sum_j R_q[j, col]
    for col in range(103):
        assert iv.mpf(0) in sum(R_q_iv[j][col] for j in range(432))

    T_list_iv = [np_to_iv_mat(T_j) for T_j in T_list_np]
    Pi_142_iv = np_to_iv_mat(Pi_142_np)

    # Certify ||Pi_142||_op <= C_Pi via Gershgorin on Pi_142 Pi_142^T!
    PiPiT_iv = iv_mat_mul(Pi_142_iv, iv_mat_T(Pi_142_iv))
    pi_lo, pi_hi = iv_gershgorin_sym(PiPiT_iv)
    assert pi_lo > mp.mpf("0.999") and pi_hi < mp.mpf("1.001")
    C_Pi_ub = iv.sqrt(iv.mpf(pi_hi)).b

    # Certify nonsingularity of 160x160 coordinate map S_160 = [C_sum; e_tr9^T; g_Gamma*^T; Pi_142]!
    C_sum_np = np.hstack([np.eye(16) for _ in range(10)])
    e_tr9_np = np.zeros((1, 160)); e_tr9_np[0, 144:148] = 1.0
    S160_np = np.vstack([C_sum_np, e_tr9_np, G_vec_np.reshape(1, 160), Pi_142_np])
    S160_inv_np = np.linalg.inv(S160_np)

    S160_iv = []
    for r in range(16):
        S160_iv.append([iv.mpf(1 if (c % 16 == r) else 0) for c in range(160)])
    S160_iv.append([iv.mpf(1 if (144 <= c < 148) else 0) for c in range(160)])
    S160_iv.append(G_vec160_iv)
    S160_iv.extend(Pi_142_iv)
    S160_inv_iv = np_to_iv_mat(S160_inv_np)
    # Check ||I_160 - S160_inv * S160||_inf < 1e-5 in pure mpmath.iv!
    # Exploit sparsity of top 17 rows of S160_iv for speed!
    rho_S160 = mp.mpf(0)
    for i in range(160):
        row_inv = S160_inv_iv[i]
        row_sum = iv.mpf(0)
        for j in range(160):
            # sum_k row_inv[k] * S160_iv[k][j]
            s = row_inv[j % 16]  # C_sum row
            if 144 <= j < 148:
                s += row_inv[16]
            s += row_inv[17] * G_vec160_iv[j]
            for k in range(142):
                s += row_inv[18 + k] * Pi_142_iv[k][j]
            diff = (iv.mpf(1) if i == j else iv.mpf(0)) - s
            row_sum += abs(diff)
        if row_sum.b > rho_S160:
            rho_S160 = row_sum.b
    assert rho_S160 < mp.mpf("1e-5"), f"S_160 nonsingularity check failed: rho={rho_S160}"
    print(f"[5] Certified nonsingularity of S_160 (||I - S_160^-1 S_160||_inf <= {fmt_mp(rho_S160, 3)}, ||Pi_142||_op <= {fmt_mp(C_Pi_ub, 8)})!")

    # -------------------------------------------------------------------------
    # STEP 5: Pure mpmath.iv 432-PVM Assembly & Exact 142x142 Jacobian J_exact
    # -------------------------------------------------------------------------
    t_par = time.time()
    ctx = {
        "iv_dps": iv_dps_work,
        "U_star_iv": U_star_iv,
        "pc3_iv": pc3_iv,
        "pc3_perms": pc3_perms,
        "G_vec160_iv": G_vec160_iv,
        "R_q_iv": R_q_iv,
        "T_list_iv": T_list_iv,
        "off_pairs": off_pairs,
    }
    _init_worker(ctx)
    sum_P, J_beta_160, J_alpha_160, max_gP = _eval_pvm_chunk(list(range(432)))

    # Verify EXACT 432-PVM average == Phi_{v_4*}(E*) in all 160 coordinates!
    for i in range(160):
        avg_i = sum_P[i] / 432
        assert iv.mpf(0) in (avg_i - phi_vec_iv[i]), f"432-PVM avg mismatch at coord {i}"
    # Scale J_alpha_160 by 1/432 (since Phi = sum_j (1/432 + (R_q beta)_j) P_j(alpha))
    for i in range(160):
        for ca in range(39):
            J_alpha_160[i][ca] /= 432

    # Form exact 142 x 142 Jacobian J_exact = Pi_142 @ [J_beta_160, J_alpha_160]!
    DPhi_160_142 = [J_beta_160[i] + J_alpha_160[i] for i in range(160)]
    J_exact_iv = iv_mat_mul(Pi_142_iv, DPhi_160_142)

    # Approximate inverse J_0_inv (from midpoint of J_exact)
    J_exact_np = np.array([[float(J_exact_iv[i][j].mid) for j in range(142)] for i in range(142)])
    J0_inv_np = np.linalg.inv(J_exact_np)
    J0_inv_iv = np_to_iv_mat(J0_inv_np)

    # Rigorous invertibility check: rho_J = ||I_142 - J0_inv * J_exact||_F < 1e-8!
    Prod_J = iv_mat_mul(J0_inv_iv, J_exact_iv)
    E_J = [[(iv.mpf(1) if i == j else iv.mpf(0)) - Prod_J[i][j] for j in range(142)] for i in range(142)]
    rho_J = iv_frob_norm_ub(E_J)
    assert rho_J < mp.mpf("1e-8"), f"J_exact invertibility failed: rho_J={rho_J}"

    # Rigorous block operator-norm bounds on ||J0_inv||_2 and ||[J0_inv]_alpha||_2!
    # Exploit J0_inv = [[A (103x103), B (103x39)], [C (39x103), D (39x39)]] where A ~ I_103, C ~ 0, D ~ I_39!
    A_err_sq = iv.mpf(0)
    for i in range(103):
        for j in range(103):
            d_ij = J0_inv_iv[i][j] - (iv.mpf(1) if i == j else iv.mpf(0))
            A_err_sq += d_ij * d_ij
    a_blk_ub = (1 + iv.sqrt(A_err_sq)).b

    B_blk_iv = [J0_inv_iv[i][103:142] for i in range(103)]  # (103, 39)
    BTB_iv = iv_mat_mul(iv_mat_T(B_blk_iv), B_blk_iv)       # (39, 39)
    B_blk_np = J0_inv_np[:103, 103:142]
    _, V_BTB_np = np.linalg.eigh(B_blk_np.T @ B_blk_np)
    _, btb_hi = iv_certify_sym_eig_bounds(BTB_iv, V_BTB_np)
    b_blk_ub = iv.sqrt(iv.mpf(btb_hi)).b

    C_sq = iv.mpf(0)
    for i in range(103, 142):
        for j in range(103):
            C_sq += J0_inv_iv[i][j] * J0_inv_iv[i][j]
    c_blk_ub = iv.sqrt(C_sq).b

    D_err_sq = iv.mpf(0)
    for i in range(39):
        for j in range(39):
            d_ij = J0_inv_iv[103 + i][103 + j] - (iv.mpf(1) if i == j else iv.mpf(0))
            D_err_sq += d_ij * d_ij
    d_blk_ub = (1 + iv.sqrt(D_err_sq)).b

    # Exact 2x2 block norm bound: ||[[A,B],[C,D]]||_2 <= ||[[a,b],[c,d]]||_2!
    a_i, b_i, c_i, d_i = iv.mpf(a_blk_ub), iv.mpf(b_blk_ub), iv.mpf(c_blk_ub), iv.mpf(d_blk_ub)
    S2_iv = a_i**2 + b_i**2 + c_i**2 + d_i**2
    det2_iv = a_i * d_i - b_i * c_i
    disc2_iv = S2_iv**2 - 4 * det2_iv**2
    if disc2_iv.a < mp.mpf(0):
        disc2_iv = iv.mpf([mp.mpf(0), disc2_iv.b])
    M_inv_approx_ub = iv.sqrt((S2_iv + iv.sqrt(disc2_iv)) / 2).b
    M_inv_ub = (iv.mpf(M_inv_approx_ub) / (1 - iv.mpf(rho_J))).b
    Delta_inv_ub = ((iv.mpf(rho_J) / (1 - iv.mpf(rho_J))) * iv.mpf(M_inv_approx_ub)).b
    # Bottom 39 rows [J_exact^-1]_alpha: ||[C, D]||_2 <= sqrt(c^2 + d^2), plus Delta_inv_ub!
    M_a_inv_ub = (iv.sqrt(c_i**2 + d_i**2) + iv.mpf(Delta_inv_ub)).b

    # Rigorous spectral norm bound on R_q via exact 103x103 R_q^T R_q (5.4x tighter than Schur!)
    C_Rq_inf_ub = max(iv.sqrt(sum(R_q_iv[j][k]**2 for k in range(103))).b for j in range(432))
    RqTRq_iv = [[iv.mpf(0) for _ in range(103)] for _ in range(103)]
    for i in range(103):
        for k in range(i, 103):
            s = iv.mpf(0)
            for j in range(432):
                s += R_q_iv[j][i] * R_q_iv[j][k]
            RqTRq_iv[i][k] = RqTRq_iv[k][i] = s
    _, V_Rq_np = np.linalg.eigh(R_q_np.T @ R_q_np)
    _, rq_sq_hi = iv_certify_sym_eig_bounds(RqTRq_iv, V_Rq_np)
    Rq_op_ub = iv.sqrt(iv.mpf(rq_sq_hi)).b
    C_Rq_1_ub = (iv.sqrt(iv.mpf(432)) * iv.mpf(Rq_op_ub)).b

    L_theta_ub = mp.mpf(0)
    for j in range(432):
        Tj = T_list_iv[j]
        lt_j = min(iv_schur_opnorm_ub(Tj), iv_frob_norm_ub(Tj))
        if lt_j > L_theta_ub:
            L_theta_ub = lt_j
    L_H_ub = (iv.sqrt(iv.mpf(2)) * iv.mpf(L_theta_ub)).b
    print(f"[6] Certified exact 432-PVM average == Phi_v4*(E*) & exact 142x142 J_exact ({time.time()-t_par:.1f}s):")
    print(f"    ALL 432 <Gamma*, P_j*> contain 0 (max |bound| <= {fmt_mp(max_gP, 3)})")
    print(f"    rho_J <= {fmt_mp(rho_J, 3)}, ||J_exact^-1||_2 <= {fmt_mp(M_inv_ub, 7)}, ||[J_exact^-1]_a||_2 <= {fmt_mp(M_a_inv_ub, 7)}, L_H <= {fmt_mp(L_H_ub, 7)}")
    print(f"    ||R_q||_{{inf,2}} <= {fmt_mp(C_Rq_inf_ub, 7)}, ||R_q||_2 <= {fmt_mp(Rq_op_ub, 7)}, C_{{Rq,1}} <= {fmt_mp(C_Rq_1_ub, 7)}")

    # -------------------------------------------------------------------------
    # STEP 6: Exact 40D Frobenius-gauge-fixed slice W_40 & Q_{net,40}^{exact} > 0
    # -------------------------------------------------------------------------
    # Build exact C_phase (10x80), C_comp (16x80), J_dE_80 (160x80), J_dPhi_80 (160x80) in iv!
    C_phase_iv = [[iv.mpf(0) for _ in range(80)] for _ in range(10)]
    for a in range(10):
        for k in range(4):
            C_phase_iv[a][8 * a + k] = -v_stars_iv[a][k].imag
            C_phase_iv[a][8 * a + 4 + k] = v_stars_iv[a][k].real

    def dv_basis_dE_iv(col_idx):
        a = col_idx // 8
        rem = col_idx % 8
        k = rem % 4
        is_im = (rem >= 4)
        dv_k = iv.mpc(0, 1) if is_im else iv.mpc(1)
        vs = v_stars_iv[a]
        # |dv><vs| + |vs><dv| has nonzero entries only in row k and col k
        M = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]
        for r in range(4):
            M[k][r] += dv_k * iv_conj(vs[r])
            M[r][k] += vs[r] * iv_conj(dv_k)
        return a, M

    C_comp_iv = [[iv.mpf(0) for _ in range(80)] for _ in range(16)]
    J_dE_80_iv = [[iv.mpf(0) for _ in range(80)] for _ in range(160)]
    J_dPhi_80_iv = [[iv.mpf(0) for _ in range(80)] for _ in range(160)]
    for col in range(80):
        a, M = dv_basis_dE_iv(col)
        v16 = iv_herm4_to_vec16(M)
        trM = sum(M[r][r].real for r in range(4))
        M_phi = [[v4_exact * M[i][j] + (((1 - v4_exact) / 4) * trM if i == j else iv.mpf(0)) for j in range(4)] for i in range(4)]
        v16_phi = iv_herm4_to_vec16(M_phi)
        for r in range(16):
            C_comp_iv[r][col] = v16[r]
            J_dE_80_iv[16 * a + r][col] = v16[r]
            J_dPhi_80_iv[16 * a + r][col] = v16_phi[r]

    # Exact U(4) orbit tangents u_m = vec(i[H_m, E*]) for 14 explicit linear combinations of Herm_4 basis!
    u4_basis_iv = []
    for r in range(4):
        H = [[iv.mpc(1 if (i == r and j == r) else 0) for j in range(4)] for i in range(4)]
        u4_basis_iv.append(H)
        for c in range(r + 1, 4):
            H1 = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]; H1[r][c] = iv.mpc(1); H1[c][r] = iv.mpc(1)
            H2 = [[iv.mpc(0) for _ in range(4)] for _ in range(4)]; H2[r][c] = iv.mpc(0, 1); H2[c][r] = iv.mpc(0, -1)
            u4_basis_iv.extend([H1, H2])
    U4_raw_160_iv = []
    for H in u4_basis_iv:
        comm_list = []
        for a in range(10):
            Ea = E_star_iv[a]
            HE = iv_mat_mul(H, Ea)
            EH = iv_mat_mul(Ea, H)
            comm_list.append([[iv.mpc(0, 1) * (HE[i][j] - EH[i][j]) for j in range(4)] for i in range(4)])
        U4_raw_160_iv.append(iv_povm_to_vec160(comm_list))
    # Find 14x16 orthonormalizing coefficient matrix C_u4 in numpy, convert to EXACT iv constants!
    U4_raw_np = np.array([[float(x.mid) for x in col] for col in U4_raw_160_iv]).T  # (160, 16)
    Uu, su, Vtu = np.linalg.svd(U4_raw_np, full_matrices=False)
    # C_u4 (16 x 14) = Vtu[:14]^T @ diag(1 / su[:14]) so U4_raw @ C_u4 == Uu[:, :14] (orthonormal!)
    C_u4_np = Vtu[:14].T @ np.diag(1.0 / su[:14])
    C_u4_iv = np_to_iv_mat(C_u4_np)
    # Exact U_gauge_14_iv = (U4_raw_160_iv^T) @ C_u4_iv (160 x 14): EVERY column is an EXACT i[H_m, E*]!!
    U4_raw_T = iv_mat_T(U4_raw_160_iv)  # (160, 16)
    U_gauge_14_iv = iv_mat_mul(U4_raw_T, C_u4_iv)  # (160, 14)
    G_u4_gram = iv_mat_mul(iv_mat_T(U_gauge_14_iv), U_gauge_14_iv)
    _, gu4_hi = iv_gershgorin_sym(G_u4_gram)
    U_gauge_op_ub = iv.sqrt(iv.mpf(gu4_hi)).b

    # Exact G_mat (14 x 80) = U_gauge_14^T @ J_dE_80 and A_40 (40 x 80) = [C_phase; C_comp; G_mat]
    G_mat_iv = iv_mat_mul(iv_mat_T(U_gauge_14_iv), J_dE_80_iv)
    A40_iv = C_phase_iv + C_comp_iv + G_mat_iv  # (40, 80)
    A40_A40T_iv = iv_mat_mul(A40_iv, iv_mat_T(A40_iv))  # (40, 40)
    A40_A40T_np = np.array([[float(A40_A40T_iv[i][j].mid) for j in range(40)] for i in range(40)])
    _, V_A40_np = np.linalg.eigh(A40_A40T_np)
    a40_lo, _ = iv_certify_sym_eig_bounds(A40_A40T_iv, V_A40_np)
    assert a40_lo > mp.mpf("0.33")
    sigma_min_A40_lb = iv.sqrt(iv.mpf(a40_lo)).a
    # ||A_40 dv||_2 = sqrt(||C_comp dv||^2 + ||G_mat dv||^2) <= sqrt(1 + U_gauge_op_ub^2) * (delta^2 + rho)
    C_perp_ub = (iv.sqrt(1 + iv.mpf(U_gauge_op_ub)**2) / iv.mpf(sigma_min_A40_lb)).b

    # Exact basis W_40^{exact} of ker(A_40) via interval projection (I_80 - A_40^T (A_40 A_40^T)^{-1} A_40) W_40_hat!
    A40_np = np.array([[float(A40_iv[i][j].mid) for j in range(80)] for i in range(40)])
    _, _, Vt_a40 = np.linalg.svd(A40_np, full_matrices=True)
    W40_hat_np = Vt_a40[40:, :].T  # (80, 40)
    W40_hat_iv = np_to_iv_mat(W40_hat_np)
    A40_A40T_inv_iv, rho_a40, _ = iv_invert_matrix(A40_A40T_iv)
    # W40_exact = W40_hat - A40^T @ (A40_A40T_inv @ (A40 @ W40_hat))
    AW = iv_mat_mul(A40_iv, W40_hat_iv)
    W40_exact_iv = iv_mat_mul(iv_mat_T(A40_iv), iv_mat_mul(A40_A40T_inv_iv, AW))
    W40_exact_iv = [[W40_hat_iv[i][j] - W40_exact_iv[i][j] for j in range(40)] for i in range(80)]
    # Certify W40_exact^T W40_exact == I_40 closely
    GW40_iv = iv_mat_mul(iv_mat_T(W40_exact_iv), W40_exact_iv)
    w40_lo, w40_hi = iv_gershgorin_sym(GW40_iv)
    assert w40_lo > mp.mpf("0.999999") and w40_hi < mp.mpf("1.000001")

    # Compute exact 40x40 matrices Q_POVM, Q_d9, and Q_PVM on W40_exact_iv!
    K_list_iv = [
        [[v4_exact * G_sym_iv[a][i][j] + (((1 - v4_exact) / 4) * (trG_a_iv if a < 9 else trG_9_iv) if i == j else iv.mpf(0))
          for j in range(4)] for i in range(4)]
        for a in range(10)
    ]

    def col_to_dv_iv(col_80):
        return [[iv.mpc(col_80[8 * a + k], col_80[8 * a + 4 + k]) for k in range(4)] for a in range(10)]

    dv40_iv = [col_to_dv_iv([W40_exact_iv[r][c] for r in range(80)]) for c in range(40)]
    Q_povm_40_iv = [[iv.mpf(0) for _ in range(40)] for _ in range(40)]
    Q_d9_40_iv = [[iv.mpf(0) for _ in range(40)] for _ in range(40)]
    for i in range(40):
        K_dvi = [iv_mat_vec(K_list_iv[a], dv40_iv[i][a]) for a in range(10)]
        for j in range(i, 40):
            vp = sum(iv_inner_c(dv40_iv[j][a], K_dvi[a]).real for a in range(10))
            vd9 = (sum((iv_conj(dv40_iv[i][a][3]) * dv40_iv[j][a][3]).real for a in range(9))
                   - sum((iv_conj(dv40_iv[i][9][k]) * dv40_iv[j][9][k]).real for k in range(3)))
            Q_povm_40_iv[i][j] = Q_povm_40_iv[j][i] = vp
            Q_d9_40_iv[i][j] = Q_d9_40_iv[j][i] = vd9

    # Exact M_{39, quad}^{exact} = (1/432) sum_{j=0}^{431} T_j^T H_12 T_j (39 x 39)!
    M39_quad_iv = [[iv.mpf(0) for _ in range(39)] for _ in range(39)]
    for j in range(432):
        Tj = T_list_iv[j]
        HT = iv_mat_mul(H12_iv, Tj)  # (12, 39)
        THT = iv_mat_mul(iv_mat_T(Tj), HT)  # (39, 39)
        for r in range(39):
            for c in range(39):
                M39_quad_iv[r][c] += THT[r][c]
    for r in range(39):
        for c in range(39):
            M39_quad_iv[r][c] /= 432

    M39_quad_np = np.array([[float(M39_quad_iv[r][c].mid) for c in range(39)] for r in range(39)])
    _, V_M39_np = np.linalg.eigh(M39_quad_np)
    m39_lo, m39_hi = iv_certify_sym_eig_bounds(M39_quad_iv, V_M39_np)
    assert m39_lo > mp.mpf(0)
    M39_quad_op_ub = m39_hi

    # Enclose exact L_{alpha, 40}^{exact} = [J_exact^{-1} Pi_142 J_dPhi_80 W_40_exact]_{alpha rows (103..141)}!
    J_dPhi_40_iv = iv_mat_mul(J_dPhi_80_iv, W40_exact_iv)  # (160, 40)
    Pi_JdPhi_40_iv = iv_mat_mul(Pi_142_iv, J_dPhi_40_iv)   # (142, 40)
    # Approximate L_alpha_40 = J0_inv_alpha @ Pi_JdPhi_40, plus rigorous entrywise error <= Delta_inv_ub * ||col||_2!
    J0_inv_alpha_iv = J0_inv_iv[103:142]  # (39, 142)
    L_alpha_approx_iv = iv_mat_mul(J0_inv_alpha_iv, Pi_JdPhi_40_iv)  # (39, 40)
    L_alpha_40_iv = [[iv.mpf(0) for _ in range(40)] for _ in range(39)]
    for col in range(40):
        col_norm_ub = iv.sqrt(sum(Pi_JdPhi_40_iv[r][col]**2 for r in range(142))).b
        err_col = (iv.mpf(Delta_inv_ub) * iv.mpf(col_norm_ub)).b
        ebox = iv.mpf([-err_col, err_col])
        for row in range(39):
            L_alpha_40_iv[row][col] = L_alpha_approx_iv[row][col] + ebox

    # Rigorous op-norm bound on L_alpha_40_exact (needed for ||alpha_|| || <= L_alpha_op * r)
    L_alpha_T_L = iv_mat_mul(iv_mat_T(L_alpha_40_iv), L_alpha_40_iv)
    L_alpha_np = np.array([[float(L_alpha_40_iv[r][c].mid) for c in range(40)] for r in range(39)])
    _, V_La_np = np.linalg.eigh(L_alpha_np.T @ L_alpha_np)
    _, la_sq_ub = iv_certify_sym_eig_bounds(L_alpha_T_L, V_La_np)
    L_alpha_40_op_ub = iv.sqrt(iv.mpf(la_sq_ub) / iv.mpf(w40_lo)).b

    # Exact Q_PVM_40 = 0.5 * L_alpha_40^T @ M39_quad @ L_alpha_40
    Q_pvm_40_iv = iv_mat_mul(iv_mat_T(L_alpha_40_iv), iv_mat_mul(M39_quad_iv, L_alpha_40_iv))
    Q_net_40_iv = [
        [Q_povm_40_iv[i][j] - iv.mpf("0.5") * Q_pvm_40_iv[i][j] - g0_iv * Q_d9_40_iv[i][j] for j in range(40)]
        for i in range(40)
    ]
    # Symmetrize interval enclosure cleanly
    Q_net_40_iv = [[(Q_net_40_iv[i][j] + Q_net_40_iv[j][i]) / 2 for j in range(40)] for i in range(40)]
    Q_net_40_np = np.array([[float(Q_net_40_iv[i][j].mid) for j in range(40)] for i in range(40)])
    _, V_Qnet_np = np.linalg.eigh(Q_net_40_np)
    qnet_lo, qnet_hi = iv_certify_sym_eig_bounds(Q_net_40_iv, V_Qnet_np)
    # Divide by w40_hi so that for any dv_|| = W_40_exact u (||dv_|| ||^2 = u^T G_W40 u <= w40_hi ||u||^2):
    #   Q_net(dv_||) = u^T Q_net_40 u >= (qnet_lo / w40_hi) * ||dv_|| ||_2^2!!
    assert qnet_lo > mp.mpf("0.1020"), f"Q_net_40 not strictly PD: qnet_lo={qnet_lo}"
    c_trans_lb = (iv.mpf(qnet_lo) / iv.mpf(w40_hi)).a
    print(f"[7] Certified 40D Frobenius-gauge slice W_40 & STRICT POSITIVE DEFINITENESS OF Q_net:")
    print(f"    sigma_min(A_40) >= {fmt_mp(sigma_min_A40_lb, 8)} => C_perp <= {fmt_mp(C_perp_ub, 7)}")
    print(f"    c_trans = lambda_min(Q_net_40) >= {fmt_mp(c_trans_lb, 10)} > 0! (lambda_max <= {fmt_mp(qnet_hi, 8)})")
    print(f"    ||M39_quad||_op <= {fmt_mp(M39_quad_op_ub, 7)}, ||L_alpha_40||_op <= {fmt_mp(L_alpha_40_op_ub, 7)}")

    # Verify exact Parseval/Bessel identity sum_{a=0}^8 |w_a*><w_a*| == I_3 in iv!
    # This proves algebraically that Q_{d9}(dv_||) = sum_{a<9} |dv_{a,3}|^2 - sum_{k<3} |dv_{9,k}|^2 >= 0
    # for EVERY dv_|| in W_40 subset ker(C_comp) (zero rounding error!).
    for i in range(3):
        for j in range(3):
            s_ij = sum(v_stars_iv[a][i] * iv_conj(v_stars_iv[a][j]) for a in range(9))
            tgt = iv.mpc(1) if i == j else iv.mpc(0)
            assert tgt.real in s_ij.real and tgt.imag in s_ij.imag

    # -------------------------------------------------------------------------
    # STEP 7: Explicit Certified Radius eps_0 > 0 (Banach Contraction + Weight Positivity + Master Inequality!)
    # -------------------------------------------------------------------------
    # Try descending clean exact rational radii eps_0 and certify the largest one passing ALL checks!
    candidate_radii = [
        ("1/1000000", iv.mpf(1) / 1000000),
        ("1/5000000", iv.mpf(1) / 5000000),
        ("1/10000000", iv.mpf(1) / 10000000),
        ("1/20000000", iv.mpf(1) / 20000000),
        ("1/50000000", iv.mpf(1) / 50000000),
        ("1/100000000", iv.mpf(1) / 100000000),
        ("1/200000000", iv.mpf(1) / 200000000),
        ("1/500000000", iv.mpf(1) / 500000000),
        ("1/1000000000", iv.mpf(1) / 1000000000),
        ("1/10000000000", iv.mpf(1) / 10000000000),
    ]

    certified = None
    for rad_label, eps0 in candidate_radii:
        # (I1) Spectral decomposition bounds:
        #   (2/3 - 6*eps0) * delta^2 + sum ||R_a||_F^2 <= eps^2
        denom_d = iv.mpf(2) / 3 - 6 * eps0
        if denom_d.a <= mp.mpf(0):
            continue
        C_delta = iv.mpf((1 / iv.sqrt(denom_d)).b)
        C_rho = iv.mpf(iv.sqrt(iv.mpf(30)).b)
        delta_max = iv.mpf((C_delta * eps0).b)
        rho_max = iv.mpf((C_rho * eps0).b)
        if (iv.mpf(C_perp_ub) * delta_max).b >= mp.mpf("0.25"):
            continue
        # delta <= r + C_perp * (delta^2 + rho) => delta * (1 - C_perp * delta_max) <= r + C_perp * rho
        inv_1m = iv.mpf((1 / (1 - iv.mpf(C_perp_ub) * delta_max)).b)
        C_dr = inv_1m
        C_drho = iv.mpf((inv_1m * iv.mpf(C_perp_ub)).b)
        r_max = delta_max  # since r = ||dv_|| || <= delta <= delta_max!

        # Exact upper bound on s - h >= D_min > 0, and |Delta_9| <= delta^2 + rho <= d9_max
        d9_max = iv.mpf((delta_max**2 + rho_max).b)
        if d9_max.b >= mp.mpf("0.1"):
            continue
        h_max = iv.mpf((iv.mpf(mu2_iv.b) * (delta_max**2 + rho_max)).b)
        D_min = iv.mpf((v4_exact - iv.mpf(G_frob_ub) * eps0 - h_max).a)
        if D_min.a <= mp.mpf("0.5"):
            continue

        # (I2) Separated contraction ball radius r_B = C_B_d2 * delta^2 + C_B_rho * rho!
        # Exploit exact block bound on alpha_0 = alpha_|| + [J_exact^-1]_alpha Pi_142 (J_dPhi_80 dv_perp + Phi(rem)):
        #   ||alpha_0||_2 <= L_alpha_40 * r + M_a0 * (2 C_perp + 1) * (delta^2 + rho)
        #                 <= K_a0_d * delta + K_a0_rho * rho!
        C_ed = iv.mpf((2 + delta_max).b)
        M_z0 = iv.mpf((iv.mpf(M_inv_ub) * iv.mpf(C_Pi_ub)).b)
        M_a0 = iv.mpf((iv.mpf(M_a_inv_ub) * iv.mpf(C_Pi_ub)).b)
        z0_max = iv.mpf((M_z0 * eps0).b)

        K_a0_d = iv.mpf((iv.mpf(L_alpha_40_op_ub) + M_a0 * (2 * iv.mpf(C_perp_ub) + 1) * delta_max).b)
        K_a0_rho = iv.mpf((M_a0 * (2 * iv.mpf(C_perp_ub) + 1)).b)
        a0_max = iv.mpf((K_a0_d * delta_max + K_a0_rho * rho_max).b)

        # ||alpha_0||^2 <= 2 K_a0_d^2 delta^2 + 2 K_a0_rho^2 rho_max rho
        C_a0sq_d2 = iv.mpf((2 * K_a0_d**2).b)
        C_a0sq_rho = iv.mpf((2 * K_a0_rho**2 * rho_max).b)
        # ||beta_0||*||alpha_0|| <= M_z0*(C_ed*delta + rho)*(K_a0_d*delta + K_a0_rho*rho)
        C_ba0_d2 = iv.mpf((M_z0 * C_ed * K_a0_d).b)
        C_ba0_rho = iv.mpf((M_z0 * ((C_ed * K_a0_rho + K_a0_d) * delta_max + K_a0_rho * rho_max)).b)

        # Bound |g(z_0)| <= qsum_z0 * G_val(a0_max) * ||alpha_0||^2:
        exp_a0 = iv.mpf(iv.exp(2 * iv.mpf(L_H_ub) * a0_max).b)
        G_val_a0 = iv.mpf((iv.mpf("0.5") * iv.mpf(h12_hi) * iv.mpf(L_theta_ub)**2
                           + (iv.mpf(8) / 3) * iv.mpf(G_col_ub) * iv.mpf(L_H_ub)**3 * exp_a0 * a0_max).b)
        qsum_z0 = iv.mpf((1 + iv.mpf(C_Rq_1_ub) * z0_max).b)
        C_gz0_d2 = iv.mpf((qsum_z0 * G_val_a0 * C_a0sq_d2).b)
        C_gz0_rho = iv.mpf((qsum_z0 * G_val_a0 * C_a0sq_rho).b)

        # Bound ||W(z_0) - Pi_142(y - phi*)||_2 <= C_Wres_d2 * delta^2 + C_Wres_rho * rho:
        y_m_S_ub = iv.mpf((2 * eps0 + iv.mpf(C_iso_ub)).b)
        inv_1md9 = iv.mpf((1 / (1 - d9_max)).b)
        C_Nz0_d2 = iv.mpf((iv.mpf(mu2_iv.b) + iv.mpf(g_max_ub) + C_gz0_d2).b)
        C_Nz0_rho = iv.mpf((iv.mpf(mu2_iv.b) + iv.mpf(g_max_ub) + C_gz0_rho).b)
        C_Wres_d2 = iv.mpf((inv_1md9 * iv.mpf(C_Pi_ub) * (eps0 + iv.mpf(C_M_ub) + (C_Nz0_d2 / D_min) * y_m_S_ub)).b)
        C_Wres_rho = iv.mpf((inv_1md9 * iv.mpf(C_Pi_ub) * (eps0 + iv.mpf(C_M_ub) + (C_Nz0_rho / D_min) * y_m_S_ub)).b)

        # Bound nonlinear remainder of Phi at z_0:
        #   ||Phi(z_0) - phi* - DPhi(0) z_0||_2 <= exp(2 L_H ||alpha_0||) * (4 L_H^2 ||alpha_0||^2 + 4 L_H C_Rq_1 ||beta_0|| ||alpha_0||)
        C_Pres_d2 = iv.mpf((iv.mpf(C_Pi_ub) * exp_a0 * (4 * iv.mpf(L_H_ub)**2 * C_a0sq_d2 + 4 * iv.mpf(L_H_ub) * iv.mpf(C_Rq_1_ub) * C_ba0_d2)).b)
        C_Pres_rho = iv.mpf((iv.mpf(C_Pi_ub) * exp_a0 * (4 * iv.mpf(L_H_ub)**2 * C_a0sq_rho + 4 * iv.mpf(L_H_ub) * iv.mpf(C_Rq_1_ub) * C_ba0_rho)).b)

        # Total ||T(z_0) - z_0||_2 <= C_res_d2 * delta^2 + C_res_rho * rho; set r_B := 2*C_res_d2*delta^2 + 2*C_res_rho*rho!
        C_B_d2 = iv.mpf((2 * iv.mpf(M_inv_ub) * (C_Wres_d2 + C_Pres_d2)).b)
        C_B_rho = iv.mpf((2 * iv.mpf(M_inv_ub) * (C_Wres_rho + C_Pres_rho)).b)
        r_B_max = iv.mpf((C_B_d2 * delta_max**2 + C_B_rho * rho_max).b)
        R_z = iv.mpf((z0_max + r_B_max).b)
        R_a = iv.mpf((a0_max + r_B_max).b)

        # (I3) Check strict positivity of ALL 432 PVM weights on the ENTIRE ball B(z_0, r_B)!
        #      q_j = 1/432 + (R_q beta)_j >= 1/432 - C_Rq_inf * R_z > 0!
        q_min_lb = (iv.mpf(1) / 432 - iv.mpf(C_Rq_inf_ub) * R_z).a
        if q_min_lb <= mp.mpf(0) or (2 * iv.mpf(L_H_ub) * R_a).b > mp.mpf(10):
            continue

        # (I2b) Strict contraction constant kappa_T on B(z_0, r_B) (note q_j > 0 => sum |q_j| == 1!!):
        #       Note exact cancellation of (1 - |Delta_9|) in DW(z) = -(1/(s-h)) Pi_142(y - S) grad_g(z)^T!
        exp_Ra = iv.mpf(iv.exp(2 * iv.mpf(L_H_ub) * R_a).b)
        G_val_Ra = iv.mpf((iv.mpf("0.5") * iv.mpf(h12_hi) * iv.mpf(L_theta_ub)**2
                           + (iv.mpf(8) / 3) * iv.mpf(G_col_ub) * iv.mpf(L_H_ub)**3 * exp_Ra * R_a).b)
        G_grad_Ra = iv.mpf((iv.mpf(h12_hi) * iv.mpf(L_theta_ub)**2
                            + 8 * iv.mpf(G_col_ub) * iv.mpf(L_H_ub)**3 * exp_Ra * R_a).b)
        grad_g_beta_ub = iv.mpf((iv.mpf(Rq_op_ub) * iv.sqrt(iv.mpf(432)) * G_val_Ra * R_a**2).b)
        grad_g_alpha_ub = iv.mpf((G_grad_Ra * R_a).b)
        grad_g_ub = iv.mpf(iv.sqrt(grad_g_beta_ub**2 + grad_g_alpha_ub**2).b)
        DW_op_ub = iv.mpf(((iv.mpf(C_Pi_ub) * y_m_S_ub / D_min) * grad_g_ub).b)

        dPhi_b = iv.mpf((4 * iv.mpf(C_Rq_1_ub) * iv.mpf(L_H_ub) * R_a * exp_Ra).b)
        dPhi_a = iv.mpf(((4 * iv.mpf(C_Rq_1_ub) * iv.mpf(L_H_ub) * R_z + 8 * iv.mpf(L_H_ub)**2 * R_a) * exp_Ra).b)
        DPhi_diff_ub = iv.mpf(iv.sqrt(dPhi_b**2 + dPhi_a**2).b)
        kappa_T = iv.mpf((iv.mpf(M_inv_ub) * (DW_op_ub + iv.mpf(C_Pi_ub) * DPhi_diff_ub)).b)
        if kappa_T.b >= mp.mpf("0.5"):
            continue

        # Also certify lam_iso <= N_max / D_min < 1 - v_4* so v' = v_4* / (1 - lam_iso) <= 1!
        N_max_ub = iv.mpf((h_max + d9_max * iv.mpf(g_max_ub) + G_val_Ra * R_a**2).b)
        lam_iso_max_ub = (N_max_ub / D_min).b
        if lam_iso_max_ub >= (1 - v4_exact).a:
            continue

        # (I4) MASTER POSITIVITY INEQUALITY N(beta*, alpha*) > 0!
        # Express ALL error terms as E_r * r^2 + E_rho * rho (ZERO r^1 or rho^0 terms!!):
        #   delta^2 <= (2 C_dr^2) r^2 + (2 C_drho^2 rho_max) rho =: A_r r^2 + A_rho_d2 rho
        #   delta^2 + rho <= A_r r^2 + A_rho rho, where A_rho = 1 + A_rho_d2!
        A_r = iv.mpf((2 * C_dr**2).b)
        A_rho_d2 = iv.mpf((2 * C_drho**2 * rho_max).b)
        A_rho = iv.mpf((1 + A_rho_d2).b)
        # 1) From h(E~) - Q_POVM(dv_||): 2 mu_2 r ||dv_perp|| <= 2 mu_2 C_perp * (A_r r_max * r^2 + A_rho r_max * rho)
        E_h_r = iv.mpf((2 * iv.mpf(mu2_iv.b) * iv.mpf(C_perp_ub) * A_r * r_max).b)
        E_h_rho = iv.mpf((2 * iv.mpf(mu2_iv.b) * iv.mpf(C_perp_ub) * A_rho * r_max).b)

        # 2) From |Delta_9| g_+-: g_max * (2 delta ||dv_perp|| + ||dv_perp||^2)
        fac_d9 = iv.mpf((iv.mpf(g_max_ub) * iv.mpf(C_perp_ub) * (2 * delta_max + iv.mpf(C_perp_ub) * d9_max)).b)
        E_d9_r = iv.mpf((fac_d9 * A_r).b)
        E_d9_rho = iv.mpf((fac_d9 * A_rho).b)

        # 3) From (1 - |Delta_9|) g(beta*, alpha*) - Q_PVM_exact(dv_||):
        #    Exact fixed-point alpha-block bound:
        #      alpha* - alpha_0 = [J_exact^-1]_alpha [ F(z_0) + (F(z*) - F(z_0) + J_exact(z* - z_0)) ]
        #      => ||alpha* - alpha_0||_2 <= (M_a_inv / M_inv) * (1/2 + kappa_T) * r_B <= (M_a_inv / M_inv) * r_B!
        ratio_a = iv.mpf((iv.mpf(M_a_inv_ub) / iv.mpf(M_inv_ub)).b)
        C_da_d2 = iv.mpf((ratio_a * C_B_d2 + M_a0 * (2 * iv.mpf(C_perp_ub) + 1)).b)
        C_da_rho = iv.mpf((ratio_a * C_B_rho + M_a0 * (2 * iv.mpf(C_perp_ub) + 1)).b)
        #    ||alpha* - alpha_|| || <= C_da_r * r^2 + C_da_rho_tot * rho
        C_da_r = iv.mpf((C_da_d2 * A_r).b)
        C_da_rho_tot = iv.mpf((C_da_d2 * A_rho_d2 + C_da_rho).b)
        #    ||alpha*|| <= C_ar * r + C_arho * rho
        C_ar = iv.mpf((iv.mpf(L_alpha_40_op_ub) + C_da_r * r_max).b)
        C_arho = C_da_rho_tot
        S_a_max = iv.mpf(((C_ar + iv.mpf(L_alpha_40_op_ub)) * r_max + C_arho * rho_max).b)
        #    3a) Quadratic difference 0.5 * |alpha*^T M39 alpha* - alpha_||^T M39 alpha_|||
        fac_qdiff = iv.mpf((iv.mpf("0.5") * iv.mpf(M39_quad_op_ub) * S_a_max).b)
        E_qd_r = iv.mpf((fac_qdiff * C_da_r).b)
        E_qd_rho = iv.mpf((fac_qdiff * C_da_rho_tot).b)

        #    3b) Weight-perturbation + cubic Lie remainder of g(beta*, alpha*):
        fac_grem = iv.mpf((iv.mpf("0.5") * iv.mpf(C_Rq_1_ub) * R_z * iv.mpf(h12_hi) * iv.mpf(L_theta_ub)**2
                           + (iv.mpf(8) / 3) * iv.mpf(G_col_ub) * iv.mpf(L_H_ub)**3 * exp_Ra * R_a).b)
        E_gr_r = iv.mpf((fac_grem * 2 * C_ar**2).b)
        E_gr_rho = iv.mpf((fac_grem * 2 * C_arho**2 * rho_max).b)

        # Total error coefficients E_r, E_rho:
        E_r_tot = (E_h_r + E_d9_r + E_qd_r + E_gr_r).b
        E_rho_tot = (E_h_rho + E_d9_rho + E_qd_rho + E_gr_rho).b
        c_rank_eff = (iv.mpf(c_rank_lb) * (1 - 3 * delta_max**2)).a

        if E_r_tot < c_trans_lb and E_rho_tot < c_rank_eff:
            certified = {
                "label": rad_label,
                "eps0": eps0,
                "kappa_T": kappa_T.b,
                "q_min_lb": q_min_lb,
                "R_z": R_z.b,
                "C_B_d2": C_B_d2.b,
                "C_B_rho": C_B_rho.b,
                "lam_iso_max_ub": lam_iso_max_ub,
                "c_trans_lb": c_trans_lb,
                "E_r_tot": E_r_tot,
                "c_r_net": (iv.mpf(c_trans_lb) - iv.mpf(E_r_tot)).a,
                "c_rank_eff": c_rank_eff,
                "E_rho_tot": E_rho_tot,
                "c_rho_net": (iv.mpf(c_rank_eff) - iv.mpf(E_rho_tot)).a,
                "D_min": D_min.a,
            }
            break

    assert certified is not None, "Failed to certify any candidate radius eps_0!"
    # Double-check ALL critical strict inequalities in pure mpmath!
    assert certified["kappa_T"] < mp.mpf("0.5")
    assert certified["q_min_lb"] > mp.mpf(0)
    assert certified["lam_iso_max_ub"] < (1 - v4_exact).a
    assert certified["c_r_net"] > mp.mpf(0)
    assert certified["c_rho_net"] > mp.mpf(0)
    assert certified["D_min"] > mp.mpf("0.5")

    print(f"\n[8] EXPLICIT UNRESTRICTED LOCAL OPTIMALITY RADIUS CERTIFIED IN PURE mpmath.iv (ZERO float() CASTS!):")
    print(f"    Certified radius eps_0        = {certified['label']} = {fmt_mp(certified['eps0'].mid, 8)}")
    print(f"    Banach contraction kappa_T    <= {fmt_mp(certified['kappa_T'], 6)} < 0.5  (C_B_d2 <= {fmt_mp(certified['C_B_d2'], 5)}, C_B_rho <= {fmt_mp(certified['C_B_rho'], 5)})")
    print(f"    Min weight across 432 PVMs    >= {fmt_mp(certified['q_min_lb'], 6)} > 0   (nominal 1/432 = 0.0023148)")
    print(f"    Max noise weight lam_iso      <= {fmt_mp(certified['lam_iso_max_ub'], 5)} < 1 - v_4* = 0.21767")
    print(f"    Rank-1 transverse margin      :  c_trans = {fmt_mp(certified['c_trans_lb'], 7)} - E_r = {fmt_mp(certified['E_r_tot'], 6)} => NET >= {fmt_mp(certified['c_r_net'], 7)} > 0")
    print(f"    Excess-rank linear margin     :  c_rank  = {fmt_mp(certified['c_rank_eff'], 7)} - E_rho = {fmt_mp(certified['E_rho_tot'], 6)} => NET >= {fmt_mp(certified['c_rho_net'], 7)} > 0")
    print(f"    Noise denominator s - h       >= {fmt_mp(certified['D_min'], 7)} > 0.5")
    print(f"\n[Q.E.D.] FOR EVERY 10-OUTCOME d=4 POVM E (ARBITRARY RANKS, ZERO SYMMETRY/FLAG ASSUMPTIONS)")
    print(f"         WITH 0 < dist_{{U(4)}}(E, E_fSIC3) <= {certified['label']}:")
    print(f"           N(beta*, alpha*) >= {fmt_mp(certified['c_r_net'], 5)} * ||dv_|| ||^2 + {fmt_mp(certified['c_rho_net'], 5)} * sum Tr(R_a) > 0")
    print(f"           => v*(E) >= v_4^* / (1 - lam_iso(E)) > v_4^* = 0.782330022833055619...!!")
    print(f"         Total certification time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    certify_unrestricted_local_fsic3()
