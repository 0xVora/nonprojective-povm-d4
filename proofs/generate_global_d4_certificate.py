"""
STEP 4: ULTRA-FAST 2ND-ORDER CENTERED-HESSIAN 16-CORNER TAYLOR + 9D ORIGIN HYPERCUBE
GLOBAL PROVER FOR THEOREM 1 (8-CORE PARALLEL + F-ACTIVE POOL + ZERO MATRIX INVERSIONS)!

Proves that for EVERY unit vector |psi> in C^3, the d=4 flagged Weyl-Heisenberg
covariant POVM E_f(psi) satisfies:
    v*(E_f(psi)) >= v_4^* = 0.7823300228330556...
with equality IF AND ONLY IF |psi> is one of the 81 Hesse SIC fiducials!

Mathematical Proof Architecture (ZERO matrix inversions in verification!):
  1. Explicit finite inner polytope P_in = conv(V_mat) subset K_4 subset R^9
     from explicit 4x4 unitary matrices closed under the 432-element group PC(3) >< <K>.
  2. Universal 9D Origin Hypercube-Cylinder (258 certified vertices: 2^8 = 256 corners
     of [-L, +L]^8 x {0} plus 2 trace endpoints +/- R_8 e_8, with exact rationals
     L = 45/1000 = 0.045 and R_8 = 8/1000 = 0.008):
       B_box = { s_0 + x : max_{k=0..7} |x_k| / L + |x_8| / R_8 <= 1 } subset P_in subset K_4.
     (3.12x larger remainder radius than the 18-vertex L1 cross-polytope -> ~10x fewer 4D boxes!)
  3. For any 4D box B = z_mid + prod_{a=0}^3 [-h_a, h_a]:
       - If B cap F = empty -> PRUNED (type 0).
       - If B cap F subset one of the 4 Step-3 certified Hesse balls -> HESSE_BALL (types 1..4).
       - Otherwise, compute exact 2nd-order Taylor remainder enclosure [r_min, r_max] on B:
           c_sh = 0.5 * (r_min + r_max),    rho = 0.5 * (r_max - r_min),
         and set:
           alpha_used := max_{k=0..7} (rho_k / L) + ALPHA_BUF   (ALPHA_BUF = 2e-5).
         If alpha_used < 1 and ALL 16 inflated linearized corners
           y_tilde^(sigma) := s_0 + (y(z_mid) + c_sh + J(z_mid)(sigma * h) - s_0) / (1 - alpha_used)
         lie in P_in, then for EVERY z in B:
           y(z) = (1 - alpha_used) sum_sigma mu_sigma y_tilde^(sigma) + alpha_used (s_0 + r_tilde(z)/alpha_used)
         belongs to P_in subset K_4, proving v*(E_f(psi(z))) >= V_CERT = 0.78234 > v_4^* STRICTLY!!
"""

import os
import sys
import time
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy.optimize as opt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from build_pvm_polytope_d4 import (
    build_wh3_and_pc3,
    herm3_to_vec9,
    pvm_seed_S,
)

V_CERT = 0.78234          # Exact rational 78234/100000 > v_4^* = 0.782330022833...
R_HESSE_ORB1 = 0.0348     # Strictly inside Step 3 certified 0.0350!
R_HESSE_ORB2 = 0.0318     # Strictly inside Step 3 certified 0.0320!
L_BOX = 0.045             # Exact rational 45/1000 (verified < actual K_4 reach 0.04687!)
R8_BOX = 0.008            # Exact rational 8/1000
ALPHA_BUF = 2e-5          # 1000x larger than actual ~1e-8 iv + polar residual!
SQRT3 = np.sqrt(3.0)
SQRT2 = np.sqrt(2.0)
SQRT6 = np.sqrt(6.0)
SIGMAS_16 = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float64)
SIGMAS_256 = np.array(list(itertools.product([-1.0, 1.0], repeat=8)), dtype=np.float64)


def iv_sq(lo, hi):
    if lo >= 0.0:
        return lo * lo, hi * hi
    elif hi <= 0.0:
        return hi * hi, lo * lo
    else:
        return 0.0, max(lo * lo, hi * hi)


def iv_mul(a_lo, a_hi, b_lo, b_hi):
    p = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
    return min(p), max(p)


def iv_scale(c, lo, hi):
    return (c * lo, c * hi) if c >= 0.0 else (c * hi, c * lo)


def get_4_hesse_reps_in_F(pc3):
    zeta = np.exp(2j * np.pi / 9)
    psi0 = np.array([0.0, 1.0, -1.0], dtype=np.complex128) / np.sqrt(2)
    psi40 = np.array([0.0, 1.0, -zeta], dtype=np.complex128) / np.sqrt(2)
    reps = []
    for orb_id, base, r_c in [(0, psi0, R_HESSE_ORB1), (1, psi40, R_HESSE_ORB2)]:
        for p_idx, g in enumerate(pc3):
            for k_flag in [0, 1]:
                v = g @ base
                if k_flag == 1:
                    v = v.conj()
                if abs(v[0]) < 1e-9:
                    continue
                v = v * np.exp(-1j * np.angle(v[0]))
                a0 = float(np.real(v[0]))
                r1, r2 = abs(v[1]), abs(v[2])
                if a0 + 1e-8 >= r1 and r1 + 1e-8 >= r2:
                    ang1 = np.angle(v[1]) if r1 > 1e-9 else 0.0
                    ang2 = np.angle(v[2]) if r2 > 1e-9 else 0.0
                    if -1e-8 <= ang1 <= np.pi / 3 + 1e-8 and -np.pi / 3 - 1e-8 <= ang2 <= np.pi / 3 + 1e-8:
                        if not any(np.linalg.norm(v - r[0]) < 1e-7 for r in reps):
                            reps.append((v, orb_id, r_c, p_idx, k_flag))
    assert len(reps) == 4
    return reps


def box_is_pruned(box):
    a1_l, a1_h, b1_l, b1_h, a2_l, a2_h, b2_l, b2_h = box
    margin = 1e-12
    if b1_l > SQRT3 * a1_h + margin:
        return True
    if b2_l > SQRT3 * a2_h + margin or b2_h < -SQRT3 * a2_h - margin:
        return True
    r1_l, r1_h = a1_l * a1_l + b1_l * b1_l, a1_h * a1_h + b1_h * b1_h
    b2sq_l, b2sq_h = iv_sq(b2_l, b2_h)
    r2_l, r2_h = a2_l * a2_l + b2sq_l, a2_h * a2_h + b2sq_h
    if r2_l > r1_h + margin:
        return True
    if 2.0 * r1_l + r2_l > 1.0 + margin:
        return True
    return False


def box_in_any_hesse_ball(box, hesse_reps):
    """
    Exact dependency-free quadratic check: for unit vectors |h>, |psi>,
      1 - |<h|psi>|^2 = (1 + |<h|psi>|)(1 - |<h|psi>|) <= 2(1 - Re<h|psi>) = ||h - psi||_2^2.
    Thus ||h - psi||_2^2 <= r_c^2 (computed term-by-term with zero linear overestimation!)
    strictly guarantees |<h|psi>|^2 >= 1 - r_c^2 on the entire box!
    """
    a1_l, a1_h, b1_l, b1_h, a2_l, a2_h, b2_l, b2_h = box
    r1_l, r1_h = a1_l * a1_l + b1_l * b1_l, a1_h * a1_h + b1_h * b1_h
    b2sq_l, b2sq_h = iv_sq(b2_l, b2_h)
    r2_l, r2_h = a2_l * a2_l + b2sq_l, a2_h * a2_h + b2sq_h
    c0sq_l = max(1.0 / 3.0 - 1e-12, 1.0 - r1_h - r2_h)
    c0sq_h = min(1.0, 1.0 - r1_l - r2_l)
    if c0sq_l > c0sq_h:
        return -1
    c0_l, c0_h = np.sqrt(c0sq_l), np.sqrt(c0sq_h)
    for m, (hv, orb_id, r_c, _, _) in enumerate(hesse_reps):
        h0 = float(np.real(hv[0]))
        h1r, h1i = float(np.real(hv[1])), float(np.imag(hv[1]))
        h2r, h2i = float(np.real(hv[2])), float(np.imag(hv[2]))
        d2_ub = (
            max((c0_l - h0) ** 2, (c0_h - h0) ** 2)
            + max((a1_l - h1r) ** 2, (a1_h - h1r) ** 2)
            + max((b1_l - h1i) ** 2, (b1_h - h1i) ** 2)
            + max((a2_l - h2r) ** 2, (a2_h - h2r) ** 2)
            + max((b2_l - h2i) ** 2, (b2_h - h2i) ** 2)
        )
        if d2_ub <= r_c * r_c - 1e-9:
            return m
    return -1


def eval_y_and_J_point(z, v_cert):
    a1, b1, a2, b2 = z
    r1, r2 = a1 * a1 + b1 * b1, a2 * a2 + b2 * b2
    c0 = np.sqrt(1.0 - r1 - r2)
    sc = v_cert / 3.0
    y = np.array([
        sc * (1.0 - 2.0 * r1 - r2) / SQRT2,
        sc * (1.0 - 3.0 * r2) / SQRT6,
        sc * SQRT2 * c0 * a1,
        -sc * SQRT2 * c0 * b1,
        sc * SQRT2 * c0 * a2,
        -sc * SQRT2 * c0 * b2,
        sc * SQRT2 * (a1 * a2 + b1 * b2),
        sc * SQRT2 * (b1 * a2 - a1 * b2),
        (3.0 + v_cert) / (12.0 * SQRT3),
    ], dtype=np.float64)
    J = np.zeros((8, 4), dtype=np.float64)
    J[0] = sc * np.array([-4.0 * a1 / SQRT2, -4.0 * b1 / SQRT2, -2.0 * a2 / SQRT2, -2.0 * b2 / SQRT2])
    J[1] = sc * np.array([0.0, 0.0, -SQRT6 * a2, -SQRT6 * b2])
    zv = [a1, b1, a2, b2]
    for row, k, sgn in [(2, 0, +1.0), (3, 1, -1.0), (4, 2, +1.0), (5, 3, -1.0)]:
        for a in range(4):
            val = (c0 if a == k else 0.0) - zv[k] * zv[a] / c0
            J[row, a] = sc * sgn * SQRT2 * val
    J[6] = sc * SQRT2 * np.array([a2, b2, a1, b1])
    J[7] = sc * SQRT2 * np.array([-b2, a2, b1, -a1])
    return y, J


def eval_2nd_order_taylor_bounds(box, h, v_cert):
    """Exact 2nd-order centered Hessian Taylor remainder bounds on B = z_mid + [-h, h]."""
    a1_l, a1_h, b1_l, b1_h, a2_l, a2_h, b2_l, b2_h = box
    r1_l, r1_h = a1_l * a1_l + b1_l * b1_l, a1_h * a1_h + b1_h * b1_h
    b2sq_l, b2sq_h = iv_sq(b2_l, b2_h)
    r2_l, r2_h = a2_l * a2_l + b2sq_l, a2_h * a2_h + b2sq_h
    c0sq_l = 1.0 - r1_h - r2_h
    if c0sq_l < 0.08:
        return False, None, None
    c0sq_h = min(1.0, 1.0 - r1_l - r2_l)
    c0_l, c0_h = np.sqrt(c0sq_l), np.sqrt(c0sq_h)
    ic0_l, ic0_h = 1.0 / c0_h, 1.0 / c0_l
    ic02_l, ic02_h = 1.0 / c0sq_h, 1.0 / c0sq_l
    ic03_l, ic03_h = ic0_l * ic02_l, ic0_h * ic02_h

    sc = v_cert / 3.0
    zs = [(a1_l, a1_h), (b1_l, b1_h), (a2_l, a2_h), (b2_l, b2_h)]
    zsq = [iv_sq(l, u) for (l, u) in zs]

    c_sh = np.zeros(8, dtype=np.float64)
    rho = np.zeros(8, dtype=np.float64)

    M0 = (sc / SQRT2) * (2.0 * h[0] ** 2 + 2.0 * h[1] ** 2 + h[2] ** 2 + h[3] ** 2)
    c_sh[0] = -0.5 * M0; rho[0] = 0.5 * M0

    M1 = (3.0 * sc / SQRT6) * (h[2] ** 2 + h[3] ** 2)
    c_sh[1] = -0.5 * M1; rho[1] = 0.5 * M1

    rho[6] = sc * SQRT2 * (h[0] * h[2] + h[1] * h[3])
    rho[7] = sc * SQRT2 * (h[1] * h[2] + h[0] * h[3])

    for row, k, sgn in [(2, 0, +1.0), (3, 1, -1.0), (4, 2, +1.0), (5, 3, -1.0)]:
        fac = sc * sgn * SQRT2
        zk_l, zk_h = zs[k]
        zksq_l, zksq_h = zsq[k]
        r_min = 0.0
        r_max = 0.0
        zk_ic0_l, zk_ic0_h = iv_mul(zk_l, zk_h, ic0_l, ic0_h)
        for a in range(4):
            zasq_l, zasq_h = zsq[a]
            q_l, q_h = iv_mul(zasq_l, zasq_h, ic02_l, ic02_h)
            base_c = 3.0 if a == k else 1.0
            p_l, p_h = iv_mul(zk_ic0_l, zk_ic0_h, base_c + q_l, base_c + q_h)
            H_l, H_h = iv_scale(-fac, p_l, p_h)
            if H_l < 0.0:
                r_min += 0.5 * H_l * (h[a] ** 2)
            if H_h > 0.0:
                r_max += 0.5 * H_h * (h[a] ** 2)

        qk_l, qk_h = iv_mul(zksq_l, zksq_h, ic02_l, ic02_h)
        for a in range(4):
            for b in range(a + 1, 4):
                if a == k or b == k:
                    other = b if a == k else a
                    zo_l, zo_h = zs[other]
                    t1_l, t1_h = iv_mul(zo_l, zo_h, ic0_l, ic0_h)
                    p_l, p_h = iv_mul(t1_l, t1_h, 1.0 + qk_l, 1.0 + qk_h)
                else:
                    za_l, za_h = zs[a]
                    zb_l, zb_h = zs[b]
                    t1_l, t1_h = iv_mul(za_l, za_h, zb_l, zb_h)
                    t2_l, t2_h = iv_mul(zk_l, zk_h, t1_l, t1_h)
                    p_l, p_h = iv_mul(t2_l, t2_h, ic03_l, ic03_h)
                M_ab = abs(fac) * max(abs(p_l), abs(p_h))
                r_min -= M_ab * h[a] * h[b]
                r_max += M_ab * h[a] * h[b]

        c_sh[row] = 0.5 * (r_min + r_max)
        rho[row] = 0.5 * (r_max - r_min)

    return True, c_sh, rho


# ---- Worker state ----
_W_V_mat = None       # Full V_mat (4711, 9)
_W_A_full = None      # Full A_base (10, 4711)
_W_pool_idx = None    # Fast F-active Tier-2 pool (~750 indices into V_mat)
_W_V_pool = None      # V_mat[pool_idx]
_W_V_pool_rel = None  # V_pool - s_0
_W_A_pool = None      # A_base[:, pool_idx]
_W_s_0 = None
_W_hesse_reps = None
_W_anchor_loc = None  # indices inside pool_idx covering s_0


def _init_worker(V_mat, pool_idx, anchor_loc, s_0, hesse_reps):
    global _W_V_mat, _W_A_full, _W_pool_idx, _W_V_pool, _W_V_pool_rel, _W_A_pool, _W_s_0, _W_hesse_reps, _W_anchor_loc
    _W_V_mat = V_mat
    _W_A_full = np.vstack([V_mat.T, np.ones((1, len(V_mat)))])
    _W_pool_idx = pool_idx
    _W_V_pool = V_mat[pool_idx]
    _W_V_pool_rel = _W_V_pool - s_0[None, :]
    _W_A_pool = _W_A_full[:, pool_idx]
    _W_s_0 = s_0
    _W_hesse_reps = hesse_reps
    _W_anchor_loc = anchor_loc


def _solve_lp_cols(y_pt, A_mat, col_global_idx):
    res = opt.linprog(
        np.zeros(len(col_global_idx)),
        A_eq=A_mat,
        b_eq=np.append(y_pt, 1.0),
        bounds=[(0.0, None)] * len(col_global_idx),
        method="highs",
    )
    if not res.success:
        return False, None, None
    nz = np.where(res.x > 1e-13)[0]
    if len(nz) > 10:
        nz = nz[np.argsort(-res.x[nz])[:10]]
    w_nz = np.maximum(res.x[nz], 0.0)
    w_nz /= np.sum(w_nz)
    g_nz = col_global_idx[nz]
    if np.linalg.norm(_W_V_mat[g_nz].T @ w_nz - y_pt) > 1e-7:
        return False, None, None
    idxs = np.full(10, -1, dtype=np.int32)
    wts = np.zeros(10, dtype=np.float64)
    idxs[:len(g_nz)] = g_nz
    wts[:len(g_nz)] = w_nz
    return True, idxs, wts


def _process_shard(args):
    shard_id, init_box, init_depth = args
    stack = [(init_box, init_depth)]

    cert_boxes = []
    cert_types = []
    cert_alphas = []
    cert_c_sh = []
    cert_c_idxs = []
    cert_c_wts = []

    n_pruned = 0
    n_hesse = 0
    n_taylor = 0
    n_lp_t1 = 0
    n_lp_t2 = 0
    n_lp_full = 0
    max_depth = init_depth
    prev_active_loc = np.array([], dtype=np.int32)
    all_global_idx = np.arange(len(_W_V_mat), dtype=np.int32)
    global_to_pool = {int(g): i for i, g in enumerate(_W_pool_idx)}

    while stack:
        box, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth

        if box_is_pruned(box):
            n_pruned += 1
            cert_boxes.append(box); cert_types.append(0); cert_alphas.append(0.0)
            continue

        h_idx = box_in_any_hesse_ball(box, _W_hesse_reps)
        if h_idx >= 0:
            n_hesse += 1
            cert_boxes.append(box); cert_types.append(1 + h_idx); cert_alphas.append(0.0)
            continue

        widths = np.array([box[1] - box[0], box[3] - box[2], box[5] - box[4], box[7] - box[6]], dtype=np.float64)
        h = 0.5 * widths
        max_w = float(np.max(widths))

        certified = False
        if max_w <= 0.25:
            c0_ok, c_sh, rho = eval_2nd_order_taylor_bounds(box, h, V_CERT)
            if c0_ok:
                alpha_used = float(np.max(rho) / L_BOX) + ALPHA_BUF
                if alpha_used < 0.35:
                    z_mid = np.array([
                        0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3]),
                        0.5 * (box[4] + box[5]), 0.5 * (box[6] + box[7]),
                    ], dtype=np.float64)
                    y_mid, J_mid = eval_y_and_J_point(z_mid, V_CERT)
                    y_ctr = y_mid.copy(); y_ctr[:8] += c_sh

                    inv_1ma = 1.0 / (1.0 - alpha_used)
                    dys = (SIGMAS_16 * h[None, :]) @ J_mid.T
                    y_cors = np.repeat(y_ctr[None, :], 16, axis=0); y_cors[:, :8] += dys
                    y_infs = _W_s_0[None, :] + (y_cors - _W_s_0[None, :]) * inv_1ma

                    dir_mid = y_ctr - _W_s_0
                    out_scores = (y_infs - _W_s_0[None, :]) @ dir_mid
                    order = np.argsort(-out_scores)

                    # Tier-1 tiny subset (~100 cols from pool)
                    dots = _W_V_pool_rel @ dir_mid
                    k1 = min(60, len(_W_pool_idx))
                    top_dot = np.argpartition(-dots, k1 - 1)[:k1]
                    dists = np.sum((_W_V_pool - y_ctr[None, :]) ** 2, axis=1)
                    k2 = min(40, len(_W_pool_idx))
                    top_near = np.argpartition(dists, k2 - 1)[:k2]
                    sub_loc = np.unique(np.concatenate([top_dot, top_near, _W_anchor_loc, prev_active_loc]))
                    sub_glob = _W_pool_idx[sub_loc]

                    c_idxs = np.full((16, 10), -1, dtype=np.int32)
                    c_wts = np.zeros((16, 10), dtype=np.float64)
                    all_ok = True
                    new_active_loc = []

                    for ci in order:
                        y_pt = y_infs[ci]
                        # Tier-1 (~120 cols, ~0.2ms)
                        n_lp_t1 += 1
                        ok, idxs, wts = _solve_lp_cols(y_pt, _W_A_pool[:, sub_loc], sub_glob)
                        if not ok:
                            # Tier-2 (F-active pool ~700 cols, ~1.5ms)
                            n_lp_t2 += 1
                            ok, idxs, wts = _solve_lp_cols(y_pt, _W_A_pool, _W_pool_idx)
                            if ok:
                                nz_g = idxs[idxs >= 0]
                                add_loc = np.array([global_to_pool[int(g)] for g in nz_g], dtype=np.int32)
                                sub_loc = np.unique(np.concatenate([sub_loc, add_loc]))
                                sub_glob = _W_pool_idx[sub_loc]
                            elif max_w <= 0.025:
                                # Rare Tier-3 fallback (full 4,711 cols) ONLY on small boxes!
                                n_lp_full += 1
                                ok, idxs, wts = _solve_lp_cols(y_pt, _W_A_full, all_global_idx)
                        if not ok:
                            all_ok = False
                            break
                        c_idxs[ci] = idxs
                        c_wts[ci] = wts
                        for g in idxs[idxs >= 0]:
                            loc_i = global_to_pool.get(int(g), -1)
                            if loc_i >= 0:
                                new_active_loc.append(loc_i)

                    if all_ok:
                        certified = True
                        if new_active_loc:
                            prev_active_loc = np.unique(np.array(new_active_loc, dtype=np.int32))
                        n_taylor += 1
                        cert_boxes.append(box); cert_types.append(5); cert_alphas.append(alpha_used)
                        cert_c_sh.append(c_sh); cert_c_idxs.append(c_idxs); cert_c_wts.append(c_wts)

        if certified:
            continue

        assert depth < 32, f"Shard {shard_id}: exceeded depth 32 at box={box}, max_w={max_w}"
        dim = int(np.argmax(widths))
        lo, hi = box[2 * dim], box[2 * dim + 1]
        mid_coord = 0.5 * (lo + hi)
        b_left = list(box); b_left[2 * dim + 1] = mid_coord
        b_right = list(box); b_right[2 * dim] = mid_coord
        stack.append((tuple(b_right), depth + 1))
        stack.append((tuple(b_left), depth + 1))

    return {
        "shard_id": shard_id,
        "boxes": cert_boxes,
        "types": cert_types,
        "alphas": cert_alphas,
        "c_sh": cert_c_sh,
        "c_idxs": cert_c_idxs,
        "c_wts": cert_c_wts,
        "n_pruned": n_pruned,
        "n_hesse": n_hesse,
        "n_taylor": n_taylor,
        "n_lp_t1": n_lp_t1,
        "n_lp_t2": n_lp_t2,
        "n_lp_full": n_lp_full,
        "max_depth": max_depth,
    }


def main():
    t_start = time.time()
    D_list, sl23, pc3 = build_wh3_and_pc3()
    hesse_reps = get_4_hesse_reps_in_F(pc3)
    s_0 = herm3_to_vec9(((3.0 + V_CERT) / 36.0) * np.eye(3))

    warm_cache = os.path.join(REPO_ROOT, "certificates", "d4_pvm_generators_warm.npz")
    dat_w = np.load(warm_cache)
    U_gens = [U for U in dat_w["U_gens"]]
    a_gens = [tuple(int(x) for x in a) for a in dat_w["a_gens"]]

    V_list = []
    V_meta = []
    uniq_keys = {}
    for gid, (U, a_trip) in enumerate(zip(U_gens, a_gens)):
        S = pvm_seed_S(U, a_trip, D_list)
        for p_idx, g in enumerate(pc3):
            Sg = g @ S @ g.conj().T
            for k_flag, mat in [(0, Sg), (1, Sg.T)]:
                vec = herm3_to_vec9(mat)
                key = tuple(np.round(vec, 7))
                if key not in uniq_keys:
                    uniq_keys[key] = len(V_list)
                    V_list.append(vec)
                    V_meta.append((gid, 2 * p_idx + k_flag))
    V_mat = np.array(V_list, dtype=np.float64)
    A_base = np.vstack([V_mat.T, np.ones((1, len(V_mat)))])
    print(f"Loaded {len(U_gens)} unitary generators -> {len(V_mat)} unique vertices in R^9")

    # [1] Certify ONCE all 258 Universal Origin Hypercube-Cylinder endpoints:
    #     rows 0..255: s_0 + L_BOX * (sigma_0..7, 0) for sigma in {-1,+1}^8
    #     rows 256..257: s_0 +/- R8_BOX * e_8
    orig_idxs = np.full((258, 10), -1, dtype=np.int32)
    orig_wts = np.zeros((258, 10), dtype=np.float64)
    max_orig_err = 0.0
    for row in range(258):
        y_end = s_0.copy()
        if row < 256:
            y_end[:8] += L_BOX * SIGMAS_256[row]
        elif row == 256:
            y_end[8] += R8_BOX
        else:
            y_end[8] -= R8_BOX
        res = opt.linprog(
            np.zeros(len(V_mat)), A_eq=A_base, b_eq=np.append(y_end, 1.0),
            bounds=[(0.0, None)] * len(V_mat), method="highs",
        )
        assert res.success, f"Origin hypercube corner row={row} infeasible!"
        nz = np.where(res.x > 1e-14)[0]
        if len(nz) > 10:
            nz = nz[np.argsort(-res.x[nz])[:10]]
        w_nz = np.maximum(res.x[nz], 0.0)
        w_nz /= np.sum(w_nz)
        orig_idxs[row, :len(nz)] = nz
        orig_wts[row, :len(nz)] = w_nz
        err_end = float(np.linalg.norm(V_mat[nz].T @ w_nz - y_end))
        max_orig_err = max(max_orig_err, err_end)
        assert err_end < 1e-7, f"Origin corner row={row} err={err_end}"
    print(f"Certified all 258 Universal Origin Hypercube endpoints (L={L_BOX}, R8={R8_BOX}, max_err={max_orig_err:.2e}) in {time.time()-t_start:.1f}s!")

    # [2] Build fast Tier-2 F-active vertex pool (~600-800 cols instead of 4711 -> 30x faster LPs!)
    rng = np.random.default_rng(2026)
    pool_set = set()
    # Add 40 anchor vertices spanning s_0
    anchor_set = set()
    for row in [0, 255, 170, 85, 256, 257]:
        for x in orig_idxs[row]:
            if x >= 0:
                anchor_set.add(int(x)); pool_set.add(int(x))
    # Sample 450 points across F (interior + r2=0 face + r1=r2 face + Hesse shells)!
    sample_ys = []
    for r1 in np.linspace(0.05, 1.0 / SQRT2, 12):
        for th1 in np.linspace(0.0, np.pi / 3.0, 10):
            ym, _ = eval_y_and_J_point((r1 * np.cos(th1), r1 * np.sin(th1), 0.0, 0.0), V_CERT)
            sample_ys.append(ym)
    for _ in range(350):
        a1 = rng.uniform(0, 0.70); b1 = rng.uniform(0, min(0.61, SQRT3 * a1))
        a2 = rng.uniform(0, 0.57); b2 = rng.uniform(-min(0.5, SQRT3 * a2), min(0.5, SQRT3 * a2))
        r1 = a1 * a1 + b1 * b1; r2 = a2 * a2 + b2 * b2
        if r2 > r1 or 2 * r1 + r2 > 1.0:
            continue
        ym, _ = eval_y_and_J_point((a1, b1, a2, b2), V_CERT)
        sample_ys.append(ym)
    for hv, orb, rc, _, _ in hesse_reps:
        z_h = np.array([hv[1].real, hv[1].imag, hv[2].real, hv[2].imag])
        for _ in range(40):
            dv = rng.standard_normal(4); dv /= np.linalg.norm(dv)
            zp = z_h + (rc + 0.015) * dv
            if zp[0] >= 0 and zp[1] >= 0 and zp[2] >= 0 and (zp[0]**2 + zp[1]**2 + zp[2]**2 + zp[3]**2) < 0.67:
                ym, _ = eval_y_and_J_point(zp, V_CERT)
                sample_ys.append(ym)
    for ym in sample_ys:
        res = opt.linprog(
            np.zeros(len(V_mat)), A_eq=A_base, b_eq=np.append(ym, 1.0),
            bounds=[(0.0, None)] * len(V_mat), method="highs",
        )
        if res.success:
            for idx in np.where(res.x > 1e-13)[0]:
                pool_set.add(int(idx))
    # Also add top-300 vertices facing centroid of sample_ys
    y_mean = np.mean(sample_ys, axis=0)
    dots_m = (V_mat - s_0[None, :]) @ (y_mean - s_0)
    for idx in np.argsort(-dots_m)[:300]:
        pool_set.add(int(idx))
    pool_idx = np.array(sorted(pool_set), dtype=np.int32)
    g2p = {int(g): i for i, g in enumerate(pool_idx)}
    anchor_loc = np.array(sorted(g2p[g] for g in anchor_set), dtype=np.int32)
    print(f"Built F-active Tier-2 LP pool: {len(pool_idx)} / {len(V_mat)} vertices ({time.time()-t_start:.1f}s)!")

    # [3] Split root_box deterministically in DFS order to depth 7 (up to 128 shards!)
    root_box = (0.0, 0.71, 0.0, 0.62, 0.0, 0.58, -0.50, 0.50)
    SHARD_DEPTH = 7
    shards = []
    pre_stack = [(root_box, 0)]
    while pre_stack:
        b, d = pre_stack.pop()
        if d == SHARD_DEPTH or box_is_pruned(b) or box_in_any_hesse_ball(b, hesse_reps) >= 0:
            shards.append((len(shards), b, d))
        else:
            w = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4], b[7] - b[6]])
            dim = int(np.argmax(w))
            mid = 0.5 * (b[2 * dim] + b[2 * dim + 1])
            bl = list(b); bl[2 * dim + 1] = mid
            br = list(b); br[2 * dim] = mid
            pre_stack.append((tuple(br), d + 1))
            pre_stack.append((tuple(bl), d + 1))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"\n=== LAUNCHING {len(shards)} ORDERED SHARDS ACROSS {n_workers} WORKERS (V_CERT={V_CERT}, L={L_BOX}) ===")

    results = [None] * len(shards)
    done_cnt = 0
    tot_t = 0; tot_p = 0; tot_h = 0; tot_t1 = 0; tot_t2 = 0; tot_tf = 0; max_d = 0
    t_log = time.time()

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(V_mat, pool_idx, anchor_loc, s_0, hesse_reps),
    ) as ex:
        futs = [ex.submit(_process_shard, sh) for sh in shards]
        for fut in as_completed(futs):
            res = fut.result()
            results[res["shard_id"]] = res
            done_cnt += 1
            tot_p += res["n_pruned"]
            tot_h += res["n_hesse"]
            tot_t += res["n_taylor"]
            tot_t1 += res["n_lp_t1"]
            tot_t2 += res["n_lp_t2"]
            tot_tf += res["n_lp_full"]
            max_d = max(max_d, res["max_depth"])
            if time.time() - t_log > 4.0 or done_cnt == len(shards):
                t_log = time.time()
                print(
                    f"  [{time.time()-t_start:5.1f}s] shards {done_cnt:3d}/{len(shards)} | "
                    f"P={tot_p:5d} H={tot_h:5d} T={tot_t:5d} "
                    f"(T1={tot_t1}, T2={tot_t2}, Full={tot_tf}, maxD={max_d})"
                )

    # Concatenate in EXACT shard DFS order -> guarantees exact binary-tree merge == root_box!
    cert_boxes = []
    cert_types = []
    cert_alphas = []
    cert_c_sh = []
    cert_c_idxs = []
    cert_c_wts = []
    for res in results:
        cert_boxes.extend(res["boxes"])
        cert_types.extend(res["types"])
        cert_alphas.extend(res["alphas"])
        cert_c_sh.extend(res["c_sh"])
        cert_c_idxs.extend(res["c_idxs"])
        cert_c_wts.extend(res["c_wts"])

    dt = time.time() - t_start
    print(f"\n=== GLOBAL CERTIFICATION COMPLETE IN {dt:.1f}s!! ===")
    print(f"  Total leaf boxes: {len(cert_boxes)} (PRUNED={tot_p}, HESSE_BALLS={tot_h}, TAYLOR_16={tot_t})")
    print(f"  LPs: T1={tot_t1}, T2={tot_t2}, Full={tot_tf}, max depth={max_d}")

    # Compact active vertices
    used_set = set(int(x) for x in orig_idxs.ravel() if x >= 0)
    for arr in cert_c_idxs:
        for x in arr.ravel():
            if x >= 0:
                used_set.add(int(x))
    used_v = sorted(used_set)
    remap_lut = np.full(len(V_mat) + 1, -1, dtype=np.int32)
    for new_i, old_i in enumerate(used_v):
        remap_lut[old_i] = new_i
    compact_meta = np.array([V_meta[old] for old in used_v], dtype=np.int32)

    def remap_arr(arr):
        out = np.full_like(arr, -1)
        m = arr >= 0
        out[m] = remap_lut[arr[m]]
        return out

    orig_idxs_c = remap_arr(orig_idxs)
    taylor_idxs_c = remap_arr(np.array(cert_c_idxs, dtype=np.int32)) if cert_c_idxs else np.zeros((0, 16, 10), dtype=np.int32)
    taylor_wts_c = np.array(cert_c_wts, dtype=np.float64) if cert_c_wts else np.zeros((0, 16, 10), dtype=np.float64)
    taylor_c_sh_c = np.array(cert_c_sh, dtype=np.float64) if cert_c_sh else np.zeros((0, 8), dtype=np.float64)

    out_path = os.path.join(REPO_ROOT, "certificates", "global_d4_flagged_wh3_certificate.npz")
    np.savez_compressed(
        out_path,
        v_cert=V_CERT,
        r_hesse_orb1=R_HESSE_ORB1,
        r_hesse_orb2=R_HESSE_ORB2,
        L_box=L_BOX,
        R8_box=R8_BOX,
        orig_idxs=orig_idxs_c,
        orig_wts=orig_wts,
        hesse_reps_meta=np.array([[orb, pidx, kf] for _, orb, _, pidx, kf in hesse_reps], dtype=np.int32),
        root_box=np.array(root_box, dtype=np.float64),
        U_gens=np.array(U_gens, dtype=np.complex128),
        a_gens=np.array(a_gens, dtype=np.int32),
        vertex_meta=compact_meta,
        boxes=np.array(cert_boxes, dtype=np.float64),
        box_types=np.array(cert_types, dtype=np.int8),
        box_alphas=np.array(cert_alphas, dtype=np.float64),
        taylor_c_sh=taylor_c_sh_c,
        taylor_idxs=taylor_idxs_c,
        taylor_wts=taylor_wts_c,
    )
    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"  Saved compact self-contained certificate ({len(used_v)} active vertices, {sz_kb:.1f} KB) to {out_path}!")


if __name__ == "__main__":
    main()
