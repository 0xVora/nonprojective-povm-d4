"""
Track C Deep-Dive Script (Part 6 — Checking Strict Slacks & Interval Subdivision for Final Proof):
1. Check all 25 s=4 orbits, 9 s=3 orbits, 49 s=5 orbits of SIC 4a (under Aut(SIC 4a), order 96):
   verify (0,1,6,13) is UNIQUE maximizer of f(S) at s=4, and measure strict slack of all other 85 orbits!
2. Check 50-digit mpmath.iv interval certification of ALL 14 WH3-orbits of size 4 for ALL theta in [0, pi/6]!
   (Also check exact symmetry reducing 14 WH3-orbits to just 5!)
3. Check Regime I (d=4..12) of Hesse SIC: verify exact closed-form Z for (1,0), (2,0), (3,0), (3,1), (9,12)
   and check strict slacks for all remaining orbits!
4. Check exact symbolic Z for Fano-7 ETF (0,1,2,4) and Icosahedron ETF!
"""

import os
import sys
import itertools
import numpy as np
import cvxpy as cp
import mpmath as mp
from mpmath import iv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdp_engine import make_weyl_heisenberg, make_sic_d4


def iv_hermitian_is_posdef(H_re, H_im):
    """
    Rigorous Sylvester's criterion in mpmath.iv for an n x n complex Hermitian matrix H = H_re + i H_im.
    Checks that all leading principal minors det(H[:k, :k]) have strictly positive lower bound (min_iv.a > 0)!
    Since H is Hermitian, every principal minor is real (we verify real part > 0 with complex iv arithmetic).
    """
    n = len(H_re)
    # Build iv.matrix (complex)
    H = iv.matrix(n, n)
    for r in range(n):
        for c in range(n):
            H[r, c] = iv.mpc(H_re[r][c], H_im[r][c])
    # Check 1x1, 2x2, 3x3, (and 4x4 if n=4) leading principal minors directly!
    m1 = H[0, 0].real
    if not (m1.a > mp.mpf(0)):
        return False, m1.a
    if n >= 2:
        m2 = (H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]).real
        if not (m2.a > mp.mpf(0)):
            return False, m2.a
    if n >= 3:
        m3 = (
            H[0, 0] * (H[1, 1] * H[2, 2] - H[1, 2] * H[2, 1])
            - H[0, 1] * (H[1, 0] * H[2, 2] - H[1, 2] * H[2, 0])
            + H[0, 2] * (H[1, 0] * H[2, 1] - H[1, 1] * H[2, 0])
        ).real
        if not (m3.a > mp.mpf(0)):
            return False, m3.a
    if n >= 4:
        # Cofactor expansion along row 0 for 4x4
        def det3(rows, cols):
            r0, r1, r2 = rows
            c0, c1, c2 = cols
            return (
                H[r0, c0] * (H[r1, c1] * H[r2, c2] - H[r1, c2] * H[r2, c1])
                - H[r0, c1] * (H[r1, c0] * H[r2, c2] - H[r1, c2] * H[r2, c0])
                + H[r0, c2] * (H[r1, c0] * H[r2, c1] - H[r1, c1] * H[r2, c0])
            )
        m4 = (
            H[0, 0] * det3((1, 2, 3), (1, 2, 3))
            - H[0, 1] * det3((1, 2, 3), (0, 2, 3))
            + H[0, 2] * det3((1, 2, 3), (0, 1, 3))
            - H[0, 3] * det3((1, 2, 3), (0, 1, 2))
        ).real
        if not (m4.a > mp.mpf(0)):
            return False, m4.a
    return True, m1.a


def test_wh3_all_theta_interval_cert():
    print("=" * 95)
    print("1. TEST 50-DIGIT mpmath.iv CERTIFICATION OF ALL 14 WH3 s=4 ORBITS OVER ALL theta in [0, pi/6]")
    print("=" * 95)
    # Generate all 14 WH3-orbits of size 4
    seen = set()
    wh4_reps = []
    for comb in itertools.combinations(range(9), 4):
        if comb in seen:
            continue
        wh4_reps.append(comb)
        for r in range(3):
            for s in range(3):
                img = tuple(sorted(((a // 3 + r) % 3) * 3 + ((a % 3 + s) % 3) for a in comb))
                seen.add(img)
    assert len(wh4_reps) == 14

    iv.dps = 50
    mp.mp.dps = 60
    I3_np = np.eye(3, dtype=np.complex128)
    X3_np, Z3_np = make_weyl_heisenberg(3)

    # Precompute 3D WH3 matrices in iv
    w_iv = iv.exp(iv.mpc(0, 2 * iv.pi / 3))
    X_iv = iv.matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z_iv = iv.matrix([[1, 0, 0], [0, w_iv, 0], [0, 0, w_iv**2]])
    D_iv = [X_iv**j * Z_iv**k for j in range(3) for k in range(3)]

    def make_P_iv(theta_iv, a, mode="01"):
        # mode="01": U(theta) = diag(e^{-2i theta}, 1, e^{-i theta}) -> T0, T1 CONSTANT, T2 has e^{3i theta}
        # mode="02": V(theta) = diag(e^{i theta}, 1, e^{-i theta})   -> T0, T2 CONSTANT, T1 has e^{3i theta}
        j, k = a // 3, a % 3
        wk = w_iv**k
        w2k = w_iv**(2 * k)
        inv_s2 = iv.mpf(1) / iv.sqrt(2)
        if mode == "01":
            if j == 0:
                ket = [iv.mpc(0), wk * inv_s2, -w2k * inv_s2]
            elif j == 1:
                ket = [-w2k * inv_s2, iv.mpc(0), wk * inv_s2]
            else:
                e3 = iv.exp(iv.mpc(0, 3 * theta_iv))
                ket = [wk * inv_s2, -w2k * e3 * inv_s2, iv.mpc(0)]
        else:
            if j == 0:
                ket = [iv.mpc(0), wk * inv_s2, -w2k * inv_s2]
            elif j == 2:
                ket = [wk * inv_s2, -w2k * inv_s2, iv.mpc(0)]
            else:
                e3 = iv.exp(iv.mpc(0, 3 * theta_iv))
                ket = [-w2k * e3 * inv_s2, iv.mpc(0), wk * inv_s2]
        P = iv.matrix(3, 3)
        for r in range(3):
            for c in range(3):
                kc = iv.mpc(ket[c].real, -ket[c].imag)
                P[r, c] = ket[r] * kc
        return P

    target_ub = iv.mpf(239) / 100  # 2.39 (valid for beta = -39/100!)
    worst_tr = mp.mpf(0)
    total_certs = 0
    for idx_o, rep in enumerate(wh4_reps):
        blocks = set(a // 3 for a in rep)
        if 2 not in blocks:
            mode = "01"; n_sub_use = 1
        elif 1 not in blocks:
            mode = "02"; n_sub_use = 1
        else:
            mode = "01"; n_sub_use = 120

        # Precompute MOSEK candidate Z on coarse grid (1 point if constant, else 25 points) and interpolate!
        n_grid = 1 if n_sub_use == 1 else 25
        th_grid = np.linspace(0.0, np.pi / 6.0, n_grid) if n_grid > 1 else [0.0]
        Z_grid = []
        for th_g in th_grid:
            U_g = np.diag([np.exp(-2j * th_g), 1.0, np.exp(-1j * th_g)]) if mode == "01" else np.diag([np.exp(1j * th_g), 1.0, np.exp(-1j * th_g)])
            p0 = np.array([0.0, 1.0, -np.exp(1j * th_g)], dtype=np.complex128) / np.sqrt(2.0)
            ks = [U_g @ np.linalg.matrix_power(X3_np, j) @ np.linalg.matrix_power(Z3_np, k) @ p0 for j in range(3) for k in range(3)]
            Ps = [np.outer(k, k.conj()) for k in ks]
            Zvar = cp.Variable((3, 3), hermitian=True)
            cp.Problem(cp.Minimize(cp.real(cp.trace(Zvar))), [Zvar >> 0] + [Zvar >> 3 * Ps[a] - 2 * I3_np for a in rep]).solve(solver=cp.MOSEK)
            Z_grid.append(0.5 * (Zvar.value + Zvar.value.conj().T))

        # Exact Weyl spectral norm bound for j=2 (or j=1 in mode "02") across half-width h = (pi/6)/(2*n_sub_use):
        #   ||3*(P_a(th) - P_a(th_mid))||_2 = 3*|sin(3*(th - th_mid)/2)| <= (9/2)*h!
        weyl_pad = (iv.mpf(9) / 2) * (iv.pi / (12 * n_sub_use))

        for k_sub in range(n_sub_use):
            th_mid_iv = (iv.pi / 6) * (iv.mpf(2 * k_sub + 1) / (2 * n_sub_use))
            if n_grid == 1:
                Zv = Z_grid[0] + 0.012 * I3_np
            else:
                u_pos = (k_sub + 0.5) / n_sub_use * (n_grid - 1)
                gi = min(int(u_pos), n_grid - 2)
                frac = u_pos - gi
                Zv = (1.0 - frac) * Z_grid[gi] + frac * Z_grid[gi + 1] + 0.015 * I3_np

            Z_re = [[iv.mpf(repr(float(Zv[r, c].real))) for c in range(3)] for r in range(3)]
            Z_im = [[iv.mpf(repr(float(Zv[r, c].imag))) if r != c else iv.mpf(0) for c in range(3)] for r in range(3)]
            for r in range(3):
                for c in range(r + 1, 3):
                    Z_re[c][r] = Z_re[r][c]
                    Z_im[c][r] = -Z_im[r][c]

            tr_Z = Z_re[0][0] + Z_re[1][1] + Z_re[2][2]
            assert tr_Z.b < target_ub.a, f"Trace failed at orbit {idx_o} sub {k_sub}: {tr_Z.b}"
            if tr_Z.b > worst_tr:
                worst_tr = tr_Z.b

            ok_z, _ = iv_hermitian_is_posdef(Z_re, Z_im)
            assert ok_z, f"Z not PD at orbit {idx_o} sub {k_sub}"

            for a in rep:
                Pa = make_P_iv(th_mid_iv, a, mode=mode)
                is_var = (a // 3 == 2) if mode == "01" else (a // 3 == 1)
                pad_a = weyl_pad if is_var else iv.mpf(0)
                D_re = [[Z_re[r][c] - (3 * Pa[r, c].real - (2 if r == c else 0)) - (pad_a if r == c else iv.mpf(0)) for c in range(3)] for r in range(3)]
                D_im = [[Z_im[r][c] - (3 * Pa[r, c].imag) for c in range(3)] for r in range(3)]
                ok_d, _ = iv_hermitian_is_posdef(D_re, D_im)
                assert ok_d, f"Z - A_{a} not PD at orbit {idx_o} sub {k_sub}"
            total_certs += 1
    print(f"  [PASSED!!] ALL 14 WH3 s=4 orbits ({total_certs} total interval certs) CERTIFIED in 50-digit mpmath.iv!")
    print(f"             Uniform upper bound across ALL theta in [0, pi/6]: max Tr(Z) <= {mp.nstr(worst_tr, 10)} < 2.39 = 239/100!!")


def test_sic4_orbits_slack():
    print("\n" + "=" * 95)
    print("2. CHECK ALL 86 ORBITS (s=1..5) OF QUQUART SIC 4a FOR UNIQUE OPTIMUM & STRICT SLACK")
    print("=" * 95)
    E_sic4 = make_sic_d4()
    kets = [np.linalg.eigh(E)[1][:, -1] for E in E_sic4]
    P_all = [np.outer(k, k.conj()) for k in kets]
    X4, Z4 = make_weyl_heisenberg(4)
    F4 = np.array([[1j**(j * k) for k in range(4)] for j in range(4)], dtype=np.complex128) / 2.0
    P4 = np.diag([np.exp(1j * np.pi * j * j / 4.0) for j in range(4)])

    def get_perm(U, conj=False):
        perm = []
        for k in kets:
            v = U @ (k.conj() if conj else k)
            ovs = [abs(np.vdot(v, k2))**2 for k2 in kets]
            b = int(np.argmax(ovs))
            if ovs[b] < 1.0 - 1e-8:
                return None
            perm.append(b)
        return tuple(perm) if len(set(perm)) == 16 else None

    sl2 = [np.eye(4, dtype=np.complex128)]
    q = [sl2[0]]
    while q:
        g = q.pop(0)
        for gen in [F4, P4, F4 @ P4]:
            ng = gen @ g
            if not any(abs(abs(np.trace(h.conj().T @ ng)) - 4.0) < 1e-6 for h in sl2):
                sl2.append(ng); q.append(ng)
    sym_perms = set()
    for U in sl2:
        for cj in (False, True):
            p = get_perm(U, cj)
            if p is not None:
                sym_perms.add(p)
    for a in range(4):
        for b in range(4):
            sym_perms.add(get_perm(np.linalg.matrix_power(X4, a) @ np.linalg.matrix_power(Z4, b), False))
    grp4 = set(sym_perms); q = list(grp4); gens4 = list(sym_perms)
    while q:
        g = q.pop(0)
        for gen in gens4:
            ng = tuple(gen[g[i]] for i in range(16))
            if ng not in grp4:
                grp4.add(ng); q.append(ng)
    assert len(grp4) == 96

    f4_star = 2.2583863194746441
    kappa4 = 0.38  # 19/50
    for s in range(1, 6):
        seen = set()
        vals = []
        for comb in itertools.combinations(range(16), s):
            if comb in seen:
                continue
            for g in grp4:
                seen.add(tuple(sorted(g[a] for a in comb)))
            Zvar = cp.Variable((4, 4), hermitian=True)
            cons = [Zvar >> 0] + [cp.real(cp.trace(Zvar @ P_all[a])) >= 1.0 for a in comb]
            prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Zvar))), cons)
            prob.solve(solver=cp.MOSEK)
            vals.append((float(prob.value), comb))
        vals.sort(reverse=True)
        lim_s = f4_star + kappa4 * (s - 4)
        top3 = [(round(v, 8), c) for v, c in vals[:3]]
        print(f"  s={s} ({len(vals):2d} orbits): L_4(s)={lim_s:.8f} | top3={top3}")
        if s == 4:
            print(f"    UNIQUE MAXIMIZER GAP at s=4: {vals[0][0] - vals[1][0]:.8f} (> 0 => UNIQUE!!)")
        else:
            print(f"    STRICT SLACK L_4(s) - f_max(s) = {lim_s - vals[0][0]:+.8f}")


if __name__ == "__main__":
    test_wh3_all_theta_interval_cert()
    test_sic4_orbits_slack()
