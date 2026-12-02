"""
Step 1 & 2 Diagnostic:
1. Solve Cobucci Eq. (65) for d=4 to 50 digits using mpmath, and find the EXACT
   algebraic minimal polynomial of v_4^* = v*(E_fSIC3) over Q!
2. Construct the EXACT single unitary U* in U(4) whose Cl_3 x Z_2 twirl gives
   Phi_{v_4^*}(E_fSIC3) (2 PVMs per F^{(ijk)}, 144 PVMs total)!
3. Inspect the exact dual witness W* in the 8D WH3-covariant space (is |psi_Hesse>
   the unique simple top eigenvector of W*?!).
4. Compute the exact 4D local Taylor expansion / Hessian of v*(E_f(psi)) around |psi_Hesse>!
"""

import numpy as np
import mpmath as mp
import sympy as sp
from mosek_fast_sdp import fast_solve_depol_sdp
from sdp_engine import make_wh_covariant_povm, make_flagged_povm, make_hesse_sic_d3


def solve_eq65_high_prec(d=4):
    mp.mp.dps = 60
    # Eq (65): (d-3)*(1 - s_th^2 s_ph^2) * exp(i*(8*pi/9 + ph)) + s_th^2 * exp(i*(2*pi/3 + 3*ph)) + 2*sqrt(2)*c_th*s_th = 0
    # Let's solve real and imaginary parts for (theta, phi)!
    def f(th, ph):
        st, ct = mp.sin(th), mp.cos(th)
        sp_, cp_ = mp.sin(ph), mp.cos(ph)
        term1 = (d - 3) * (1 - st**2 * sp_**2) * mp.exp(1j * (8 * mp.pi / 9 + ph))
        term2 = st**2 * mp.exp(1j * (2 * mp.pi / 3 + 3 * ph))
        term3 = 2 * mp.sqrt(2) * ct * st
        z = term1 + term2 + term3
        return (mp.re(z), mp.im(z))

    # Search grid in (0, pi/2) x (0, 2*pi) for solutions and pick highest v!
    best_v = mp.mpf(0)
    best_sol = None
    for th0 in np.linspace(0.2, 1.4, 8):
        for ph0 in np.linspace(0.1, 6.0, 16):
            try:
                th, ph = mp.findroot(f, (mp.mpf(th0), mp.mpf(ph0)), tol=mp.mpf("1e-50"))
                st, sp_ = mp.sin(th), mp.sin(ph)
                s2 = st**2 * sp_**2
                denom = 2 * d / (3 * s2 - 1) - (d - 3)
                v = 3 / denom
                # Check physical: v in (0, 1), th in (0, pi/2), lambda > 0, eps > 0
                if mp.mpf("0.7") < v < mp.mpf("0.9") and 3 * s2 - 1 > 0:
                    if v > best_v:
                        best_v = v
                        best_sol = (th, ph, v)
            except Exception:
                pass

    th, ph, v = best_sol
    print(f"High-precision d={d} solution of Cobucci Eq. (65):")
    print(f"  theta = {mp.nstr(th, 30)}")
    print(f"  phi   = {mp.nstr(ph, 30)}")
    print(f"  v_4*  = {mp.nstr(v, 40)}")

    # Try PSLQ / identify minimal polynomial of v_4* over Q (degrees 2..12)!
    for deg in [2, 3, 4, 6, 8, 9, 10, 12]:
        pows = [v**k for k in range(deg + 1)]
        rel = mp.pslq(pows, tol=mp.mpf("1e-35"), maxcoeff=10**12)
        if rel is not None:
            print(f"  FOUND MINIMAL POLYNOMIAL (deg {deg}) over Q: {rel}")
            x = sp.Symbol("v")
            poly = sum(int(c) * x**k for k, c in enumerate(rel))
            print(f"    P(v) = {sp.factor(poly)}")
            # Verify residual at 50 digits
            res_val = sum(mp.mpf(int(c)) * v**k for k, c in enumerate(rel))
            print(f"    |P(v_4*)| = {mp.nstr(abs(res_val), 5)}")
            break
    else:
        # Also test over Q(cos(pi/9)) or Q(sqrt(3), cos(pi/9))!
        c9 = mp.cos(mp.pi / 9)
        s9 = mp.sin(mp.pi / 9)
        print("  Not found over Q up to deg 12; checking over Q(cos(pi/9))...")
        for deg in [2, 3, 4, 6]:
            basis = [v**k * c9**j for k in range(deg + 1) for j in range(3)]
            rel = mp.pslq(basis, tol=mp.mpf("1e-35"), maxcoeff=10**9)
            if rel is not None:
                print(f"  FOUND POLYNOMIAL over Q(cos(pi/9)) (deg {deg}):")
                x, c = sp.Symbol("v"), sp.Symbol("c")
                poly = sum(int(rel[3 * k + j]) * x**k * c**j for k in range(deg + 1) for j in range(3))
                print(f"    P(v, cos(pi/9)) = {poly}")
                break
    return th, ph, v


def verify_exact_2pvm_unitary(th, ph, v):
    """Construct the exact 4x4 unitary U* for F^{(169)} and verify its Cl_3 x Z_2 twirl = Phi_{v_4*}(fSIC3)!"""
    th_f, ph_f, v_f = float(th), float(ph), float(v)
    eps = (1.0 - v_f) / 4.0
    lam = 1.0 - eps
    kap = 1.0 - 3.0 * eps

    w = np.exp(2j * np.pi / 3)
    X = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
    Z = np.diag([1.0, w, w**2])
    V = np.diag([w, 1.0, 1.0])  # exp(2*pi*i/3 |0><0|)

    # Check Cobucci's ket |theta, phi> and h6 = X Z^2, h9 = X^2 Z^2
    ket_tp = np.array([np.cos(th_f), np.sin(th_f) * np.exp(1j * ph_f) / np.sqrt(2), np.sin(th_f) * np.exp(1j * ph_f) / np.sqrt(2)], dtype=np.complex128)
    h6 = X @ Z @ Z
    h9 = X @ X @ Z @ Z
    v1 = ket_tp
    v6 = h6 @ V @ ket_tp
    v9 = h9 @ V @ V @ ket_tp
    alpha = np.array([1.0, np.exp(-8j * np.pi / 9), np.exp(8j * np.pi / 9)], dtype=np.complex128) / np.sqrt(3)

    # Verify sum of rank-1 projectors in C^3 = lam*(|v1><v1| + |v6><v6| + |v9><v9|) + 3*eps*|alpha><alpha| == I_3!
    S3 = lam * (np.outer(v1, v1.conj()) + np.outer(v6, v6.conj()) + np.outer(v9, v9.conj())) + 3 * eps * np.outer(alpha, alpha.conj())
    print(f"\nCheck S3 == I_3 in C^3: err = {np.linalg.norm(S3 - np.eye(3)):.2e}")
    # Wait: let's check all inner products among v1, v6, v9, alpha!
    vecs3 = [np.sqrt(lam) * v1, np.sqrt(lam) * v6, np.sqrt(lam) * v9, np.sqrt(3 * eps) * alpha]
    G3 = np.array([[np.vdot(a, b) for b in vecs3] for a in vecs3])
    print("3D Gram matrix G3 (notice off-diagonals!):")
    print(np.round(G3, 6))
    # Since S3 = sum |w_a><w_a| = I_3 and each ||w_a||^2 = 1 - |z_a|^2, the Gram matrix G3 has eigenvalues {1,1,1,0}
    # and I_4 - G3 has rank 1!! Let z = [z_1, z_2, z_3, z_4] be the unique unit eigenvector of (I_4 - G3)!
    # Wait: (I_4 - G3) = |z><z| iff G3 + |z><z| = I_4 iff columns [w_a; z_a^*] form an EXACT 4x4 UNITARY MATRIX!!
    evals, evecs = np.linalg.eigh(np.eye(4) - G3)
    print("Eigenvalues of I_4 - G3:", np.round(evals, 12))
    idx_top = int(np.argmax(evals))
    z = np.sqrt(evals[idx_top]) * evecs[:, idx_top]
    # Check |z_a|^2 == [eps, eps, eps, kap]!
    print("|z_a|^2:", np.round(np.abs(z) ** 2, 8), "expected:", np.round([eps, eps, eps, kap], 8))
    print("phases of z_a / pi:", np.round(np.angle(z) / np.pi, 8))

    U_star = np.zeros((4, 4), dtype=np.complex128)
    for k in range(4):
        U_star[:3, k] = vecs3[k]
        U_star[3, k] = z[k].conj()
    print(f"EXACT 4x4 UNITARY U* error ||U*^H U* - I_4|| = {np.linalg.norm(U_star.conj().T @ U_star - np.eye(4)):.2e}")

    # Verify which 3 Hesse SIC outcomes correspond to (1, 6, 9) by checking overlap with Hesse fiducial!
    # Wait: for Hesse SIC, |psi_0> = (0, 1, -1)/sqrt(2), D_{jk} = X^j Z^k.
    # Let's check |<v1 | D_{jk} | psi_0>|^2 for all (j,k)!
    psi0 = np.array([0.0, 1.0, -1.0], dtype=np.complex128) / np.sqrt(2)
    ov = []
    for j in range(3):
        for k in range(3):
            D = np.linalg.matrix_power(X, j) @ np.linalg.matrix_power(Z, k)
            ket = D @ psi0
            ov.append((j, k, abs(np.vdot(v1, ket)) ** 2, abs(np.vdot(v6, ket)) ** 2, abs(np.vdot(v9, ket)) ** 2))
    print("Top overlaps of (v1, v6, v9) with D_{jk}|psi_0>:")
    for row in ov:
        if max(row[2:]) > 0.5:
            print(f"  D_{row[0]}{row[1]}: |<v1|.>|^2={row[2]:.6f}, |<v6|.>|^2={row[3]:.6f}, |<v9|.>|^2={row[4]:.6f}")

    return U_star


def inspect_dual_and_local_hessian():
    """Inspect dual witness W* and local Hessian of v*(E_f(psi)) around |psi_Hesse>."""
    psi0 = np.array([0.0, 1.0, -1.0], dtype=np.complex128) / np.sqrt(2)
    E_f = make_flagged_povm(make_wh_covariant_povm(psi0), 4)
    res = fast_solve_depol_sdp(E_f, return_dual=True, check_proj=False)
    print(f"\nSDP check at |psi_Hesse>: v = {res['v']:.10f}")

    # Twirl dual witness gammas over WH_3 to get single 3x3 Hermitian operator W_seed on C^3!
    w = np.exp(2j * np.pi / 3)
    X = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
    Z = np.diag([1.0, w, w**2])
    gammas = res["gammas"]
    W_seed = np.zeros((3, 3), dtype=np.complex128)
    idx = 0
    for j in range(3):
        for k in range(3):
            D = np.linalg.matrix_power(X, j) @ np.linalg.matrix_power(Z, k)
            W_seed += D.conj().T @ gammas[idx][:3, :3] @ D
            idx += 1
    W_seed /= 9.0
    W_seed = 0.5 * (W_seed + W_seed.conj().T)
    evals, evecs = np.linalg.eigh(W_seed)
    print("Eigenvalues of WH3-twirled dual witness W_seed (note sign: min Tr(Gamma E)):")
    for ev, vec in zip(evals, evecs.T):
        ov_h = abs(np.vdot(psi0, vec)) ** 2
        print(f"  eig = {ev:+.10f}   |<psi_Hesse | eigvec>|^2 = {ov_h:.10f}")

    # Compute local 4D Hessian of v_SDP(E_f(psi)) around |psi_Hesse>!
    # Tangent space to CP^2 at |psi0> = (0, 1, -1)/sqrt(2) is spanned by 2 complex orthonormal vectors:
    #   |e1> = (1, 0, 0),  |e2> = (0, 1, 1)/sqrt(2)
    # Real coordinates delta = (x1, y1, x2, y2) in R^4:
    #   |psi(delta)> = normalize(|psi0> + (x1 + i y1)|e1> + (x2 + i y2)|e2>)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    e2 = np.array([0.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(2)

    def eval_v(delta):
        psi = psi0 + (delta[0] + 1j * delta[1]) * e1 + (delta[2] + 1j * delta[3]) * e2
        psi /= np.linalg.norm(psi)
        E = make_flagged_povm(make_wh_covariant_povm(psi), 4)
        return fast_solve_depol_sdp(E, return_dual=False, check_proj=False)["v"]

    v0 = eval_v(np.zeros(4))
    print(f"\nLocal behavior of v_SDP(E_f(psi)) around |psi_Hesse> (v0 = {v0:.10f}):")
    for h in [1e-2, 5e-3, 1e-3]:
        print(f"  Step h = {h}:")
        for i, name in enumerate(["Re(e1)", "Im(e1)", "Re(e2)", "Im(e2)"]):
            d_p = np.zeros(4); d_p[i] = h
            d_m = np.zeros(4); d_m[i] = -h
            vp, vm = eval_v(d_p), eval_v(d_m)
            slope_p = (vp - v0) / h
            slope_m = (vm - v0) / h
            curv = (vp + vm - 2 * v0) / (h**2)
            print(f"    {name:6s}: (v+ - v0)={vp-v0:+.3e} (v- - v0)={vm-v0:+.3e} | slope+={slope_p:+.4f}, slope-={slope_m:+.4f}, curv={curv:+.4f}")


if __name__ == "__main__":
    th, ph, v = solve_eq65_high_prec(4)
    verify_exact_2pvm_unitary(th, ph, v)
    inspect_dual_and_local_hessian()
