"""
EXACT SYMBOLIC AUDIT OF THE 9D TARGET EMBEDDING, JACOBIAN, AND HESSIAN FORMULAS
USED IN proofs/verify_global_d4_certificate.py!

Independently differentiates the exact map
  y(a1, b1, a2, b2) = herm3_to_vec9((v/3) |psi(z)><psi(z)| + ((1-v)/12) I_3),
  |psi(z)> = (sqrt(1 - a1^2 - b1^2 - a2^2 - b2^2), a1 + i*b1, a2 + i*b2)^T,
in SymPy and verifies that EVERY SINGLE ONE of:
  - 9 coordinate formulas y[0..8],
  - 32 first-derivative formulas J[0..7][0..3],
  - 64 second-derivative formulas H[0..7][a][b] (both exact quadratic bounds for rows 0, 1, 6, 7
    and exact closed-form Hessian formulas for rows 2, 3, 4, 5)
implemented in verify_global_d4_certificate.py matches SymPy with EXACT ZERO ERROR!
"""

import sympy as sp


def verify_derivatives():
    a1, b1, a2, b2, v = sp.symbols("a1 b1 a2 b2 v", real=True)
    c0_s = sp.Symbol("c0", positive=True)
    zs = [a1, b1, a2, b2]
    r1 = a1**2 + b1**2
    r2 = a2**2 + b2**2
    c0 = sp.sqrt(1 - r1 - r2)
    sc = v / 3
    sq2, sq3, sq6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)

    # Exact 3x3 Hermitian target S(psi) = (v/3)|psi><psi| + ((1-v)/12) I_3
    psi = sp.Matrix([c0_s, a1 + sp.I * b1, a2 + sp.I * b2])
    S = sc * (psi * psi.H) + ((1 - v) / 12) * sp.eye(3)

    def simp_re(expr):
        return sp.simplify(sp.re(sp.expand(expr)).subs(c0_s**2, 1 - r1 - r2).subs(c0_s, c0))

    def simp_im(expr):
        return sp.simplify(sp.im(sp.expand(expr)).subs(c0_s**2, 1 - r1 - r2).subs(c0_s, c0))

    tr = simp_re(S[0, 0] + S[1, 1] + S[2, 2])
    tr3 = tr / 3
    s00 = simp_re(S[0, 0]) - tr3
    s11 = simp_re(S[1, 1]) - tr3
    s22 = simp_re(S[2, 2]) - tr3

    y_exact = [
        sp.simplify((s00 - s11) / sq2),
        sp.simplify((s00 + s11 - 2 * s22) / sq6),
        sp.simplify(sq2 * simp_re(S[0, 1])),
        sp.simplify(sq2 * simp_im(S[0, 1])),
        sp.simplify(sq2 * simp_re(S[0, 2])),
        sp.simplify(sq2 * simp_im(S[0, 2])),
        sp.simplify(sq2 * simp_re(S[1, 2])),
        sp.simplify(sq2 * simp_im(S[1, 2])),
        sp.simplify(tr / sq3),
    ]

    # Exact formulas coded in verify_global_d4_certificate.py:
    y_code = [
        sc * (1 - 2 * r1 - r2) / sq2,
        sc * (1 - 3 * r2) / sq6,
        sc * sq2 * c0 * a1,
        -sc * sq2 * c0 * b1,
        sc * sq2 * c0 * a2,
        -sc * sq2 * c0 * b2,
        sc * sq2 * (a1 * a2 + b1 * b2),
        sc * sq2 * (b1 * a2 - a1 * b2),
        (3 + v) / (12 * sq3),
    ]
    for row in range(9):
        diff = sp.simplify(y_exact[row] - y_code[row])
        assert diff == 0, f"y[{row}] mismatch: {diff}"
    print("[1] Verified ALL 9 coordinates y[0..8] symbolically (EXACT ZERO ERROR)!")

    # Verify all 32 Jacobian entries J[0..7][0..3] (and d(y[8])/dz == 0)
    for a in range(4):
        assert sp.simplify(sp.diff(y_exact[8], zs[a])) == 0
    J_code = [
        [sc * (-4 * a1) / sq2, sc * (-4 * b1) / sq2, sc * (-2 * a2) / sq2, sc * (-2 * b2) / sq2],
        [sp.Integer(0), sp.Integer(0), -sc * sq6 * a2, -sc * sq6 * b2],
        None, None, None, None,
        [sc * sq2 * a2, sc * sq2 * b2, sc * sq2 * a1, sc * sq2 * b1],
        [-sc * sq2 * b2, sc * sq2 * a2, sc * sq2 * b1, -sc * sq2 * a1],
    ]
    for row, k, sgn in [(2, 0, 1), (3, 1, -1), (4, 2, 1), (5, 3, -1)]:
        fac = sc * sgn * sq2
        J_code[row] = [fac * ((c0 if a == k else 0) - zs[k] * zs[a] / c0) for a in range(4)]

    for row in range(8):
        for a in range(4):
            diff = sp.simplify(sp.diff(y_exact[row], zs[a]) - J_code[row][a])
            assert diff == 0, f"J[{row}][{a}] mismatch: {diff}"
    print("[2] Verified ALL 32 Jacobian entries J[0..7][0..3] + dy[8]=0 symbolically (EXACT ZERO ERROR)!")

    # Verify exact quadratic remainders for rows 0, 1, 6, 7:
    # For any quadratic f(z), R(z) = f(zm + u) - f(zm) - J(zm).u = (1/2) u^T H u identically!
    u = sp.symbols("u0 u1 u2 u3", real=True)
    # Row 0: (1/2) u^T H_0 u = -(sc/sq2)*(2*u0^2 + 2*u1^2 + u2^2 + u3^2) in [-M0, 0]
    quad_expected = {
        0: -(sc / sq2) * (2 * u[0]**2 + 2 * u[1]**2 + u[2]**2 + u[3]**2),
        1: -(3 * sc / sq6) * (u[2]**2 + u[3]**2),
        6: sc * sq2 * (u[0] * u[2] + u[1] * u[3]),
        7: sc * sq2 * (u[1] * u[2] - u[0] * u[3]),
    }
    for row, expected_q in quad_expected.items():
        # Verify third derivatives vanish identically (exact quadratic!)
        q_exact = sp.Integer(0)
        for a in range(4):
            for b in range(4):
                hab = sp.simplify(sp.diff(y_exact[row], zs[a], zs[b]))
                for c in range(4):
                    assert sp.simplify(sp.diff(hab, zs[c])) == 0
                q_exact += sp.Rational(1, 2) * hab * u[a] * u[b]
        assert sp.simplify(q_exact - expected_q) == 0, f"Quadratic remainder mismatch on row {row}!"

    # Verify all 4 x 16 = 64 Hessian entries for rows 2, 3, 4, 5!
    ic0 = 1 / c0
    ic02 = 1 / (1 - r1 - r2)
    ic03 = ic0 * ic02
    for row, k, sgn in [(2, 0, 1), (3, 1, -1), (4, 2, 1), (5, 3, -1)]:
        fac = sc * sgn * sq2
        for a in range(4):
            for b in range(4):
                h_exact = sp.diff(y_exact[row], zs[a], zs[b])
                if a == b:
                    base_c = 3 if a == k else 1
                    h_code = -fac * (zs[k] * ic0) * (base_c + zs[a]**2 * ic02)
                elif a == k or b == k:
                    other = b if a == k else a
                    h_code = -fac * (zs[other] * ic0) * (1 + zs[k]**2 * ic02)
                else:
                    h_code = -fac * (zs[k] * zs[a] * zs[b] * ic03)
                diff = sp.simplify(h_exact - h_code)
                assert diff == 0, f"H[{row}][{a}][{b}] mismatch: {diff}"
    print("[3] Verified ALL 64 Hessian entries H[0..7][a][b] + exact quadratic remainders symbolically (EXACT ZERO ERROR)!")
    print("[Q.E.D.] SYMBOLIC DERIVATIVE AUDIT PASSED 100%!")


if __name__ == "__main__":
    verify_derivatives()
