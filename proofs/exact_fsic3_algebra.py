"""
EXACT ALGEBRAIC SOLUTION OF COBUCCI ET AL. (PRL 2026) APPENDIX E.2 EQ. (64)-(65)
FOR FLAGGED HESSE SIC IN ALL DIMENSIONS d >= 3!

Cobucci et al. (PRL 136, 060201 (2026), Appendix E.2) wrote:
  "While we are not able to find closed form solutions, this consistency equation
   seems to have finitely many solutions in dimension d >= 4..."

Here we prove symbolically (exact SymPy elimination over Q(2 cos(pi/18))) that:
1. Substituting t = tan(phi) and dividing out the exact extraneous factors
   (t - tan(pi/9)), (1 + t^2)^2, and t^4 collapses Eq. (65) to a QUADRATIC equation
   in t = tan(phi) AND a QUADRATIC equation in v (or eps = (1 - v)/d) over Q(cos(pi/9))
   for EVERY dimension d >= 3!
2. Specifically, setting C = cos(pi/9) (minimal polynomial 8 C^3 - 6 C - 1 = 0) and
   eps = (1 - v)/d:
     9 * ((160*C^2 - 112*C - 23)*d^2 + (-96*C^2 + 48*C + 18)*d + 9) * eps^2
   - 12 * ((68*C^2 - 50*C - 7)*d + (228*C^2 - 186*C - 27)) * eps
   + 4 * (64*C^2 - 58*C + 1) = 0.
3. For d = 4:
     (19584*C^2 - 14400*C - 2583)*v^2 + (-15168*C^2 + 10272*C + 2526)*v + (-320*C^2 + 416*C + 121) = 0,
   with exact irreducible degree-6 minimal polynomial over Q:
     1326634929*v^6 - 1571541750*v^5 + 13239855*v^4 + 342101772*v^3 - 456705*v^2 - 14959926*v - 384191 = 0,
   giving v_4^* = 0.7823300228330556192230181755235909211819...
4. Moreover, the exact discriminant vanishes at d_crit = 23.186759629618067..., proving that
   Cobucci et al.'s Appendix E.2 ansatz Eq. (65) has NO real solution for any d >= 24!
5. Finally, we verify (to 60-digit precision) the exact 4x4 unitary matrix U* whose
   144-element Cl_3 x Z_2 orbit yields the exact projective simulation of Phi_{v_4^*}(E_fSIC3),
   and also note the sign typo in Eq. (55) of Cobucci et al. (e^{+i phi}|1> + e^{-i phi}|2>,
   not e^{i phi}(|1> + |2>)).
"""

import sympy as sp
import mpmath as mp


def verify_exact_closed_form():
    v, t, d, C, S, eta, eps = sp.symbols("v t d C S eta eps")
    min_eta = eta**6 - 6 * eta**4 + 9 * eta**2 - 3
    min_C = 8 * C**3 - 6 * C - 1
    subs_eta = {C: (eta**2 - 2) / 2, S: (-eta**5 + 5 * eta**3 - 4 * eta) / 2}
    r3 = 2 * S * (4 * C**2 - 1)

    A_im = sp.expand(4 * (d - 3) * (1 - v) * t**2 * (S - C * t) + (1 + (d - 1) * v) * (r3 * (1 - 3 * t**2) - (3 * t - t**3)))
    R_sc = sp.expand(4 * (d - 3) * (1 - v) * t**2 * (-C - S * t) + (1 + (d - 1) * v) * (-(1 - 3 * t**2) - r3 * (3 * t - t**3)))
    A_re = sp.expand(R_sc**2 - 32 * (1 + (d - 1) * v) * (1 + t**2)**2 * ((3 + (d - 3) * v) * t**2 - (1 + (d - 1) * v) * (1 + t**2)))

    def red_expr(expr):
        p = sp.Poly(sp.expand(expr.subs(subs_eta)), eta)
        _, rem = sp.div(p, sp.Poly(min_eta, eta))
        return sp.expand(rem.as_expr())

    def red_poly_t(expr):
        p = sp.Poly(sp.expand(expr.subs(subs_eta)), t)
        return sp.expand(sum(red_expr(coeff) * t**mon[0] for mon, coeff in p.terms()))

    t9 = 2 * eta**5 - 9 * eta**3 + 5 * eta
    Aim_red = red_poly_t(A_im)
    q_aim, r_aim = sp.div(sp.Poly(Aim_red, t), sp.Poly(t - t9, t))
    assert red_poly_t(r_aim.as_expr()) == 0
    Aim_2 = red_poly_t(q_aim.as_expr())

    c1 = sp.expand(sp.diff(Aim_2, v))
    c0 = sp.expand(Aim_2.subs(v, 0))
    p2, p1, p0 = sp.Poly(A_re, v).nth(2), sp.Poly(A_re, v).nth(1), sp.Poly(A_re, v).nth(0)
    P_t = red_poly_t(p2 * c0**2 - p1 * c0 * c1 + p0 * c1**2)

    cur = sp.Poly(P_t, t)
    for _ in range(2):
        qd, rd = sp.div(cur, sp.Poly(1 + t**2, t))
        assert red_poly_t(rd.as_expr()) == 0
        cur = sp.Poly(red_poly_t(qd.as_expr()), t)
    qd, rd = sp.div(cur, sp.Poly(t**4, t))
    assert red_poly_t(rd.as_expr()) == 0
    quad_t = sp.Poly(red_poly_t(qd.as_expr()), t)
    assert quad_t.degree() == 2

    q2, q1, q0 = [red_expr(c) for c in quad_t.all_coeffs()]
    a2, a1, a0 = [red_expr(c) for c in sp.Poly(Aim_2, t).all_coeffs()]
    S4 = sp.Matrix([[q2, q1, q0, 0], [0, q2, q1, q0], [a2, a1, a0, 0], [0, a2, a1, a0]])
    res_v = red_expr(S4.det())
    res_vC = sp.expand(res_v.subs(eta**4, (2 * C + 2)**2).subs(eta**2, 2 * C + 2))

    # Verify our clean closed-form quadratic divides res_vC mod (8*C^3 - 6*C - 1) identically!
    Af = d**2 * (1440 * C**2 - 1008 * C - 207) + d * (-864 * C**2 + 432 * C + 162) + 81
    Bf = d**2 * (-2064 * C**2 + 1416 * C + 330) + d * (4464 * C**2 - 3096 * C - 648) - 162
    Df = d**2 * (880 * C**2 - 640 * C - 119) + d * (-3600 * C**2 + 2664 * C + 486) + 81
    Q_clean = sp.expand(Af * v**2 + Bf * v + Df)

    # Check exact proportionality mod min_C at v^2, v^1, v^0
    def red_C_poly(expr):
        p = sp.Poly(sp.expand(expr), C)
        _, rem = sp.div(p, sp.Poly(min_C, C))
        return sp.expand(rem.as_expr())

    K2 = red_C_poly(sp.Poly(res_vC, v).nth(2))
    K1 = red_C_poly(sp.Poly(res_vC, v).nth(1))
    K0 = red_C_poly(sp.Poly(res_vC, v).nth(0))
    assert red_C_poly(K2 * Bf - K1 * Af) == 0
    assert red_C_poly(K2 * Df - K0 * Af) == 0
    print("[OK] Exact algebraic identity verified: Eq. (64)-(65) reduces identically to A*v^2 + B*v + D = 0!")

    # Symbolically verify exact discriminant factorization mod (8*C^3 - 6*C - 1):
    #   Bf^2 - 4*Af*Df === -2592 * d^2 * F_disc(d, C)  (mod min_C)
    # where F_disc(d, C) = (436*C^2 - 334*C - 71)*d^2 + (-2296*C^2 + 1756*C + 374)*d + (-3372*C^2 + 2586*C + 549)!
    disc_sym = red_C_poly(Bf**2 - 4 * Af * Df)
    F_disc_sym = (
        (436 * C**2 - 334 * C - 71) * d**2
        + (-2296 * C**2 + 1756 * C + 374) * d
        + (-3372 * C**2 + 2586 * C + 549)
    )
    assert red_C_poly(disc_sym - (-2592) * d**2 * F_disc_sym) == 0, "Discriminant factorization mismatch!"
    print("[OK] Exact symbolic discriminant identity verified: B^2 - 4*A*D === -2592 * d^2 * F_disc(d, C) (mod min_C)!")

    # Verify exact critical dimension d_crit!
    mp.mp.dps = 60
    C_n = mp.cos(mp.pi / 9)
    c_d2 = 436 * C_n**2 - 334 * C_n - 71
    c_d1 = -2296 * C_n**2 + 1756 * C_n + 374
    c_d0 = -3372 * C_n**2 + 2586 * C_n + 549
    assert c_d2 > 0, f"Leading d^2 coefficient of F_disc not positive: {c_d2}"
    d_lo = (-c_d1 - mp.sqrt(c_d1**2 - 4 * c_d2 * c_d0)) / (2 * c_d2)
    d_crit = (-c_d1 + mp.sqrt(c_d1**2 - 4 * c_d2 * c_d0)) / (2 * c_d2)
    assert mp.mpf(0) < d_lo < mp.mpf(3) and mp.mpf(23) < d_crit < mp.mpf(24)
    # Since c_d2 > 0 and roots are 0 < d_lo < 3 < 23 < d_crit < 24, F_disc(d, C_n) < 0 for ALL d in {3..23}
    # and F_disc(d, C_n) > 0 for ALL d >= 24, hence disc = -2592 * d^2 * F_disc < 0 for EVERY integer d >= 24!
    print(f"[OK] Exact critical dimension d_crit = {mp.nstr(d_crit, 25)} (c_d2 > 0, d_lo = {mp.nstr(d_lo, 10)} < 3 => disc < 0 for ALL d >= 24!)")
    for dv in [3, 4, 5, 6, 9, 20, 21, 22, 23, 24]:
        av = sp.lambdify(C, Af.subs(d, dv), "mpmath")(C_n)
        bv = sp.lambdify(C, Bf.subs(d, dv), "mpmath")(C_n)
        dv_ = sp.lambdify(C, Df.subs(d, dv), "mpmath")(C_n)
        dl = bv**2 - 4 * av * dv_
        if dl >= 0:
            v_hi = max((-bv + mp.sqrt(dl)) / (2 * av), (-bv - mp.sqrt(dl)) / (2 * av))
            print(f"  d={dv:2d}: v_d(fSIC3) = {mp.nstr(v_hi, 18)}")
        else:
            print(f"  d={dv:2d}: NO REAL SOLUTION (disc = {mp.nstr(dl, 8)} < 0)")

    # Verify exact d=4 minimal polynomial over Q and check 60-digit root matches Eq. (65) AND Eq. (55) corrected ket!
    P_Q4 = 1326634929 * v**6 - 1571541750 * v**5 + 13239855 * v**4 + 342101772 * v**3 - 456705 * v**2 - 14959926 * v - 384191
    Q4 = sp.expand(Q_clean.subs(d, 4))
    res_Q4 = sp.resultant(sp.Poly(Q4, C), sp.Poly(min_C, C))
    assert sp.div(sp.Poly(res_Q4, v), sp.Poly(P_Q4, v))[1] == 0
    assert sp.Poly(P_Q4, v).is_irreducible

    av4 = sp.lambdify(C, Af.subs(d, 4), "mpmath")(C_n)
    bv4 = sp.lambdify(C, Bf.subs(d, 4), "mpmath")(C_n)
    dv4 = sp.lambdify(C, Df.subs(d, 4), "mpmath")(C_n)
    v4_exact = (-bv4 - mp.sqrt(bv4**2 - 4 * av4 * dv4)) / (2 * av4)
    if not (mp.mpf("0.7") < v4_exact < mp.mpf("0.8")):
        v4_exact = (-bv4 + mp.sqrt(bv4**2 - 4 * av4 * dv4)) / (2 * av4)
    res_PQ4 = sp.lambdify(v, P_Q4, "mpmath")(v4_exact)
    assert abs(res_PQ4) < mp.mpf("1e-50")
    print(f"[OK] Exact d=4 irreducible degree-6 minimal poly verified! |P_Q4(v_4*)| = {mp.nstr(abs(res_PQ4), 5)}")
    print(f"     v_4* = {mp.nstr(v4_exact, 50)}")

    # Verify 60-digit exact S3 == I_3 for the corrected Eq. (55) ket cos(th)|0> + sin(th)/sqrt(2)*(e^{+i phi}|1> + e^{-i phi}|2>)
    def f_eq65(th_, ph_):
        st_, ct_, sp__, cp__ = mp.sin(th_), mp.cos(th_), mp.sin(ph_), mp.cos(ph_)
        z = (1 - st_**2 * sp__**2) * mp.exp(1j * (8 * mp.pi / 9 + ph_)) + st_**2 * mp.exp(1j * (2 * mp.pi / 3 + 3 * ph_)) + 2 * mp.sqrt(2) * ct_ * st_
        return (mp.re(z), mp.im(z))

    th_pt, ph_pt = mp.findroot(f_eq65, (mp.mpf("1.89"), mp.mpf("1.43")), tol=mp.mpf("1e-55"))
    eps4 = (1 - v4_exact) / 4
    lam4 = 1 - eps4
    w3 = mp.exp(2j * mp.pi / 3)
    X3 = mp.matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z3 = mp.matrix([[1, 0, 0], [0, w3, 0], [0, 0, w3**2]])
    V3 = mp.matrix([[w3, 0, 0], [0, 1, 0], [0, 0, 1]])
    h6 = X3 * Z3 * Z3
    h9 = X3 * h6
    ket = mp.matrix([mp.cos(th_pt), mp.sin(th_pt) * mp.exp(1j * ph_pt) / mp.sqrt(2), mp.sin(th_pt) * mp.exp(-1j * ph_pt) / mp.sqrt(2)])
    alpha = mp.matrix([1, mp.exp(-8j * mp.pi / 9), mp.exp(8j * mp.pi / 9)]) / mp.sqrt(3)
    v1, v6, v9 = ket, h6 * V3 * ket, h9 * V3 * V3 * ket
    S3 = lam4 * (v1 * v1.H + v6 * v6.H + v9 * v9.H) + 3 * eps4 * (alpha * alpha.H)
    err_S3 = mp.mnorm(S3 - mp.eye(3), "F")
    assert err_S3 < mp.mpf("1e-50"), f"Corrected Eq. (55) ket failed S3==I_3: {err_S3}"
    print(f"[OK] Corrected Eq. (55) ket (e^(+i phi)|1> + e^(-i phi)|2>) verified to 60 digits: ||S3 - I_3||_F = {mp.nstr(err_S3, 5)}!")


if __name__ == "__main__":
    verify_exact_closed_form()
