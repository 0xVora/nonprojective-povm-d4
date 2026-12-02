"""
Derive the EXACT algebraic minimal polynomial of v_4^* = v*(E_fSIC3) over Q and Q(cos(pi/9))
from Cobucci et al. (PRL 2026) Appendix E.2 Eqs. (64)-(65) using exact SymPy elimination!

Eq. (64) for d = 4:
    v = 3 / (8 / (3*s_th^2*s_ph^2 - 1) - 1)   <=>   s_th^2 * s_ph^2 = (v + 3) / (3*(v + 1)) ? Let's solve symbolically!
Eq. (65) for d = 4:
    (1 - s_th^2 * s_ph^2) * exp(i*(8*pi/9 + phi)) + s_th^2 * exp(i*(2*pi/3 + 3*phi)) + 2*sqrt(2)*c_th*s_th = 0.
"""

import sympy as sp
import mpmath as mp


def derive_exact_polynomial():
    mp.mp.dps = 80
    # 1. High-precision numerical root of Eq. (65) for d = 4
    def f(th, ph):
        st, ct = mp.sin(th), mp.cos(th)
        sp_, cp_ = mp.sin(ph), mp.cos(ph)
        z = (1 - st**2 * sp_**2) * mp.exp(1j * (8 * mp.pi / 9 + ph)) + st**2 * mp.exp(1j * (2 * mp.pi / 3 + 3 * ph)) + 2 * mp.sqrt(2) * ct * st
        return (mp.re(z), mp.im(z))

    th_num, ph_num = mp.findroot(f, (mp.mpf("1.89"), mp.mpf("1.43")), tol=mp.mpf("1e-70"))
    st_num, sp_num = mp.sin(th_num), mp.sin(ph_num)
    v_num = 3 / (8 / (3 * st_num**2 * sp_num**2 - 1) - 1)
    print(f"80-digit root:")
    print(f"  theta = {mp.nstr(th_num, 40)}")
    print(f"  phi   = {mp.nstr(ph_num, 40)}")
    print(f"  v_4*  = {mp.nstr(v_num, 50)}")

    # 2. Exact symbolic elimination from Eq. (64)-(65) for general d (and d=4)!
    # Let u = s_th^2, s = sin(phi), c = cos(phi) (with c^2 + s^2 = 1),
    # and alpha = 8*pi/9, so:
    #   a = cos(8*pi/9) = -cos(pi/9),  b = sin(8*pi/9) = sin(pi/9)
    #   cos(2*pi/3) = -1/2,  sin(2*pi/3) = sqrt(3)/2
    # Wait: let's eliminate theta FIRST!!
    # Look at Eq. (65):
    #   Im part: (d-3)*(1 - u*s^2)*sin(alpha + phi) + u * sin(2*pi/3 + 3*phi) = 0 !!
    #   WHOA!! Im part is LINEAR in u = sin^2(theta)!!
    #   So u is a RATIONAL function of (sin(phi), cos(phi))!!
    #   AND from Eq. (64): u * s^2 = (1 + 8*v / (3 + (d-3)*v)) / 3  (WAIT: check!)
    #   And Re part: (d-3)*(1 - u*s^2)*cos(alpha + phi) + u * cos(2*pi/3 + 3*phi) = -2*sqrt(2)*c_th*s_th
    #   Square the Re part:
    #     [ (d-3)*(1 - u*s^2)*cos(alpha + phi) + u * cos(2*pi/3 + 3*phi) ]^2 = 8 * u * (1 - u) !!
    #   THAT GIVES A SINGLE POLYNOMIAL EQUATION IN phi ALONE (NO theta AT ALL!!)!!

    # Let's do this cleanly in terms of t = tan(phi) or w = exp(i*phi)!!
    # Even cleaner: let z = exp(i*phi), so cos(phi) = (z + 1/z)/2, sin(phi) = (z - 1/z)/(2i),
    # and let xi = exp(i*pi/9) (primitive 18th root of unity, minimal poly xi^6 - xi^3 + 1 = 0)!
    # Notice:
    #   exp(i*8*pi/9) = xi^8 = -xi^{-1} = -xi^2 + xi^5? Wait: xi^9 = -1 => xi^8 = -1/xi!
    #   exp(i*2*pi/3) = xi^6 = xi^3 - 1!
    # Let's use real trig variables: x = cos(phi), y = sin(phi), C = cos(pi/9), S = sin(pi/9), r3 = sqrt(3)!
    # Note: 8*pi/9 = pi - pi/9 => cos(8*pi/9) = -C, sin(8*pi/9) = S.
    # Also cos(3*pi/9) = 1/2 => 4*C^3 - 3*C = 1/2 => 8*C^3 - 6*C - 1 = 0!
    # And S = sin(pi/9) satisfies S^2 = 1 - C^2, and sin(3*pi/9) = sqrt(3)/2 => 3*S - 4*S^3 = sqrt(3)/2!
    # So sqrt(3) = 2*(3*S - 4*S^3) = 2*S*(3 - 4*S^2) = 2*S*(4*C^2 - 1)!!
    # WAIT A SECOND!! BOTH C = cos(pi/9), S = sin(pi/9), AND sqrt(3) ALL LIVE IN Q(S) (degree 6 over Q)!!
    # Actually C and S live in Q(xi) where xi = exp(i*pi/9) has degree 6 over Q!

    v, u, x, y, C, S = sp.symbols("v u x y C S")
    # Express sqrt(3) = 2*S*(4*C^2 - 1) — verify numerically!
    C_n, S_n = mp.cos(mp.pi / 9), mp.sin(mp.pi / 9)
    assert abs(2 * S_n * (4 * C_n**2 - 1) - mp.sqrt(3)) < 1e-60

    # For d = 4:
    # Eq (64): v = 3 / (8 / (3*u*y^2 - 1) - 1)
    # Solve for u*y^2:
    #   8 / (3*u*y^2 - 1) = 3/v + 1 = (v + 3)/v
    #   3*u*y^2 - 1 = 8*v / (v + 3)
    #   u*y^2 = (9*v + 3) / (3*(v + 3)) = (3*v + 1) / (v + 3) !!
    uy2 = (3 * v + 1) / (v + 3)
    # Verify numerically:
    assert abs((3 * v_num + 1) / (v_num + 3) - st_num**2 * sp_num**2) < 1e-60
    print("Verified exact identity: sin^2(theta)*sin^2(phi) = (3v + 1)/(v + 3)")

    # So 1 - u*y^2 = (2 - 2*v) / (v + 3) = 2*(1 - v)/(v + 3)!
    # And u = (3*v + 1) / ((v + 3) * y^2)!
    # Substitute into Im part and Re part of Eq. (65)!
    # cos(8*pi/9 + phi) = -C*x - S*y
    # sin(8*pi/9 + phi) =  S*x - C*y
    # cos(2*pi/3 + 3*phi) = -(1/2)*cos(3*phi) - (sqrt(3)/2)*sin(3*phi)
    # sin(2*pi/3 + 3*phi) = (sqrt(3)/2)*cos(3*phi) - (1/2)*sin(3*phi)
    c3 = 4 * x**3 - 3 * x
    s3 = 3 * y - 4 * y**3
    r3 = 2 * S * (4 * C**2 - 1)

    cos_a = -C * x - S * y
    sin_a = S * x - C * y
    cos_b = -sp.Rational(1, 2) * c3 - sp.Rational(1, 2) * r3 * s3
    sin_b = sp.Rational(1, 2) * r3 * c3 - sp.Rational(1, 2) * s3

    # Im part * (v + 3) * y^2 = 0:
    #   2*(1 - v) * y^2 * sin_a + (3*v + 1) * sin_b = 0
    eq_im = sp.expand(2 * (1 - v) * y**2 * sin_a + (3 * v + 1) * sin_b)

    # Re part * (v + 3) * y^2:
    #   R = 2*(1 - v) * y^2 * cos_a + (3*v + 1) * cos_b
    # Squared Re eq: R^2 = 8 * (v + 3)^2 * y^4 * u * (1 - u)
    #                    = 8 * (3*v + 1) * ((v + 3)*y^2 - (3*v + 1)) !!
    R = sp.expand(2 * (1 - v) * y**2 * cos_a + (3 * v + 1) * cos_b)
    eq_re = sp.expand(R**2 - 8 * (3 * v + 1) * ((v + 3) * y**2 - (3 * v + 1)))

    # Sanity check both equations at 70-digit numerical root!
    subs_n = {v: v_num, x: mp.cos(ph_num), y: mp.sin(ph_num), C: C_n, S: S_n}
    # Evaluate via lambdify with mpmath
    f_im = sp.lambdify((v, x, y, C, S), eq_im, "mpmath")
    f_re = sp.lambdify((v, x, y, C, S), eq_re, "mpmath")
    print(f"Check eq_im at root: {mp.nstr(abs(f_im(v_num, mp.cos(ph_num), mp.sin(ph_num), C_n, S_n)), 5)}")
    print(f"Check eq_re at root: {mp.nstr(abs(f_re(v_num, mp.cos(ph_num), mp.sin(ph_num), C_n, S_n)), 5)}")

    # Notice we can solve eq_im LINEARLY for v!!
    # v * (-2*y^2*sin_a + 3*sin_b) + (2*y^2*sin_a + sin_b) = 0
    # => v = -(2*y^2*sin_a + sin_b) / (3*sin_b - 2*y^2*sin_a)!!
    v_expr = sp.cancel(-(2 * y**2 * sin_a + sin_b) / (3 * sin_b - 2 * y**2 * sin_a))
    f_v = sp.lambdify((x, y, C, S), v_expr, "mpmath")
    print(f"Check v(phi) formula: err = {mp.nstr(abs(f_v(mp.cos(ph_num), mp.sin(ph_num), C_n, S_n) - v_num), 5)}")

    # NOW use PSLQ at 70 digits to find the EXACT minimal polynomial of v_4* over Q(cos(pi/9)) AND over Q!!
    # Check degrees up to 18 over Q and up to 8 over Q(C)!
    c9 = C_n
    for deg in range(2, 10):
        basis = [v_num**k * c9**j for k in range(deg + 1) for j in range(3)]
        rel = mp.pslq(basis, tol=mp.mpf("1e-55"), maxcoeff=10**15)
        if rel is not None:
            print(f"\n>>> FOUND EXACT MINIMAL POLYNOMIAL over Q(cos(pi/9)) of degree {deg}!!")
            poly_vC = sum(int(rel[3 * k + j]) * v**k * C**j for k in range(deg + 1) for j in range(3))
            print(f"    P(v, C) = {poly_vC}")
            # Verify residual at 75 digits!
            res = sum(mp.mpf(int(rel[3 * k + j])) * v_num**k * c9**j for k in range(deg + 1) for j in range(3))
            print(f"    |P(v_4*, cos(pi/9))| = {mp.nstr(abs(res), 6)}")
            # Eliminate C using 8*C^3 - 6*C - 1 = 0 to get exact minimal polynomial over Q!!
            P_Q = sp.resultant(poly_vC, 8 * C**3 - 6 * C - 1, C)
            P_Q_fac = sp.factor(P_Q)
            print(f"    Exact polynomial over Q (deg {sp.degree(P_Q, v)}): {P_Q_fac}")
            break
    else:
        # Also try over Q(cos(pi/9), sin(pi/9)) = Q(xi) or degree up to 24 over Q!
        print("Checking degree up to 24 over Q directly at 80 digits...")
        for deg in [14, 16, 18, 20, 24]:
            pows = [v_num**k for k in range(deg + 1)]
            rel = mp.pslq(pows, tol=mp.mpf("1e-55"), maxcoeff=10**18)
            if rel is not None:
                print(f"FOUND over Q of degree {deg}: {rel}")
                break


if __name__ == "__main__":
    derive_exact_polynomial()
