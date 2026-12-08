# -*- coding: utf-8 -*-
"""Symbolic check of the statements on the commission chosen by the OTA (Section 5).

1. The closed forms of the agency contract solve the two first-order conditions.
2. With b = c/(2(1-r)), the price at which the incumbent breaks even, the OTA's objective at
   the pricing equilibrium is strictly concave in b. The second derivative is minus a positive
   factor times a polynomial G in t = b - c/2 >= 0 and c > 0. In the high-end tier every
   coefficient of G is positive when G is written in t, c, h - 1 and 1 - lambda. In the
   economy tier the coefficient of every power t^i c^j is a polynomial in 1 - l and 1 - lambda
   that is nonnegative for 0 < l < 1 and 0 <= lambda <= 1, and the coefficient of c^4 is
   positive: either all coefficients of such a polynomial are positive, or they are
   nonnegative after the substitutions 1 - l = 1/(1+a) and 1 - lambda = 1/(1+s) or
   1 - lambda = s/(1+s), which map a, s >= 0 onto the unit interval.
3. The derivative of the objective with respect to b at the commission at which the incumbent's
   bookings reach zero, in closed form.
Run:  python3 check_commission.py      Needs sympy.
"""
import itertools
import sympy as sp

h, l, c, lam, r, b, pT, pI, th = sp.symbols('h l c lambda r b p_T p_I theta', positive=True)
t, eta, sig, nu, a, s = sp.symbols('t eta sigma nu a s', nonnegative=True)


def objective(tier):
    """OTA's objective at the solution of the first-order conditions, and the two bookings."""
    if tier == 'H':
        thT = (pT - pI) / (h - 1); DT = 1 - thT; DI = thT - pI
        CS = sp.integrate(th * h - pT, (th, thT, 1)) + sp.integrate(th - pI, (th, pI, thT))
        Om = (pT - c * h**2 / 2) * DT + r * pI * DI + lam * CS
        Lam = (2 * h - 1) * (2 - lam) + 1 - r
        closed = ((2 * h - r - c * h * (2 * h + 1) / 2) / Lam, h * (1 - lam + c * (h + 1) / 2 - (2 - lam) * c / (2 * (1 - r))) / Lam)
    else:
        thI = (pI - pT) / (1 - l); DI = 1 - thI; DT = thI - pT / l
        CS = sp.integrate(th - pI, (th, thI, 1)) + sp.integrate(th * l - pT, (th, pT / l, thI))
        Om = (pT - c * l**2 / 2) * DT + r * pI * DI + lam * CS
        Lam = (2 - l) * (2 - lam) + l * (1 - r)
        closed = ((1 - r + c * (1 - l) / 2) / Lam, ((2 - lam) * (1 - c / (2 * (1 - r))) - c * l / 2) / Lam)
    piI = ((1 - r) * pI - c / 2) * DI
    sol = sp.solve([sp.diff(Om, pT), sp.diff(piI, pI)], [pT, pI], dict=True)[0]
    ok = sp.simplify(DT.subs(sol) - closed[0]) == 0 and sp.simplify(DI.subs(sol) - closed[1]) == 0
    return sp.together(Om.subs(sol)), DT.subs(sol), DI.subs(sol), ok


def sign_on_unit_square(poly, x, y):
    """Sign pattern that shows poly(x, y) >= 0 for 0 < x <= 1 and 0 <= y <= 1. Returns a
    description and whether the pattern also shows poly > 0 on this set."""
    if all(v > 0 for v in sp.Poly(poly, x, y).coeffs()):
        return 'all coefficients positive', True
    strict = True
    for sub in (1 / (1 + s), s / (1 + s)):            # together they cover 0 <= y <= 1
        num, den = sp.fraction(sp.together(poly.subs({x: 1 / (1 + a), y: sub})))
        num, den = sp.expand(num), sp.expand(den)
        if not (all(v >= 0 for v in sp.Poly(num, a, s).coeffs()) and all(v > 0 for v in sp.Poly(den, a, s).coeffs())):
            return None, False
        strict = strict and num.subs({a: 0, s: 0}) > 0     # a positive constant term bounds the numerator away from zero
    return 'nonnegative coefficients after substitution', strict


for tier in 'HL':
    Om, DT, DI, ok = objective(tier)
    print('%s tier: closed forms solve the first-order conditions: %s' % (tier, ok))
    Omb = sp.together(Om.subs(r, 1 - c / (2 * b)))
    d1, d2 = sp.together(sp.diff(Omb, b)), sp.together(sp.diff(Omb, b, 2))
    num, den = sp.fraction(d2)
    subs = {b: t + c / 2, lam: 1 - sig}
    subs.update({h: 1 + eta} if tier == 'H' else {l: 1 - nu})
    const, factors = sp.factor_list(sp.factor(sp.expand(num.subs(subs))))
    print('  second derivative: denominator %s, constant factor of the numerator %s' % (sp.factor(den), const))
    for f, e in factors:
        if len(sp.Poly(f, t, c).terms()) < 4:
            print('    factor %s, power %d' % (f, e))
            continue
        if tier == 'H':
            co = sp.Poly(f, t, c, eta, sig).coeffs()
            print('    factor G with %d terms in t, c, h - 1, 1 - lambda: all coefficients positive: %s' % (len(co), all(v > 0 for v in co)))
        else:
            terms = sp.Poly(f, t, c).terms()
            res = [sign_on_unit_square(sp.expand(cf), nu, sig) for _, cf in terms]
            strict = [v[1] for (mon, cf), v in zip(terms, res) if mon == (0, 4)][0]
            print('    factor G: coefficient of every power of t and c nonnegative for 0 < l < 1, 0 <= lambda <= 1: %s; coefficient of c^4 positive: %s'
                  % (all(v[0] is not None for v in res), strict))
            for (mon, cf), v in zip(terms, res):
                print('      t^%d c^%d: %s' % (mon[0], mon[1], v[0]))
    bbar = sp.solve(sp.Eq(sp.together(DI.subs(r, 1 - c / (2 * b))), 0), b)
    bbar = [x for x in bbar if x != 0][0]
    print('  break-even price at which the incumbent\'s bookings reach zero: %s' % sp.simplify(bbar))
    print('  derivative of the objective there: %s' % sp.factor(sp.simplify(d1.subs(b, bbar))))
