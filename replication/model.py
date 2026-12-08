# -*- coding: utf-8 -*-
"""Equilibria used by every script in this folder.

Model of "Virtue or leverage? Dual-purpose backward integration and contract
choice in OTA-hotel channels" (revised version). The OTA owns hotel T
(quality h > 1 in the high-end tier, l < 1 in the economy tier) and lists the
incumbent hotel I (quality 1). Cases: 'HM', 'LM' merchant contract; 'HA', 'LA'
agency contract with commission r. lam is the dual-purpose intensity.

Under the agency contract the first-order conditions of the two firms give
prices at which both hotels are booked. These prices are an equilibrium unless
the OTA gains by cutting the price of its own hotel until no traveller books
the incumbent. By Proposition 3 it gains exactly at the intensities above a
threshold, and eqm() then returns the outcome in which only the OTA's own
hotel is booked. All functions accept numbers or numpy arrays. Needs numpy
only.
"""
import numpy as np

H0, L0, C0, R0 = 1.3, 0.9, 0.7, 0.2          # baseline parameter values


def _foc(case, lam, h, l, c, r):
    """Solution of the first-order conditions under the agency contract."""
    if case == 'HA':
        Lam = (2 * h - 1) * (2 - lam) + 1 - r
        DT = (2 * h - r - c * h * (2 * h + 1) / 2) / Lam
        DI = h * ((1 - lam) + c * (h + 1) / 2 - (2 - lam) * c / (2 * (1 - r))) / Lam
        pI = 1 - DT - DI
        pT = pI + (h - 1) * (1 - DT)
        piR = (pT - c * h**2 / 2) * DT + r * pI * DI
        CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2
    else:
        Lam = (2 - l) * (2 - lam) + l * (1 - r)
        DT = (1 - r + c * (1 - l) / 2) / Lam
        DI = ((2 - lam) * (1 - c / (2 * (1 - r))) - c * l / 2) / Lam
        pI = 1 - DI - l * DT
        pT = l * (1 - DI - DT)
        piR = (pT - c * l**2 / 2) * DT + r * pI * DI
        CS = (l * (DT + DI)**2 + (1 - l) * DI**2) / 2
    piI = ((1 - r) * pI - c / 2) * DI
    return dict(w=np.nan + 0 * pI, pT=pT, pI=pI, DT=DT, DI=DI, piR=piR, piI=piI, CS=CS,
                TW=piR + piI + CS, Om=piR + lam * CS)


def alone(tier, lam, h=H0, l=L0, c=C0):
    """Outcome when only the OTA's own hotel is booked. The incumbent's price is then
    irrelevant and is returned as nan."""
    lam = np.asarray(lam, dtype=float)
    q = h if tier == 'H' else l
    pT = q * (2 * (1 - lam) + c * q) / (2 * (2 - lam))
    DT = (2 - c * q) / (2 * (2 - lam))
    piR = (pT - c * q**2 / 2) * DT
    CS = q * DT**2 / 2
    return dict(w=np.nan + 0 * lam, pT=pT, pI=np.nan + 0 * lam, DT=DT, DI=0 * lam, piR=piR, piI=0 * lam, CS=CS,
                TW=piR + CS, Om=piR + lam * CS)


def price_cut(tier, lam, h=H0, l=L0, c=C0, r=R0):
    """True where the OTA gains by cutting the price of its own hotel until the incumbent
    has no bookings, given the incumbent's price of the first-order solution."""
    lam = np.asarray(lam, dtype=float)
    e, s = _foc(tier + 'A', lam, h, l, c, r), alone(tier, lam, h, l, c)
    kink = h * e['pI'] if tier == 'H' else e['pI'] - (1 - l)     # own price at which the incumbent's bookings reach zero
    return (s['pT'] < kink) & (s['Om'] > e['Om'] + 1e-12)


def cut_gain(tier, lam, h=H0, l=L0, c=C0, r=R0):
    """Left-hand side minus right-hand side of the inequality in the proof of Proposition 3.
    The OTA gains from the price cut if and only if the value is positive, which agrees
    with price_cut(), and the value rises with lam."""
    lam = np.asarray(lam, dtype=float)
    pI = _foc(tier + 'A', lam, h, l, c, r)['pI']
    beta = c / (2 * (1 - r))                     # price at which the incumbent breaks even
    if tier == 'H':
        return pI - (2 * (1 - lam) + c * h) / (2 * (2 - lam)) - np.sqrt(h / (h - 1)) * (pI - beta)
    return pI - (1 - l) - l * (2 * (1 - lam) + c * l) / (2 * (2 - lam)) - (pI - beta) / np.sqrt(1 - l)


def eqm(case, lam, h=H0, l=L0, c=C0, r=R0, both=False):
    """Equilibrium prices, bookings, profits, consumer surplus and welfare. The entry 'both'
    says whether both hotels are booked. With both=True the first-order solution of the
    agency contract is returned whether or not it is an equilibrium."""
    lam = np.asarray(lam, dtype=float)
    if case == 'HM':
        w = c * (h + 1) / 4 + 0 * lam
        pT = h * (c * h + 2 * (1 - lam)) / (2 * (2 - lam))
        pI = (c * (h + 1) + 4 * (1 - lam)) / (4 * (2 - lam))
        DT = (4 - c * (2 * h + 1)) / (4 * (2 - lam))
        DI = c * h / (4 * (2 - lam))
        piR = (pT - c * h**2 / 2) * DT + (pI - w) * DI
        piI = (w - c / 2) * DI
        CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2
    elif case == 'LM':
        w = (c * (1 + l**2) + 2 * (1 - l)) / 4 + 0 * lam
        pT = l * (c * l + 2 * (1 - lam)) / (2 * (2 - lam))
        pI = (c * (1 + l**2) - 2 * l + 6 - 4 * lam) / (4 * (2 - lam))
        DI = (2 - c * (1 + l)) / (4 * (2 - lam))
        DT = (2 + c * (1 - l)) / (4 * (2 - lam))
        piR = (pT - c * l**2 / 2) * DT + (pI - w) * DI
        piI = (w - c / 2) * DI
        CS = (l * (DT + DI)**2 + (1 - l) * DI**2) / 2
    elif case in ('HA', 'LA'):
        e = _foc(case, lam, h, l, c, r)
        if both:
            e['both'] = np.ones(np.shape(e['pT']), dtype=bool)
            return e
        cut = price_cut(case[0], lam, h, l, c, r)
        s = alone(case[0], lam, h, l, c)
        out = {k: np.where(cut, s[k], e[k]) for k in e}
        out['both'] = ~cut
        return out
    else:
        raise ValueError(case)
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, piR=piR, piI=piI, CS=CS,
                TW=piR + piI + CS, Om=piR + lam * CS, both=np.ones(np.shape(pT), dtype=bool))


def admissible(h, l, c, r):
    """Parameter restrictions of Section 3."""
    return (c < (4 * h - 2 * r) / (h * (2 * h + 1))) and (c < 2 * (1 - r) / (1 + l * (1 - r))) and (r < h / (1 + h))


def bisect(f, a, b, n=80):
    fa = f(a)
    for _ in range(n):
        m = (a + b) / 2
        if (f(m) > 0) == (fa > 0):
            a = m
        else:
            b = m
    return (a + b) / 2


def roots(f, a=0.0, b=1.0, n=1000):
    """All sign changes of f on [a, b], located by bisection."""
    xs = np.linspace(a, b, n + 1)
    v = np.array([f(x) for x in xs]) > 0
    return [bisect(f, xs[i], xs[i + 1]) for i in range(n) if v[i] != v[i + 1]]


def cut_threshold(tier, h=H0, l=L0, c=C0, r=R0, n=2000):
    """Threshold intensity of Proposition 3: the lowest intensity in [0, 1] at which the OTA
    gains from the price cut, or None if it gains at no intensity up to one."""
    g = np.linspace(0, 1, n + 1)
    cut = price_cut(tier, g, h, l, c, r)
    if not cut.any():
        return None
    i = int(np.argmax(cut))
    if i == 0:
        return 0.0
    return float(bisect(lambda x: 1.0 if bool(price_cut(tier, x, h, l, c, r)) else -1.0, g[i - 1], g[i]))


def no_booking_threshold(tier, h=H0, l=L0, c=C0, r=R0):
    """Intensity from which an equilibrium exists in which the incumbent has no bookings:
    the incumbent cannot cover its cost at any price that attracts bookings against the
    price that the OTA sets when only its own hotel is booked. Can exceed one."""
    k = (2 + c * h) if tier == 'H' else (4 - 2 * l + c * l**2)
    return (k * (1 - r) - 2 * c) / (2 * (1 - r) - c)


def _refine(obj, lo, hi, n=4):
    """Maximum of a vectorised objective on [lo, hi] by repeated grid refinement."""
    for _ in range(n):
        x = np.linspace(lo, hi, 401)
        v = obj(x)
        i = int(np.nanargmax(v))
        lo, hi = x[max(i - 1, 0)], x[min(i + 1, 400)]
    return x[i], v[i]


def chosen_commission(tier, lam, h=H0, l=L0, c=C0):
    """Commission that maximises the OTA's objective under the agency contract among the
    commissions at which both hotels are booked. Returns (r*, interior) where interior says
    that r* lies strictly inside the set of commissions at which the first-order conditions
    give positive bookings of both hotels, so that it is positive. Whether the OTA prefers
    this outcome to the one in which only its own hotel is booked is reported by
    lists_incumbent()."""
    case = tier + 'A'

    def obj(r):
        e = _foc(case, np.asarray(lam, dtype=float), h, l, c, r)
        ok = (e['DT'] > 0) & (e['DI'] > 0) & (e['pI'] > 0) & (e['pT'] > 0)
        return np.where(ok, e['Om'], np.nan)
    r, _ = _refine(obj, 1e-4, 0.98)
    lo = np.linspace(1e-4, 0.98, 401)
    ok = ~np.isnan(obj(lo))
    return float(r), bool(lo[ok].min() + 1e-3 < r < lo[ok].max() - 1e-3)


def lists_incumbent(tier, lam, h=H0, l=L0, c=C0):
    """True if the OTA's objective at the chosen commission exceeds its objective when only
    its own hotel is booked. The proof of Proposition 7 shows that this holds whenever
    c < 2/(1+h) in the high-end tier and c < 2/(1+l) in the economy tier. The OTA then
    does not choose a commission at which the incumbent has no bookings, and it does not
    gain from the price cut at the chosen commission."""
    r = chosen_commission(tier, lam, h, l, c)[0]
    return bool(float(_foc(tier + 'A', np.asarray(lam, dtype=float), h, l, c, r)['Om']) > float(alone(tier, lam, h, l, c)['Om']))


def bargained_commission(lam, b=0.5, h=H0, l=L0, c=C0):
    """Nash bargaining over the commission in the high-end tier. b is the OTA's
    bargaining weight. Without an agreement the OTA sells only its own hotel."""
    d = float(alone('H', lam, h, l, c)['Om'])

    def obj(r):
        e = eqm('HA', lam, h, l, c, r)
        with np.errstate(invalid='ignore', divide='ignore'):
            ok = (e['DT'] > 0) & (e['DI'] > 0) & (e['Om'] > d) & (e['piI'] > 0)
            v = b * np.log(e['Om'] - d) + (1 - b) * np.log(e['piI'])
        return np.where(ok, v, np.nan)
    return float(_refine(obj, 1e-4, 0.98)[0])
