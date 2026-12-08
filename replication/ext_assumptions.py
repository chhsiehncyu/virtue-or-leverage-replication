# -*- coding: utf-8 -*-
"""Section 7: order of moves, a second independent hotel, a bargained wholesale rate,
intensities above one and other distributions of valuations.

The main block prints the numbers quoted in the paper and writes output/table_A8.md.
Every equilibrium of the agency contract is checked against all other own prices of each
firm, so that a price at which a rival has no bookings is taken into account.
Run:  python3 ext_assumptions.py      Needs numpy only.
"""
from pathlib import Path
import numpy as np
from ext_tools import market, market3, refine, solve2, cutoff, UNI, Power, Beta, TruncNormal, H0, L0, C0, R0
from model import eqm, alone, cut_threshold

out = Path(__file__).resolve().parent / 'output'
PG = np.linspace(0.0, 1.6, 6401)


def outcome(tier, pT, pI, h=H0, l=L0, dist=UNI):
    if tier == 'H':
        DT, DI, CS = market(h, 1.0, pT, pI, dist)
    else:
        DI, DT, CS = market(1.0, l, pI, pT, dist)
    return DT, DI, CS


def ota_value(tier, pT, pI, lam, h, l, c, r, dist=UNI):
    q = h if tier == 'H' else l
    DT, DI, CS = outcome(tier, pT, pI, h, l, dist)
    return (pT - c * q**2 / 2) * DT + r * pI * DI + lam * CS


def ota_reply(tier, pI, lam, h=H0, l=L0, c=C0, r=R0, dist=UNI):
    """The OTA's best price of its own hotel against each price of the incumbent, found by
    a search over all own prices."""
    pI = np.atleast_1d(np.asarray(pI, dtype=float))
    g = np.linspace(0.0, 1.6, 1601)
    v = ota_value(tier, g[None, :], pI[:, None], lam, h, l, c, r, dist); i = v.argmax(axis=1)
    lo = g[np.maximum(i - 1, 0)]; hi = g[np.minimum(i + 1, g.size - 1)]; k = np.arange(pI.size)
    for _ in range(3):
        f = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 201)[None, :]
        v = ota_value(tier, f, pI[:, None], lam, h, l, c, r, dist); i = v.argmax(axis=1)
        lo, hi = f[k, np.maximum(i - 1, 0)], f[k, np.minimum(i + 1, 200)]
    return f[k, i]


def sequential_agency(tier, lam, h=H0, l=L0, c=C0, r=R0):
    """Agency contract with a given commission when the incumbent sets its price before the
    OTA sets the price of its own hotel."""
    q = h if tier == 'H' else l

    def profit(pI):
        DT, DI, CS = outcome(tier, ota_reply(tier, pI, lam, h, l, c, r), pI, h, l)
        return ((1 - r) * pI - c / 2) * DI
    pI, piI = refine(profit, c / (2 * (1 - r)), 1.0, n=4, m=401)
    pT = float(ota_reply(tier, pI, lam, h, l, c, r)[0]); DT, DI, CS = (float(x) for x in outcome(tier, pT, pI, h, l))
    piR = (pT - c * q**2 / 2) * DT + r * pI * DI
    return dict(pT=pT, pI=pI, DT=DT, DI=DI, piI=piI, piR=piR, CS=CS, TW=piR + piI + CS, Om=piR + lam * CS)


def three_hotels_merchant(lam, s, h=H0, c=C0):
    """Merchant contract with the OTA's hotel (quality h), the incumbent (quality 1) and a
    second independent hotel (quality s < 1). Both independent hotels set wholesale rates,
    then the OTA sets three retail prices. Inverse demand p = a - B D."""
    a = np.array([h, 1.0, s]); B = np.array([[h, 1.0, s], [1.0, 1.0, s], [s, s, s]])
    cost = np.array([c * h**2 / 2, c / 2, c * s**2 / 2])
    Binv = np.linalg.inv(B)

    def bookings(w1, w2):                                     # (2 - lam) B D = a - (cost_T, w1, w2)
        return Binv @ (a - np.array([cost[0], w1, w2])) / (2 - lam)
    # each hotel's bookings are linear in its own rate; best replies are solved jointly
    D0 = bookings(0.0, 0.0); d1 = bookings(1.0, 0.0) - D0; d2 = bookings(0.0, 1.0) - D0
    # hotel 1: (w1 - c1)(D0[1] + d1[1] w1 + d2[1] w2):  D0[1] + 2 d1[1] w1 + d2[1] w2 - c1 d1[1] = 0, likewise hotel 2
    M = np.array([[2 * d1[1], d2[1]], [d1[2], 2 * d2[2]]]); v = np.array([cost[1] * d1[1] - D0[1], cost[2] * d2[2] - D0[2]])
    w1, w2 = np.linalg.solve(M, v)
    D = bookings(w1, w2); p = a - B @ D
    return dict(w1=w1, w2=w2, D=D, p=p, pi1=(w1 - cost[1]) * D[1], pi2=(w2 - cost[2]) * D[2])


def three_hotels_agency(lam, s, h=H0, c=C0, r=R0):
    """Agency contract with a given commission and the three hotels of
    three_hotels_merchant(). First-order solution with bookings at all three hotels."""
    k1 = 1 / (h - 1); k2 = 1 / (1 - s); k3 = 1 / s
    # unknowns pT, p1, p2
    # OTA:     (2-lam) pT - (1-lam+r) p1                         = c h^2/2 + (1-lam)(h-1)
    # hotel 1: (1-r)[k1 pT - 2(k1+k2) p1 + k2 p2]                = -(c/2)(k1+k2)
    # hotel 2: (1-r)[k2 p1 - 2(k2+k3) p2]                        = -(c s^2/2)(k2+k3)
    M = np.array([[2 - lam, -(1 - lam + r), 0.0],
                  [(1 - r) * k1, -2 * (1 - r) * (k1 + k2), (1 - r) * k2],
                  [0.0, (1 - r) * k2, -2 * (1 - r) * (k2 + k3)]])
    v = np.array([c * h**2 / 2 + (1 - lam) * (h - 1), -(c / 2) * (k1 + k2), -(c * s**2 / 2) * (k2 + k3)])
    p = np.linalg.solve(M, v)
    D = np.array([1 - (p[0] - p[1]) * k1, (p[0] - p[1]) * k1 - (p[1] - p[2]) * k2, (p[1] - p[2]) * k2 - p[2] * k3])
    CS = (s * D.sum()**2 + (1 - s) * (D[0] + D[1])**2 + (h - 1) * D[0]**2) / 2
    return dict(p=p, D=D, CS=CS, pi1=((1 - r) * p[1] - c / 2) * D[1], pi2=((1 - r) * p[2] - c * s**2 / 2) * D[2],
                Om=(p[0] - c * h**2 / 2) * D[0] + r * (p[1] * D[1] + p[2] * D[2]) + lam * CS)


def three_hotels_gains(lam, s, e, h=H0, c=C0, r=R0):
    """Largest gain of each of the three firms from another own price."""
    q = [h, 1.0, s]; g = np.linspace(0.0, 1.6, 3201); res = []
    for k in range(3):
        P = np.tile(e['p'], (g.size, 1)); P[:, k] = g
        D, CS = market3(q, P)
        if k == 0:
            v = (g - c * h**2 / 2) * D[:, 0] + r * (P[:, 1] * D[:, 1] + P[:, 2] * D[:, 2]) + lam * CS; base = e['Om']
        elif k == 1:
            v = ((1 - r) * g - c / 2) * D[:, 1]; base = e['pi1']
        else:
            v = ((1 - r) * g - c * s**2 / 2) * D[:, 2]; base = e['pi2']
        res.append(float(v.max() - base))
    return res


def bargained_wholesale(tier, lam, b, h=H0, l=L0, c=C0):
    """Merchant contract with a wholesale rate set by Nash bargaining. b is the OTA's
    weight. Without an agreement the OTA sells only its own hotel."""
    x = 2 - lam; q = h if tier == 'H' else l
    d = float(alone(tier, lam, h, l, c)['Om'])

    def parts(w):
        w = np.asarray(w, dtype=float)
        if tier == 'H':
            DT = (h - 1 - c * h**2 / 2 + w) / ((h - 1) * x); DI = h * (c * h / 2 - w) / ((h - 1) * x)
            pI = 1 - DT - DI; pT = h - h * DT - DI; CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2
        else:
            DI = (2 * (1 - l) + c * l**2 - 2 * w) / (2 * (1 - l) * x); DT = (2 * w - c * l) / (2 * (1 - l) * x)
            pT = l * (1 - DI - DT); pI = 1 - DI - l * DT; CS = (l * (DT + DI)**2 + (1 - l) * DI**2) / 2
        Om = (pT - c * q**2 / 2) * DT + (pI - w) * DI + lam * CS
        return Om, (w - c / 2) * DI, DT, DI

    def nash(w):
        Om, piI, DT, DI = parts(w)
        with np.errstate(invalid='ignore', divide='ignore'):
            ok = (Om > d) & (piI > 0) & (DT > 0) & (DI > 0)
            return np.where(ok, b * np.log(np.where(ok, Om - d, 1.0)) + (1 - b) * np.log(np.where(ok, piI, 1.0)), np.nan)
    if b == 0:
        return float(eqm(tier + 'M', lam, h, l, c)['w'])
    return refine(nash, c / 2 + 1e-9, 0.9, n=5)[0]


def foc_agency_dist(tier, lam, dist, h=H0, l=L0, c=C0, r=R0):
    """First-order solution of the agency contract with a given commission for a
    distribution of valuations other than the uniform one."""
    q = h if tier == 'H' else l

    def f(x):
        d = 1e-6
        vT = lambda p: float(ota_value(tier, p, x[1], lam, h, l, c, r, dist))
        def vI(p):
            DT, DI, CS = outcome(tier, x[0], p, h, l, dist)
            return float(((1 - r) * p - c / 2) * DI)
        return [(vT(x[0] + d) - vT(x[0] - d)) / (2 * d), (vI(x[1] + d) - vI(x[1] - d)) / (2 * d)]
    e0 = eqm(tier + 'A', lam, h, l, c, r, both=True)
    pT, pI = solve2(f, [float(e0['pT']), float(e0['pI'])], tol=1e-11)
    DT, DI, CS = (float(v) for v in outcome(tier, pT, pI, h, l, dist))
    piR = (pT - c * q**2 / 2) * DT + r * pI * DI; piI = ((1 - r) * pI - c / 2) * DI
    # largest gain of each firm from another own price
    gR = float(ota_value(tier, PG, pI + 0 * PG, lam, h, l, c, r, dist).max() - (piR + lam * CS))
    DTg, DIg, CSg = outcome(tier, pT + 0 * PG, PG, h, l, dist)
    gI = float((((1 - r) * PG - c / 2) * DIg).max() - piI)
    return dict(pT=pT, pI=pI, DT=DT, DI=DI, piR=piR, piI=piI, CS=CS, gain_R=gR, gain_I=gI)


def nash_agency_dist(tier, lam, dist, h=H0, l=L0, c=C0, r=R0, rounds=400):
    """Agency contract with a given commission for another distribution of valuations, found by
    repeated best replies: each firm in turn takes its best price among all its prices. When the
    prices stop changing they are an equilibrium, and 'converged' is True."""
    q = h if tier == 'H' else l
    e0 = eqm(tier + 'A', lam, h, l, c, r, both=True)
    pT, pI = float(e0['pT']), float(e0['pI']); step = 1.0
    for k in range(rounds):
        nT = refine(lambda p: ota_value(tier, p, pI + 0 * p, lam, h, l, c, r, dist), 0.0, 1.6, n=5, m=1601)[0]

        def profit_I(p):
            DT, DI, CS = outcome(tier, nT + 0 * p, p, h, l, dist)
            return ((1 - r) * p - c / 2) * DI
        nI = refine(profit_I, 0.0, 1.6, n=5, m=1601)[0]
        step = abs(nT - pT) + abs(nI - pI)
        pT, pI = (pT + nT) / 2, (pI + nI) / 2
        if step < 1e-9:
            break
    DT, DI, CS = (float(np.ravel(v)[0]) for v in outcome(tier, np.array([pT]), np.array([pI]), h, l, dist))
    return dict(pT=pT, pI=pI, DT=DT, DI=DI, CS=CS, piI=((1 - r) * pI - c / 2) * DI, piR=(pT - c * q**2 / 2) * DT + r * pI * DI, converged=step < 1e-9)


def merchant_dist(tier, lam, dist, h=H0, l=L0, c=C0):
    """Merchant contract for a distribution of valuations other than the uniform one. For
    each wholesale rate the OTA's retail prices follow from two cutoffs of valuations, each
    of which solves a first-order condition in one unknown (ext_tools.cutoff)."""
    def bookings(w):
        if tier == 'H':
            a = cutoff(w, lam, dist); b = cutoff((c * h**2 / 2 - w) / (h - 1), lam, dist)      # books the incumbent between a and b
            return float(dist.F(b) - dist.F(a)) if b > a else 0.0, float(1 - dist.F(b)), a, a + (h - 1) * b
        a = cutoff(c * l / 2, lam, dist); b = cutoff((w - c * l**2 / 2) / (1 - l), lam, dist)      # books the incumbent above b
        return float(1 - dist.F(b)) if b > a else 0.0, float(dist.F(b) - dist.F(a)), l * a + (1 - l) * b, l * a
    e0 = eqm(tier + 'M', lam, h, l, c)
    profit = lambda w: np.array([(wi - c / 2) * bookings(wi)[0] for wi in np.atleast_1d(w)])
    w, piI = refine(profit, c / 2, min(c * h / 2, 0.999) if tier == 'H' else 0.999, n=5, m=201)
    DI, DT, pI, pT = bookings(w)
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, share=DI / (DT + DI), piI=piI)


if __name__ == '__main__':
    L3 = (0.0, 0.5, 1.0)

    print('1. Order of moves under the agency contract (the incumbent sets its price first)')
    G = np.linspace(0, 1, 201)
    for tier in 'HL':
        row = [sequential_agency(tier, x) for x in L3]
        sim = [eqm(tier + 'A', x) for x in L3]
        print('  %s tier: p_T %s | p_I %s | incumbent profit %s | CS %s | incumbent bookings %s'
              % (tier, ', '.join('%.4f' % e['pT'] for e in row), ', '.join('%.4f' % e['pI'] for e in row), ', '.join('%.4f' % e['piI'] for e in row),
                 ', '.join('%.4f' % e['CS'] for e in row), ', '.join('%.4f' % e['DI'] for e in row)))
        print('      prices set at the same time: incumbent profit %s' % ', '.join('%.4f' % float(e['piI']) for e in sim))
        S = [sequential_agency(tier, x) for x in G]; M = [eqm(tier + 'M', x) for x in G]
        key = lambda k: np.array([e[k] for e in S])
        dOm = key('Om') - np.array([float(m['Om']) for m in M]); dCS = np.array([float(m['CS']) for m in M]) - key('CS')
        idx = np.flatnonzero(dOm > 0)
        print('      a higher intensity lowers both prices: %s, %s; lowers the incumbent profit: %s; raises CS: %s; raises total welfare: %s; incumbent booked at every intensity: %s'
              % (bool(np.all(np.diff(key('pT')) < 1e-9)), bool(np.all(np.diff(key('pI')) < 1e-9)), bool(np.all(np.diff(key('piI')) < 1e-9)),
                 bool(np.all(np.diff(key('CS')) > -1e-9)), bool(np.all(np.diff(key('TW')) > -1e-9)), bool(np.all(key('DI') > 1e-6))))
        def boundary(lo, hi, f):
            # intensity between lo and hi at which f changes sign, by bisection
            flo = f(lo)
            for _ in range(40):
                mid = (lo + hi) / 2
                if (f(mid) > 0) == (flo > 0):
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
        gap_R = lambda x: sequential_agency(tier, x)['Om'] - float(eqm(tier + 'M', x)['Om'])       # positive: the OTA prefers agency
        gap_C = lambda x: float(eqm(tier + 'M', x)['CS']) - sequential_agency(tier, x)['CS']       # positive: CS higher under merchant
        i0, i1, i2 = idx[0], idx[-1], int(np.argmax(dCS > 0))
        lo_R = boundary(G[i0 - 1], G[i0], gap_R); hi_R = boundary(G[i1], G[i1 + 1], gap_R); lo_C = boundary(G[i2 - 1], G[i2], gap_C)
        print('      OTA prefers agency for lambda from %.4f to %.4f; CS higher under merchant from %.4f; lowest intensity without bookings for the incumbent: %s'
              % (lo_R, hi_R, lo_C, 'none' if np.all(key('DI') > 1e-6) else '%.3f' % G[int(np.argmax(key('DI') <= 1e-6))]))
        if tier == 'H':
            b = C0 / (2 * (1 - R0))
            cf = ((C0 * H0**2 / 2 + (1 - G) * (H0 - 1)) / (H0 * (2 - G) - (1 - G + R0)) + b) / 2
            dev = float(np.max(np.abs(cf - key('pI'))))
            assert dev < 2e-4, dev
            print('      closed form of the incumbent price agrees with the computed price (largest difference %.1e)' % dev)

    print('\n2. Second independent hotel of quality s (high-end tier)')
    for s in (0.8, 0.6):
        row = [three_hotels_merchant(x, s) for x in L3]
        print('  merchant, s = %.1f: w1 %s | w2 %s | profits of the incumbent %s | of the second hotel %s | bookings at 1 relative to 0: %s'
              % (s, ', '.join('%.4f' % e['w1'] for e in row), ', '.join('%.4f' % e['w2'] for e in row), ', '.join('%.5f' % e['pi1'] for e in row),
                 ', '.join('%.5f' % e['pi2'] for e in row), ', '.join('%.3f' % x for x in row[2]['D'] / row[0]['D'])))
        row = [three_hotels_agency(x, s) for x in L3]
        print('  agency,   s = %.1f: profits of the incumbent %s (%+.0f percent) | of the second hotel %s (%+.0f percent) | prices at 0: %s, at 1: %s | bookings at 1: %s'
              % (s, ', '.join('%.5f' % e['pi1'] for e in row), 100 * (row[2]['pi1'] / row[0]['pi1'] - 1), ', '.join('%.5f' % e['pi2'] for e in row), 100 * (row[2]['pi2'] / row[0]['pi2'] - 1),
                 ', '.join('%.4f' % x for x in row[0]['p']), ', '.join('%.4f' % x for x in row[2]['p']), ', '.join('%.4f' % x for x in row[2]['D'])))
        for x, e in zip(L3, row):
            print('     check lambda = %.1f: gains from another own price (OTA, incumbent, second hotel): %s' % (x, ', '.join('%+.1e' % v for v in three_hotels_gains(x, s, e))))

    print('\n3. Wholesale rate set by Nash bargaining (b is the weight of the OTA)')
    for tier in 'HL':
        for b in (0.25, 0.5, 0.75):
            print('  %s tier, b = %.2f: w at lambda = 0, 0.5, 1: %s' % (tier, b, ', '.join('%.5f' % bargained_wholesale(tier, x, b) for x in L3)))

    print('\n4. Intensities above one')
    for tier in 'HL':
        e0 = eqm(tier + 'M', 0.0)
        peak = 1 + float(e0['piI']) / (2 * float(e0['piR']) + float(e0['piI']))
        g = np.linspace(0.9, 1.3, 4001); tw = np.asarray(eqm(tier + 'M', g)['TW'])
        print('  merchant, %s tier: total welfare highest at %.3f (formula) and %.3f (grid); OTA profit at 1.05: %.4f' % (tier, peak, g[int(np.argmax(tw))], float(eqm(tier + 'M', 1.05)['piR'])))
        a = eqm(tier + 'A', g); tw = np.asarray(a['TW']); both = np.asarray(a['both'])
        print('  agency,   %s tier: total welfare at 1.0, 1.1, 1.2, 1.3: %s | incumbent booked at these intensities: %s | welfare falls throughout above one: %s'
              % (tier, ', '.join('%.4f' % float(eqm(tier + 'A', x)['TW']) for x in (1.0, 1.1, 1.2, 1.3)), ', '.join(str(bool(eqm(tier + 'A', x)['both'])) for x in (1.0, 1.1, 1.2, 1.3)),
                 bool(np.all(np.diff(tw[g >= 1.0]) < 1e-12))))

    print('\n5. Other distributions of valuations')
    dists = [UNI, Power(2), Power(3), Beta(2, 2), Beta(2, 3), Beta(3, 2), TruncNormal()]
    rows = ['| Distribution | Incumbent\'s profit | Consumer surplus | Price of the OTA\'s own hotel | Incumbent\'s price | Wholesale rate | Share at 0 | Share at 1 |', '|:---|:--|:--|:--|:--|:--|:--|:--|']

    def sgn(v, nd=0):
        t = ('%+.' + str(nd) + 'f') % v
        if float(t) == 0:
            t = ('%.' + str(nd) + 'f') % 0
        return t.replace('-', '\u2212')
    for d in dists:
        a0, a1 = foc_agency_dist('H', 0.0, d), foc_agency_dist('H', 1.0, d)
        ah = foc_agency_dist('H', 0.5, d)
        m0, m1 = merchant_dist('H', 0.0, d), merchant_dist('H', 1.0, d)
        pc = lambda x, y: 100 * (y / x - 1)
        print('  %-22s agency: incumbent profit %+.0f%%, CS %+.0f%%, p_T %+.0f%%, p_I %+.0f%%, own bookings %+.0f%%, incumbent bookings %+.0f%%; largest gain from another own price at 0, 0.5 and 1: %.1e | merchant: w %.4f to %.4f (%+.2f%%), incumbent share %.3f to %.3f'
              % (d.name, pc(a0['piI'], a1['piI']), pc(a0['CS'], a1['CS']), pc(a0['pT'], a1['pT']), pc(a0['pI'], a1['pI']), pc(a0['DT'], a1['DT']), pc(a0['DI'], a1['DI']),
                 max(a0['gain_R'], a0['gain_I'], ah['gain_R'], ah['gain_I'], a1['gain_R'], a1['gain_I']), m0['w'], m1['w'], pc(m0['w'], m1['w']), m0['share'], m1['share']))
        rows.append('| %s | %s | %s | %s | %s | %s | %.1f | %.1f |' % (d.name, sgn(pc(a0['piI'], a1['piI'])), sgn(pc(a0['CS'], a1['CS'])), sgn(pc(a0['pT'], a1['pT'])), sgn(pc(a0['pI'], a1['pI'])),
                                                                 sgn(pc(m0['w'], m1['w']), 2), 100 * m0['share'], 100 * m1['share']))
    (out / 'table_A8.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print('  economy tier, agency contract, lambda from 0 to 0.5 (both hotels are booked at these two intensities), and merchant contract, lambda from 0 to 1')
    lo = dict(piI=[], CS=[], w=[])
    for d in dists:
        a0, a1 = nash_agency_dist('L', 0.0, d), nash_agency_dist('L', 0.5, d)
        m0, m1 = merchant_dist('L', 0.0, d), merchant_dist('L', 1.0, d)
        assert a0['converged'] and a1['converged'] and min(a0['DI'], a1['DI'], a0['DT'], a1['DT']) > 0
        print('  %-22s agency: incumbent profit %+.0f%%, CS %+.1f%%, p_T %+.1f%%, p_I %+.1f%%, own bookings %+.0f%%, incumbent bookings %+.0f%% | merchant: w %.5f to %.5f (%+.2f%%), incumbent share %.3f to %.3f'
              % (d.name, pc(a0['piI'], a1['piI']), pc(a0['CS'], a1['CS']), pc(a0['pT'], a1['pT']), pc(a0['pI'], a1['pI']), pc(a0['DT'], a1['DT']), pc(a0['DI'], a1['DI']),
                 m0['w'], m1['w'], pc(m0['w'], m1['w']), m0['share'], m1['share']))
        if d is not UNI:
            lo['piI'].append(pc(a0['piI'], a1['piI'])); lo['CS'].append(pc(a0['CS'], a1['CS'])); lo['w'].append(abs(pc(m0['w'], m1['w'])))
    print('  economy tier, the six other distributions: incumbent profit %.0f to %.0f percent, CS +%.0f to +%.0f percent, largest change of w in absolute value %.2f percent'
          % (max(lo['piI']), min(lo['piI']), min(lo['CS']), max(lo['CS']), max(lo['w'])))
    print('\n'.join(rows))
