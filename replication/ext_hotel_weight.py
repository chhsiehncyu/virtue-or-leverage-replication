# -*- coding: utf-8 -*-
"""Section 7: the weight on consumer surplus is held by the incumbent hotel.

The incumbent maximises its profit plus mu times consumer surplus, and the OTA maximises
profit (lambda = 0) unless stated otherwise. High-end tier. The main block prints the numbers
quoted in the paper and checks each equilibrium against all other own prices.
Run:  python3 ext_hotel_weight.py      Needs numpy only.
"""
import numpy as np
from ext_tools import market, refine, H0, L0, C0, R0
from model import eqm

PG = np.linspace(0.0, 1.6, 6401)


def merchant(mu, h=H0, c=C0):
    """Merchant contract: the incumbent sets w to maximise (w - c/2) D_I + mu CS, then the
    profit-maximizing OTA sets both retail prices."""
    w = c * (2 * (h + 1) - h * mu) / (2 * (4 - mu))
    DT = (h - 1 - c * h**2 / 2 + w) / (2 * (h - 1)); DI = h * (c * h / 2 - w) / (2 * (h - 1))
    pI = 1 - DT - DI; pT = h - h * DT - DI
    CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, CS=CS, piI=(w - c / 2) * DI, piR=(pT - c * h**2 / 2) * DT + (pI - w) * DI)


def agency(mu, lam=0.0, h=H0, c=C0, r=R0):
    """Agency contract with a given commission: the incumbent sets p_I to maximise
    [(1-r) p_I - c/2] D_I + mu CS and the OTA sets p_T. First-order solution."""
    # OTA:        (2-lam) pT - (1-lam+r) pI = c h^2/2 + (1-lam)(h-1)
    # incumbent:  (1-r-mu) pT - h(2(1-r)-mu) pI = -c h/2
    M = np.array([[2 - lam, -(1 - lam + r)], [1 - r - mu, -h * (2 * (1 - r) - mu)]])
    pT, pI = np.linalg.solve(M, np.array([c * h**2 / 2 + (1 - lam) * (h - 1), -c * h / 2]))
    DT, DI, CS = (float(x) for x in market(h, 1.0, pT, pI))
    return dict(pT=pT, pI=pI, DT=DT, DI=DI, CS=CS, piI=((1 - r) * pI - c / 2) * DI, piR=(pT - c * h**2 / 2) * DT + r * pI * DI)


def agency_gains(mu, e, lam=0.0, h=H0, c=C0, r=R0):
    DT, DI, CS = market(h, 1.0, PG, e['pI'] + 0 * PG)
    gR = float(((PG - c * h**2 / 2) * DT + r * e['pI'] * DI + lam * CS).max() - (e['piR'] + lam * e['CS']))
    DT, DI, CS = market(h, 1.0, e['pT'] + 0 * PG, PG)
    gI = float((((1 - r) * PG - c / 2) * DI + mu * CS).max() - (e['piI'] + mu * e['CS']))
    return gR, gI


def chosen_commission(mu, h=H0, c=C0):
    """Commission chosen by a profit-maximizing OTA when the incumbent holds the weight mu."""
    def obj(r):
        v = []
        for ri in np.atleast_1d(r):
            e = agency(mu, 0.0, h, c, ri)
            v.append(e['piR'] if (e['DT'] > 0 and e['DI'] > 0) else np.nan)
        return np.array(v)
    r = refine(obj, 0.01, 0.9, n=4, m=401)[0]
    return r, agency(mu, 0.0, h, c, r)


if __name__ == '__main__':
    print('Merchant contract, weight held by the incumbent')
    for mu in (0.0, 0.5, 1.0):
        e = merchant(mu)
        wg = np.linspace(C0 / 2, C0 * H0 / 2, 4001)
        DT = (H0 - 1 - C0 * H0**2 / 2 + wg) / (2 * (H0 - 1)); DI = H0 * (C0 * H0 / 2 - wg) / (2 * (H0 - 1))
        val = (wg - C0 / 2) * DI + mu * ((DT + DI)**2 + (H0 - 1) * DT**2) / 2
        print('  mu = %.2f: w %.4f, p_I %.4f, p_T %.4f, CS %.4f, incumbent profit %.4f, OTA profit %.4f | gain of the incumbent from another wholesale rate %+.1e'
              % (mu, e['w'], e['pI'], e['pT'], e['CS'], e['piI'], e['piR'], float(val.max() - (e['piI'] + mu * e['CS']))))
    m0, m1 = merchant(0.0), merchant(1.0); o0, o1 = eqm('HM', 0.0), eqm('HM', 1.0)
    print('  CS rises by %.1f percent as mu rises from 0 to 1; with the weight held by the OTA it rises from %.4f to %.4f (factor %.1f)'
          % (100 * (m1['CS'] / m0['CS'] - 1), float(o0['CS']), float(o1['CS']), float(o1['CS'] / o0['CS'])))
    print('  share of a fall in w passed on to p_I: %.2f' % ((m0['pI'] - m1['pI']) / (m0['w'] - m1['w'])))

    print('Agency contract with a given commission, weight held by the incumbent')
    for mu in (0.0, 0.25, 0.5, 0.75, 0.8, 1.0):
        e = agency(mu); gR, gI = agency_gains(mu, e)
        print('  mu = %.2f: p_T %.4f, p_I %.4f, CS %.4f, incumbent profit %+.4f, OTA profit %.4f, incumbent bookings %.4f | gains from another own price: OTA %+.1e, incumbent %+.1e'
              % (mu, e['pT'], e['pI'], e['CS'], e['piI'], e['piR'], e['DI'], gR, gI))
    a0 = agency(0.0); a8 = agency(1 - R0); o1 = eqm('HA', 1.0)
    print('  incumbent profit is zero at mu = 1 - r = %.2f (profit there %+.1e); CS rises by %.0f percent from mu = 0 to %.2f; with the weight held by the OTA CS rises by %.0f percent from lambda = 0 to 1'
          % (1 - R0, a8['piI'], 100 * (a8['CS'] / a0['CS'] - 1), 1 - R0, 100 * (float(o1['CS']) / a0['CS'] - 1)))
    g = np.linspace(0, 0.8, 8001); cs = np.array([agency(m)['CS'] for m in g])
    print('  the weight of the incumbent at which CS equals its level with the OTA\'s weight at one: mu = %.3f' % g[int(np.argmax(cs >= float(o1['CS'])))])
    d = 1e-5
    print('  effect of a small weight on CS at zero: incumbent %.4f, OTA %.4f' % ((agency(d)['CS'] - a0['CS']) / d, (float(eqm('HA', d)['CS']) - a0['CS']) / d))

    print('Commission chosen by a profit-maximizing OTA, weight held by the incumbent')
    for mu in (0.0, 0.25, 0.5):
        r, e = chosen_commission(mu)
        print('  mu = %.2f: commission %.3f, CS %.4f, incumbent profit %.5f, OTA profit %.4f' % (mu, r, e['CS'], e['piI'], e['piR']))
    r0, e0 = chosen_commission(0.0); r5, e5 = chosen_commission(0.5)
    print('  CS rises by %.0f percent as mu rises from 0 to 0.5' % (100 * (e5['CS'] / e0['CS'] - 1)))
