# -*- coding: utf-8 -*-
"""Consumer surplus of the two contracts at an intensity of zero (Section 4.3).

Checks the closed-form prices at lambda = 0 and the bounds on the quality cost
below which both prices are lower under the agency contract. Writes
output/check_cs_zero.txt. Needs numpy only.
"""
import os
import numpy as np
import model
from model import H0, L0, C0, R0


# ---- closed forms at lambda = 0 -------------------------------------------
def merchant_H(h, c):
    return h / 2 + c * h ** 2 / 4, 0.5 + c * (h + 1) / 8          # p_T, p_I


def agency_H(h, c, r):
    den = 4 * h - 1 - r
    pI = (h - 1 + c * h ** 2 / 2 + c * h / (1 - r)) / den
    pT = h * (2 * (h - 1) + c * (h ** 2 - 0.5 + 1 / (1 - r))) / den
    return pT, pI


def merchant_L(l, c):
    return l / 2 + c * l ** 2 / 4, (3 - l) / 4 + c * (1 + l ** 2) / 8


def agency_L(l, c, r):
    pI = (4 * (1 - l) + c * l ** 2 + 2 * c / (1 - r)) / (2 * (4 - l * (1 + r)))
    pT = l * (1 + r) * pI / 2 + c * l ** 2 / 4
    return pT, pI


# ---- bounds on the quality cost -------------------------------------------
def bound_H_own(h, r):       # own hotel's price lower under agency  <=>  c below this
    return 2 * (1 - r) * (3 - r) / ((1 + r) * (h * (1 - r) + 2))


def bound_H_inc(h, r):       # incumbent's price lower under agency  <=>  c below this
    return 4 * (1 - r) * (2 * h + 1 - r) / ((1 + r) * (h * (5 - r) + 1 - r))


def bound_L_own(l, r):
    return 2 * (1 - r) * (2 * (1 - r) + l * (1 + r)) / ((1 + r) * (l ** 2 * (1 - r) + 2))


def bound_L_inc(l, r):
    return 2 * (1 - r) * (4 + l - 3 * l * r + l ** 2 * (1 + r)) / ((1 + r) * (4 + l * (1 - r) * (1 + l ** 2)))


def first_bound(h, r):       # bounds on c in Section 3
    return (4 * h - 2 * r) / (h * (2 * h + 1))


def second_bound(l, r):
    return 2 * (1 - r) / (1 + l * (1 - r))


def main():
    out = []
    w = out.append
    tol = 1e-9

    # 1. closed forms against model.eqm, and the equivalences, on a wide set of values
    worst = 0.0
    n_H = n_L = 0
    bad = []
    order_ok = True
    cut_ok = True
    cs_ok = True
    for h in np.linspace(1.05, 2.0, 20):
        for r in np.linspace(0.02, 0.55, 28):
            if r >= h / (1 + h):
                continue
            order_ok &= bound_H_own(h, r) < bound_H_inc(h, r)
            for c in np.linspace(0.02, first_bound(h, r) - 1e-6, 60):
                qa = model.eqm('HA', 0.0, h, L0, c, r)
                qm = model.eqm('HM', 0.0, h, L0, c, r)
                if c < bound_H_own(h, r):
                    # the bound rules out the price cut, so both hotels must be booked
                    cut_ok &= bool(qa['DI'] > 0) and not bool(model.price_cut('H', 0.0, h, L0, c, r))
                if not (qa['DI'] > 0 and qa['DT'] > 0):
                    continue
                n_H += 1
                pT, pI = agency_H(h, c, r)
                mT, mI = merchant_H(h, c)
                worst = max(worst, abs(pT - qa['pT']), abs(pI - qa['pI']),
                            abs(mT - qm['pT']), abs(mI - qm['pI']))
                if (qa['pT'] < qm['pT'] - tol) != (c < bound_H_own(h, r) - tol) and abs(c - bound_H_own(h, r)) > 1e-6:
                    bad.append(('H own', h, r, c))
                if (qa['pI'] < qm['pI'] - tol) != (c < bound_H_inc(h, r) - tol) and abs(c - bound_H_inc(h, r)) > 1e-6:
                    bad.append(('H inc', h, r, c))
                if c < bound_H_own(h, r):
                    cs_ok &= bool(qa['CS'] > qm['CS'])
    for l in np.linspace(0.3, 0.97, 24):
        for r in np.linspace(0.02, 0.55, 28):
            for c in np.linspace(0.02, second_bound(l, r) - 1e-6, 60):
                qa = model.eqm('LA', 0.0, H0, l, c, r)
                qm = model.eqm('LM', 0.0, H0, l, c, r)
                if not (qa['DI'] > 0 and qa['DT'] > 0 and qm['DI'] > 0):
                    continue
                n_L += 1
                pT, pI = agency_L(l, c, r)
                mT, mI = merchant_L(l, c)
                worst = max(worst, abs(pT - qa['pT']), abs(pI - qa['pI']),
                            abs(mT - qm['pT']), abs(mI - qm['pI']))
                if (qa['pT'] < qm['pT'] - tol) != (c < bound_L_own(l, r) - tol) and abs(c - bound_L_own(l, r)) > 1e-6:
                    bad.append(('L own', l, r, c))
                if (qa['pI'] < qm['pI'] - tol) != (c < bound_L_inc(l, r) - tol) and abs(c - bound_L_inc(l, r)) > 1e-6:
                    bad.append(('L inc', l, r, c))
                if c < min(bound_L_own(l, r), bound_L_inc(l, r)):
                    cs_ok &= bool(qa['CS'] > qm['CS'])
    w('== Prices at an intensity of zero: closed forms against model.eqm ==')
    w('largest absolute difference between the closed forms and the computed prices: %.2e' % worst)
    w('parameter values at which a price comparison disagrees with its bound: %d' % len(bad))
    for b in bad[:10]:
        w('  disagreement: %s %.4f %.4f %.4f' % b)
    w('high-end tier: the bound for the own hotel is below the bound for the incumbent at every (h, r): %s' % bool(order_ok))
    w('high-end tier: below the bound both hotels are booked at lambda = 0 and the OTA does not gain from the price cut: %s' % bool(cut_ok))
    w('consumer surplus at lambda = 0 is higher under the agency contract whenever the bounds hold: %s' % bool(cs_ok))
    w('')

    # 2. values quoted in the text
    w('== Bounds quoted in Section 4.3 ==')
    w('baseline: high-end %.3f ; economy %.3f (own hotel) and %.3f (incumbent)'
      % (bound_H_own(H0, R0), bound_L_own(L0, R0), bound_L_inc(L0, R0)))
    w('baseline: bounds of Section 3 on the quality cost: %.3f and %.3f' % (first_bound(H0, R0), second_bound(L0, R0)))
    for r in (0.1, 0.2, 0.3, 0.4):
        w('h = 1.3, r = %.1f: high-end bound %.3f (incumbent %.3f) ; first bound of Section 3 %.3f'
          % (r, bound_H_own(H0, r), bound_H_inc(H0, r), first_bound(H0, r)))
    for r in (0.1, 0.2, 0.3, 0.4):
        w('l = 0.9, r = %.1f: economy bounds %.3f and %.3f ; second bound of Section 3 %.3f'
          % (r, bound_L_own(L0, r), bound_L_inc(L0, r), second_bound(L0, r)))
    w('economy tier: the bound for the incumbent is the lower one exactly when l > 2r/(1-r); at the baseline 2r/(1-r) = %.3f'
      % (2 * R0 / (1 - R0)))
    w('')

    # 3. the ranking at lambda = 0 and its changes for the cases quoted
    w('== Ranking by consumer surplus at the cases quoted ==')
    lam = np.linspace(0, 1, 2001)
    for (c, r) in ((C0, R0), (0.82, 0.4), (0.90, 0.4)):
        d = np.array([model.eqm('HM', x, H0, L0, c, r)['CS'] - model.eqm('HA', x, H0, L0, c, r)['CS'] for x in lam])
        s = np.sign(d)
        changes = int(np.sum(s[1:] * s[:-1] < 0))
        w('high-end, c = %.2f, r = %.1f: CS(merchant) - CS(agency) at lambda = 0: %+.4f ; changes of sign: %d ; c below the bound: %s'
          % (c, r, d[0], changes, c < bound_H_own(H0, r)))
    os.makedirs('output', exist_ok=True)
    text = '\n'.join(out) + '\n'
    with open(os.path.join('output', 'check_cs_zero.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
