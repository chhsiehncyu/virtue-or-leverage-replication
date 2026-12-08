# -*- coding: utf-8 -*-
"""Check of the pricing equilibrium of the agency contract with a given commission (Proposition 3).

The check does not use the demand formulas of the paper. Every traveller on a fine grid of
valuations picks the best of three options (no booking, the OTA's own hotel, the incumbent),
and each firm's objective is evaluated at every own price on a fine grid, the other firm's
price being held at its equilibrium value. A positive gain means that the firm has a better
price than the one reported by model.eqm().

The last part compares the inequality in the proof of Proposition 3 (model.cut_gain) with the
direct comparison of the OTA's objective at the two prices (model.price_cut) and checks the
two properties derived from it: the value rises with the intensity, and an equilibrium in
which the incumbent has no bookings exists wherever the OTA gains from the price cut.
Run:  python3 check_equilibrium.py      Needs numpy only.
"""
import numpy as np
from model import eqm, alone, cut_threshold, no_booking_threshold, price_cut, cut_gain, admissible, H0, L0, C0, R0

TH = np.linspace(0, 1, 20001)
STEP = TH[1] - TH[0]
GRID = np.linspace(0.0, 2.4, 4801)


def integral(y):
    return (y.sum(axis=1) - 0.5 * (y[:, 0] + y[:, -1])) * STEP


def payoffs(pT, pI, q, c, r, lam):
    """OTA's objective and incumbent's profit for arrays of prices of equal length."""
    pT = np.atleast_1d(np.asarray(pT, dtype=float)); pI = np.atleast_1d(np.asarray(pI, dtype=float))
    om, pi = [], []
    for s in range(0, len(pT), 200):
        a = pT[s:s + 200, None]; b = pI[s:s + 200, None]
        uT = TH[None, :] * q - a                      # the incumbent's quality is one
        uI = TH[None, :] - b
        DT = integral(((uT >= uI) & (uT > 0)).astype(float))
        DI = integral(((uI > uT) & (uI > 0)).astype(float))
        CS = integral(np.maximum(np.maximum(uT, uI), 0.0))
        om.append((a[:, 0] - c * q**2 / 2) * DT + r * b[:, 0] * DI + lam * CS)
        pi.append(((1 - r) * b[:, 0] - c / 2) * DI)
    return np.concatenate(om), np.concatenate(pi)


def gains(tier, lam, h=H0, l=L0, c=C0, r=R0, both=False):
    """Largest gain of each firm from another own price. With both=True the first-order
    solution is checked even where model.eqm() reports that it is not an equilibrium."""
    q = h if tier == 'H' else l
    e = eqm(tier + 'A', lam, h, l, c, r, both=both)
    pT = float(e['pT'])
    pI = float(e['pI']) if bool(e['both']) else 1.0   # an incumbent without bookings posts a price at which nobody books
    om0, pi0 = payoffs([pT], [pI], q, c, r, lam)
    omR, _ = payoffs(GRID, np.full_like(GRID, pI), q, c, r, lam)
    _, piI = payoffs(np.full_like(GRID, pT), GRID, q, c, r, lam)
    return float(omR.max() - om0[0]), float(GRID[int(np.argmax(omR))]), float(piI.max() - pi0[0])


if __name__ == '__main__':
    print('Largest gain from another own price at the equilibrium reported by model.eqm()')
    print('(values of the order of 1e-5 or smaller are the error of the grids)')
    cases = [('baseline', {})] + [('r = %.2f' % x, dict(r=x)) for x in (0.10, 0.30)] + [('c = %.1f' % x, dict(c=x)) for x in (0.5, 0.9)] \
        + [('h = %.1f' % x, dict(h=x)) for x in (1.2, 2.0)] + [('l = %.2f' % x, dict(l=x)) for x in (0.80, 0.95)]
    worst = 0.0
    for name, k in cases:
        for tier in 'HL':
            for lam in (0.0, 0.5, 0.9, 1.0):
                gR, p, gI = gains(tier, lam, **k)
                worst = max(worst, gR, gI)
                print('  %-9s %s lambda = %.1f: both hotels booked: %-5s gain of the OTA %+.1e, gain of the incumbent %+.1e'
                      % (name, tier, lam, bool(eqm(tier + 'A', lam, **k)['both']), gR, gI))
    print('largest gain over all cases: %.1e' % worst)
    print('\nFirst-order solution at intensities at which the OTA gains from the price cut')
    for name, k in cases:
        for tier in 'HL':
            t = cut_threshold(tier, **k)
            if t is None:
                continue
            gR, p, gI = gains(tier, 1.0, both=True, **k)
            print('  %-9s %s: price cut pays from lambda = %.3f; an equilibrium without bookings for the incumbent exists from %.3f; at lambda = 1 the OTA gains %.5f with the price %.4f (price with only its own hotel booked: %.4f)'
                  % (name, tier, t, float(no_booking_threshold(tier, **k)), gR, p, float(alone(tier, 1.0, k.get('h', H0), k.get('l', L0), k.get('c', C0))['pT'])))

    print('\nInequality in the proof of Proposition 3')
    HS = np.round(np.arange(1.1, 2.01, 0.1), 2); LS = np.round(np.arange(0.50, 0.96, 0.05), 2)
    CS_ = np.round(np.arange(0.3, 1.01, 0.1), 2); RS = (0.10, 0.15, 0.20, 0.25, 0.30)
    G = np.linspace(0, 1, 1001)
    n = differ = falls = noeq = 0
    for h in HS:
        for l in LS:
            for c in CS_:
                for r in RS:
                    if not admissible(h, l, c, r):
                        continue
                    for tier in 'HL':
                        g = np.asarray(cut_gain(tier, G, h, l, c, r)); cut = np.asarray(price_cut(tier, G, h, l, c, r))
                        n += 1
                        differ += int(np.sum(((g > 0) != cut) & (np.abs(g) > 1e-9)))
                        falls += int(np.sum(np.diff(g) <= 0))
                        noeq += int(np.sum(cut & (G < no_booking_threshold(tier, h, l, c, r))))
    print('  parameter values and tiers examined: %d, each at %d intensities' % (n, len(G)))
    print('  cases in which the inequality and the direct comparison of the objective disagree: %d' % differ)
    print('  cases in which the value of the inequality does not rise with the intensity: %d' % falls)
    print('  cases in which the OTA gains from the price cut and no equilibrium without bookings for the incumbent exists: %d' % noeq)
    assert differ == 0 and falls == 0 and noeq == 0
