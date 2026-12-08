# -*- coding: utf-8 -*-
"""Section 7: the OTA chooses the quality of its own hotel from a continuous range.

For each quality q the equilibrium of the main model is used, with the formulas of the
economy tier for q < 1 and of the high-end tier for q > 1. Under the agency contract the
equilibrium is the one of Proposition 3, so that the incumbent may have no bookings.
Run:  python3 ext_quality.py      Needs numpy only.
"""
import numpy as np
from model import eqm, alone, _foc, C0, R0


def value(contract, q, lam, c=C0, r=R0):
    """(objective of the OTA, both hotels booked) when its own hotel has quality q."""
    tier = 'H' if q > 1 else 'L'
    k = dict(h=q, l=q, c=c)
    if contract == 'M':
        e = eqm(tier + 'M', lam, **k)
        ok = float(e['DT']) > 0 and float(e['DI']) > 0
        return (float(e['Om']) if ok else float(alone(tier, lam, **k)['Om'])), ok
    f = _foc(tier + 'A', lam, q, q, c, r)
    if not (float(f['DT']) > 0 and float(f['DI']) > 0):
        return float(alone(tier, lam, **k)['Om']), False
    e = eqm(tier + 'A', lam, r=r, **k)
    return float(e['Om']), bool(e['both'])


def best_quality(contract, lam, c=C0, r=R0):
    lo, hi = 0.30, 2.20
    for step in range(4):
        qs = np.linspace(lo, hi, 381 if step == 0 else 201); qs = qs[np.abs(qs - 1) > 1e-9]
        v = np.array([value(contract, q, lam, c, r)[0] for q in qs]); i = int(np.argmax(v))
        lo, hi = qs[max(i - 1, 0)], qs[min(i + 1, qs.size - 1)]
    return float(qs[i]), float(v[i]), value(contract, float(qs[i]), lam, c, r)[1]


if __name__ == '__main__':
    for c in (0.7, 0.75):
        print('quality cost c = %.2f, commission r = %.1f' % (c, R0))
        for contract, name in (('M', 'merchant'), ('A', 'agency')):
            row = [best_quality(contract, x, c) for x in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)]
            print('  %-8s chosen quality at lambda = 0, 0.25, 0.5, 0.75, 0.9, 1: %s | both hotels booked: %s'
                  % (name, ', '.join('%.3f' % e[0] for e in row), ', '.join(str(e[2]) for e in row)))
        g = np.linspace(0, 1, 101); b = [best_quality('A', x, c) for x in g]
        both = np.array([e[2] for e in b]); q = np.array([e[0] for e in b])
        last = int(np.flatnonzero(both)[-1]); top = int(np.argmax(np.where(both, q, 0.0)))
        print('  agency: with both hotels booked the chosen quality is highest at lambda = %.2f, where it is %.3f; at 0.85 it is %.3f; both hotels are booked at the chosen quality up to lambda = %.2f, where it is %.3f; from %.2f the chosen quality is %.3f = 2/(3c) and the incumbent has no bookings'
              % (g[top], q[top], q[85], g[last], q[last], g[last + 1], 2 / (3 * c)))
        print('          chosen quality below the merchant level at every intensity with both hotels booked: %s' % bool(np.all(q[:last + 1] < best_quality('M', 0.0, c)[0])))
