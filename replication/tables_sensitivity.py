# -*- coding: utf-8 -*-
"""Tables A2, A3, A4 and A6: sensitivity of the results to the parameters.

A2: tier chosen by the OTA, intensity from which the incumbent has no bookings and
    welfare-maximizing intensity under the agency contract with a given commission.  A3: boundaries of the comparison of the two contracts.
A4: size of the effects of a higher intensity under the agency contract while both hotels are
    booked. Entries marked a end at the intensity from which the incumbent has no bookings.
A6: commission chosen by the OTA and the incumbent's profit.
Run:  python3 tables_sensitivity.py   (writes output/table_A2.md, table_A3.md, table_A4.md, table_A6.md)
"""
from pathlib import Path
import numpy as np
from model import eqm, roots, chosen_commission, cut_threshold, admissible, H0, L0, C0, R0

out = Path(__file__).resolve().parent / 'output'
out.mkdir(exist_ok=True)
G = np.linspace(0, 1, 2001)
RC = [(0.10, 0.7), (0.15, 0.7), (0.20, 0.7), (0.25, 0.7), (0.30, 0.7), (0.20, 0.5), (0.20, 0.6), (0.20, 0.8), (0.20, 0.9)]
rng = lambda a, b: '%.3f to %s' % (a, ('%.3f' % b) if b < 1 else '1')


def bounds(tier, **k):
    """Range in which the OTA prefers the agency contract, and the part of it in which
    consumer surplus is higher under the merchant contract."""
    dOm = lambda x: float(eqm(tier + 'A', x, **k)['Om'] - eqm(tier + 'M', x, **k)['Om'])
    dCS = lambda x: float(eqm(tier + 'M', x, **k)['CS'] - eqm(tier + 'A', x, **k)['CS'])
    ro, rc = roots(dOm), roots(dCS)
    lo, hi = ro[0], (ro[1] if len(ro) > 1 else 1.0)
    return (lo, hi), (max(lo, rc[0]), hi), len(ro), len(rc)


rows = ['| $r$ | $c$ | High-end: OTA prefers agency | High-end: rankings differ | Economy: OTA prefers agency | Economy: rankings differ |',
        '|:--|:--|:--|:--|:--|:--|']
for r, c in RC:
    assert admissible(H0, L0, c, r)
    a, b, n1, n2 = bounds('H', c=c, r=r); a2, b2, n3, n4 = bounds('L', c=c, r=r)
    assert n1 <= 2 and n2 == 1 and n3 <= 2 and n4 == 1
    rows.append('| %.2f | %.1f | %s | %s | %s | %s |' % (r, c, rng(*a), rng(*b), rng(*a2), rng(*b2)))
(out / 'table_A3.md').write_text('\n'.join(rows) + '\n', encoding='utf-8'); print('\n'.join(rows)); print()

rows = ['| $r$ | $c$ | High-end: change in incumbent profit (percent) | High-end: change in consumer surplus (percent) | High-end: share of own hotel (percent) | Economy: change in incumbent profit (percent) | Economy: change in consumer surplus (percent) | Economy: share of own hotel (percent) |',
        '|:--|:--|:--|:--|:--|:--|:--|:--|']
for r, c in RC:
    cells = []
    for tier in 'HL':
        t = cut_threshold(tier, c=c, r=r)          # from this intensity the incumbent has no bookings
        end, mark = (1.0, '') if t is None else (t, '^a^')
        e0, e1 = eqm(tier + 'A', 0, c=c, r=r), eqm(tier + 'A', end, c=c, r=r, both=True)
        sh = lambda e: 100 * float(e['DT'] / (e['DT'] + e['DI']))
        cells += ['%+.0f%s' % (100 * (e1['piI'] / e0['piI'] - 1), mark), '%+.0f%s' % (100 * (e1['CS'] / e0['CS'] - 1), mark), '%.1f to %.1f%s' % (sh(e0), sh(e1), mark)]
    rows.append(('| %.2f | %.1f | ' % (r, c)) + ' | '.join(cells).replace('-', '−') + ' |')
(out / 'table_A4.md').write_text('\n'.join(rows) + '\n', encoding='utf-8'); print('\n'.join(rows)); print()


def tier_pattern(**k):
    g = np.asarray(eqm('HA', G, **k)['Om'] - eqm('LA', G, **k)['Om']) > 0
    sw = [G[i] for i in range(1, len(G)) if g[i] != g[i - 1]]
    if not sw:
        return 'High-end throughout' if g[0] else 'Economy throughout'
    if len(sw) == 1:
        return ('High-end, then economy from %.3f' if g[0] else 'Economy, then high-end from %.3f') % sw[0]
    return 'Several changes'


def peak(tier, **k):
    tw = np.asarray(eqm(tier + 'A', G, **k)['TW'])
    return G[int(np.argmax(tw))]


SETS = [('Baseline', {})] + [('$r = %.2f$' % x, dict(r=x)) for x in (0.10, 0.15, 0.25, 0.30)] + [('$c = %.1f$' % x, dict(c=x)) for x in (0.5, 0.6, 0.8, 0.9)] \
    + [('$h = %.1f$' % x, dict(h=x)) for x in (1.2, 1.5, 2.0)] + [('$l = %.2f$' % x, dict(l=x)) for x in (0.80, 0.85, 0.95)]
thr = lambda tier, **k: (lambda v: '\u2013' if v is None else '%.3f' % v)(cut_threshold(tier, **k))
rows = ['| Parameter changed | Tier chosen by the OTA | No bookings for the incumbent from $\\lambda$, high-end tier | No bookings for the incumbent from $\\lambda$, economy tier | Welfare-maximizing $\\lambda$, high-end tier | Welfare-maximizing $\\lambda$, economy tier |',
        '|:---|:---|:--|:--|:--|:--|']
for name, k in SETS:
    p = dict(h=H0, l=L0, c=C0, r=R0); p.update(k)
    assert admissible(**p), name
    rows.append('| %s | %s | %s | %s | %.2f | %.2f |' % (name, tier_pattern(**p), thr('H', **p), thr('L', **p), peak('H', **p), peak('L', **p)))
(out / 'table_A2.md').write_text('\n'.join(rows) + '\n', encoding='utf-8'); print('\n'.join(rows)); print()

rows = ['| Tier | Parameter changed | $r^{\\text{*}}$ at $\\lambda = 0$ | $r^{\\text{*}}$ at $\\lambda = 0.5$ | $r^{\\text{*}}$ at $\\lambda = 1$ | $\\pi_I$ at $\\lambda = 0$ | $\\pi_I$ at $\\lambda = 1$ |',
        '|:---|:---|:--|:--|:--|:--|:--|']
allrise = True
for tier, tname, sets in (('H', 'High-end', [('Baseline', {})] + [('$c = %.1f$' % x, dict(c=x)) for x in (0.5, 0.6, 0.8, 0.9)] + [('$h = %.1f$' % x, dict(h=x)) for x in (1.2, 1.5, 2.0)]),
                          ('L', 'Economy', [('Baseline', {})] + [('$c = %.1f$' % x, dict(c=x)) for x in (0.5, 0.6, 0.8, 0.9)] + [('$l = %.2f$' % x, dict(l=x)) for x in (0.80, 0.85, 0.95)])):
    for j, (name, k) in enumerate(sets):
        p = dict(h=H0, l=L0, c=C0); p.update(k)
        res = [chosen_commission(tier, x, **p) for x in np.linspace(0, 1, 41)]
        assert all(v[1] for v in res), (tier, name)
        path = [float(eqm(tier + 'A', x, r=v[0], **p)['piI']) for x, v in zip(np.linspace(0, 1, 41), res)]
        allrise &= all(b > a for a, b in zip(path[:-1], path[1:]))
        rows.append('| %s | %s | %.3f | %.3f | %.3f | %.4f | %.4f |' % (tname if j == 0 else '', name, res[0][0], res[20][0], res[40][0], path[0], path[-1]))
(out / 'table_A6.md').write_text('\n'.join(rows) + '\n', encoding='utf-8'); print('\n'.join(rows))
print('\nincumbent profit rises with lambda under the chosen commission in every row:', allrise)


# ---- values quoted in the text of Section 6 (printed only)
def lowest_l(**k):
    """Lowest quality of the economy tier at which the OTA chooses the high-end tier at low
    intensities and the economy tier at high ones, and the patterns found over all l."""
    seen, first = [], None
    for l in np.round(np.arange(0.500, 0.990, 0.001), 3):
        p = dict(h=H0, c=C0, r=R0); p.update(k); p['l'] = float(l)
        if not admissible(**p):
            continue
        t = tier_pattern(**p).split(' from')[0]
        if t not in seen:
            seen.append(t)
        if first is None and t.startswith('High-end, then'):
            first = float(l)
    return first, seen


print()
for name, k in [('baseline', {}), ('r = 0.10', dict(r=0.10)), ('r = 0.30', dict(r=0.30)), ('h = 1.2', dict(h=1.2)), ('h = 1.5', dict(h=1.5)),
                ('c = 0.5', dict(c=0.5)), ('c = 0.6', dict(c=0.6)), ('c = 0.8', dict(c=0.8)), ('c = 0.9', dict(c=0.9))]:
    first, seen = lowest_l(**k)
    print('%-9s lowest l with a change from the high-end to the economy tier: %s ; patterns over l: %s' % (name, first, seen))
cbar = lambda h, r: 4 * (1 - r) / (2 * h * (1 - r) + (1 + r)**2)
cmax = lambda h, l, r: min((4 * h - 2 * r) / (h * (2 * h + 1)), 2 * (1 - r) / (1 + l * (1 - r)))
for r in (0.10, 0.20, 0.30):
    print('r = %.2f: threshold of Proposition 6 = %.3f, bound on c in Section 3 = %.3f' % (r, cbar(H0, r), cmax(H0, L0, r)))
