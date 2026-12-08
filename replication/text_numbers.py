# -*- coding: utf-8 -*-
"""Numbers quoted in the text of Sections 4 to 6 that are not read from a table.

Run:  python3 text_numbers.py
Each line names the place in the text and prints the value. Needs numpy only.
"""
import numpy as np
from model import eqm, alone, roots, bisect, chosen_commission, bargained_commission, cut_threshold, no_booking_threshold, admissible, H0, L0, C0, R0

G = np.linspace(0, 1, 2001)
pct = lambda a, b: 100 * (float(b) / float(a) - 1)
val = lambda case, x, key, **k: float(eqm(case, x, **k)[key])

print('Section 4.1')
print('  OTA margin relative to lambda = 0 at 0.1, 0.5, 0.9:', ['%.2f' % (2 * (1 - x) / (2 - x)) for x in (0.1, 0.5, 0.9)])

print('Section 4.3, quality tier')
gap = lambda x, **k: float(eqm('HA', x, **k)['Om'] - eqm('LA', x, **k)['Om'])
sw = bisect(gap, 0.0, 0.5)
tot = lambda case, x: val(case, x, 'DT') + val(case, x, 'DI')
print('  the OTA changes tier at %.3f; total bookings there: economy %.2f, high-end %.2f' % (sw, tot('LA', sw), tot('HA', sw)))


def pattern(l):
    g = np.asarray(eqm('HA', G, l=l)['Om'] - eqm('LA', G, l=l)['Om']) > 0
    n = int(np.sum(g[1:] != g[:-1]))
    return ('H then L' if g[0] else 'L then H') if n == 1 else (('H' if g[0] else 'L') if n == 0 else 'several')


ls = np.round(np.arange(0.500, 0.9951, 0.001), 3)
pats = [pattern(float(l)) for l in ls]
for name in ('L then H', 'several', 'L', 'H then L'):
    sel = [float(l) for l, p in zip(ls, pats) if p == name]
    print('  pattern %-9s for l from %.3f to %.3f' % (name, min(sel), max(sel)))

print('Section 4.3, comparison of the contracts')
for tier in 'HL':
    dOm = lambda x: val(tier + 'A', x, 'Om') - val(tier + 'M', x, 'Om')
    dCS = lambda x: val(tier + 'M', x, 'CS') - val(tier + 'A', x, 'CS')
    dPi = lambda x: val(tier + 'A', x, 'piI') - val(tier + 'M', x, 'piI')
    ro, rc, rp = roots(dOm), roots(dCS), roots(dPi)
    lo, hi, cs = ro[0], ro[1], rc[0]
    xs = np.linspace(cs, hi, 801)
    gain = max(100 * dOm(x) / val(tier + 'M', x, 'Om') for x in xs)
    csgap = max(100 * dCS(x) / val(tier + 'A', x, 'CS') for x in xs)
    print('  %s tier: OTA prefers agency %.3f to %.3f; CS higher under merchant above %.3f; incumbent earns more under agency below %.3f'
          % (tier, lo, hi, cs, rp[0]))
    print('          within %.3f to %.3f: largest gain of the OTA %.2f percent; consumer surplus up to %.1f percent higher under merchant' % (cs, hi, gain, csgap))

print('Section 4.3, profit of the OTA under the agency contract')
cbar = lambda h, r: 4 * (1 - r) / (2 * h * (1 - r) + (1 + r)**2)


def lam_star(c, h=H0, r=R0):
    K = c * (2 * h * (1 - r) + (1 + r)**2) - 4 * (1 - r)
    J = 4 * (1 - r) * (2 * h - 1 - r) - c * (4 * h**2 * (1 - r) - (1 + r))
    s = K / J
    return s, 2 * (4 * h - 1 - r) * s / (4 * h - 1 - r + (2 * h - 1) * s)


print('  threshold of Proposition 6 at h = 1.3, r = 0.2: %.3f' % cbar(H0, R0))
for c in (0.92, 0.95):
    s, bar = lam_star(c)
    pr = np.asarray(eqm('HA', G, c=c)['piR'])
    print('  c = %.2f: profit highest at %.3f (grid %.3f), gain %.4f percent, above its level at 0 up to %.3f' % (c, s, G[int(np.argmax(pr))], 100 * (pr.max() / pr[0] - 1), bar))
print('  economy tier, condition at the baseline: %.4f > %.4f is %s' % (C0 * (L0**2 * (1 - R0**2) + 4 * R0 - L0 * (1 - R0)**2), 2 * L0 * (1 - R0**2),
                                                                      C0 * (L0**2 * (1 - R0**2) + 4 * R0 - L0 * (1 - R0)**2) > 2 * L0 * (1 - R0**2)))

print('Section 4.3, total welfare under the agency contract')
for case in ('HA', 'LA'):
    e = eqm(case, G)
    tw = np.asarray(e['TW']); both = np.asarray(e['both'])
    twb = np.where(both, tw, -1.0)
    print('  %s: highest at %.3f (%.6f); range over all intensities %.2f percent; highest with both hotels booked at %.3f (%.6f); at lambda = 1: %.6f'
          % (case, G[int(np.argmax(tw))], tw.max(), 100 * (tw.max() / tw.min() - 1), G[int(np.argmax(twb))], twb.max(), tw[-1]))

print('Section 5')
L2 = np.linspace(0, 1, 201)
for tier in 'HL':
    rs = np.array([chosen_commission(tier, x)[0] for x in L2])
    E = [eqm(tier + 'A', x, r=r) for x, r in zip(L2, rs)]
    DI = np.array([float(v['DI']) for v in E]); piR = np.array([float(v['piR']) for v in E]); piI = np.array([float(v['piI']) for v in E])
    TW = np.array([float(v['TW']) for v in E]); Om = np.array([float(v['Om']) for v in E]); CS = np.array([float(v['CS']) for v in E])
    M = eqm(tier + 'M', L2)
    print('  %s tier: commission %.3f, %.3f, %.3f at 0, 0.5, 1; incumbent profit %.4f to %.4f; its bookings highest at %.2f'
          % (tier, rs[0], rs[100], rs[200], piI[0], piI[-1], L2[int(np.argmax(DI))]))
    print('          OTA profit at most %.4f percent above its level at 0; incumbent profit rises throughout: %s; welfare rises throughout: %s'
          % (100 * (piR.max() / piR[0] - 1), bool(np.all(np.diff(piI) > 0)), bool(np.all(np.diff(TW) > 0))))
    print('          OTA prefers agency at every intensity: %s; consumer surplus higher under merchant at every intensity: %s'
          % (bool(np.all(Om > np.asarray(M['Om']))), bool(np.all(np.asarray(M['CS']) > CS))))
    if tier == 'H':
        OmH, rH = Om, rs
    else:
        print('  chosen commission: objective in the high-end tier minus economy tier from %.4f to %.4f' % ((OmH - Om).max(), (OmH - Om).min()))
i = 100
slope = -(rH[i + 1] - rH[i - 1]) / (L2[i + 1] - L2[i - 1])
e = eqm('HA', 0.5, r=rH[i])
rho = 2 * H0 * (1 - rH[i]) * float(e['DT']) / (float(e['DI']) * ((2 * H0 - 1) * 1.5 - (1 - rH[i])) + 1.5 * H0 * C0 / (1 - rH[i]))
print('  at lambda = 0.5 the commission falls by %.2f per unit of intensity; bound of Corollary 2: %.2f' % (slope, rho))
h2, c2 = 3.7047, 0.0632
L3 = np.linspace(0.90, 1.0, 101)
p2 = np.array([float(eqm('HA', x, h=h2, c=c2, r=chosen_commission('H', x, h=h2, c=c2)[0])['piI']) for x in L3])
print('  h = %.2f, c = %.3f: incumbent profit highest at %.2f and %.1f percent lower at 1' % (h2, c2, L3[int(np.argmax(p2))], 100 * (1 - p2[-1] / p2.max())))
rB = [bargained_commission(x) for x in (0.0, 1.0)]
print('  bargained commission %.2f at 0 and %.2f at 1; incumbent profit %.4f and %.4f' % (rB[0], rB[1], val('HA', 0, 'piI', r=rB[0]), val('HA', 1, 'piI', r=rB[1])))

print('Section 6')
print('  bound on c at the baseline: %.3f' % min((4 * H0 - 2 * R0) / (H0 * (2 * H0 + 1)), 2 * (1 - R0) / (1 + L0 * (1 - R0))))
for tier, name in (('H', 'high-end'), ('L', 'economy')):
    for con, cname in (('M', 'merchant'), ('A', 'agency')):
        a, b = eqm(tier + con, 0.1), eqm(tier + con, 0.9)
        print('  %s, %s, from 0.1 to 0.9: own price %+.1f percent, incumbent price %+.1f percent, consumer surplus %+.1f percent, welfare %+.1f percent, own-hotel share %.1f to %.1f percent'
              % (name, cname, pct(a['pT'], b['pT']), pct(a['pI'], b['pI']), pct(a['CS'], b['CS']), pct(a['TW'], b['TW']),
                 100 * float(a['DT'] / (a['DT'] + a['DI'])), 100 * float(b['DT'] / (b['DT'] + b['DI']))))
    a, b = eqm(tier + 'A', 0.1), eqm(tier + 'A', 0.9)
    dR, dI = float(a['piR'] - b['piR']), float(a['piI'] - b['piI'])
    print('  %s, agency: fall in OTA profit %.4f, fall in incumbent profit %.4f, share of the incumbent in the combined fall %.0f percent' % (name, dR, dI, 100 * dI / (dR + dI)))
    for x in (0.1, 0.5, 0.9, 1.0):
        if not bool(eqm(tier + 'A', x)['both']):
            print('    lambda = %.1f: the incumbent has no bookings under agency; own price %.4f under agency and %.4f under merchant' % (x, val(tier + 'A', x, 'pT'), val(tier + 'M', x, 'pT')))
            continue
        lower = all(val(tier + 'A', x, k) < val(tier + 'M', x, k) for k in ('pT', 'pI'))
        print('    lambda = %.1f: both prices lower under %s' % (x, 'agency' if lower else ('merchant' if all(val(tier + 'M', x, k) < val(tier + 'A', x, k) for k in ('pT', 'pI')) else 'neither')))
rows = []
for tier, sets in (('H', [{}] + [dict(c=x) for x in (0.5, 0.6, 0.8, 0.9)] + [dict(h=x) for x in (1.2, 1.5, 2.0)]),
                   ('L', [{}] + [dict(c=x) for x in (0.5, 0.6, 0.8, 0.9)] + [dict(l=x) for x in (0.80, 0.85, 0.95)])):
    for k in sets:
        p = dict(h=H0, l=L0, c=C0); p.update(k)
        r0, r1 = chosen_commission(tier, 0.0, **p)[0], chosen_commission(tier, 1.0, **p)[0]
        rows.append((r0, r1, val(tier + 'A', 1, 'piI', r=r1, **p) / val(tier + 'A', 0, 'piI', r=r0, **p)))
rows = np.array(rows)
print('  Table A6: commission at 0 from %.2f to %.2f, at 1 from %.2f to %.2f; incumbent profit at 1 relative to 0 from %.2f to %.2f'
      % (rows[:, 0].min(), rows[:, 0].max(), rows[:, 1].min(), rows[:, 1].max(), rows[:, 2].min(), rows[:, 2].max()))
for r in (0.10, 0.30):
    dOm = lambda x: val('HA', x, 'Om', r=r) - val('HM', x, 'Om', r=r)
    dCS = lambda x: val('HM', x, 'CS', r=r) - val('HA', x, 'CS', r=r)
    ro, rc = roots(dOm), roots(dCS)
    hi = ro[1] if len(ro) > 1 else 1.0
    print('  r = %.2f, high-end tier: OTA prefers agency %.3f to %.3f; rankings differ on a range of width %.2f' % (r, ro[0], hi, hi - max(ro[0], rc[0])))


print('Proposition 3: intensities at which the incumbent has no bookings under the agency contract with a given commission')
for tier, name in (('H', 'high-end'), ('L', 'economy')):
    t1, t0 = cut_threshold(tier), float(no_booking_threshold(tier))
    print('  baseline, %s tier: the OTA gains from the price cut from %s; an equilibrium without bookings for the incumbent exists from %.3f' % (name, 'no intensity' if t1 is None else '%.3f' % t1, t0))
t1 = cut_threshold('L')
for x in (t1 - 1e-6, t1 + 1e-6, 1.0):
    e = eqm('LA', x); f = eqm('LA', x, both=True); m = eqm('LM', x)
    g = lambda d, k: float(d[k])
    print('  economy tier, lambda = %.4f: own price %.4f, incumbent price %s, bookings %.4f and %.4f, profits %.4f and %.4f, CS %.4f, TW %.5f, objective %.5f'
          % (x, g(e, 'pT'), ('%.4f' % g(e, 'pI')) if bool(e['both']) else 'none', g(e, 'DT'), g(e, 'DI'), g(e, 'piR'), g(e, 'piI'), g(e, 'CS'), g(e, 'TW'), g(e, 'Om')))
    print('      first-order solution: prices %.4f and %.4f, incumbent bookings %.4f, objective %.5f; merchant: CS %.4f, objective %.5f, TW %.5f' % (g(f, 'pT'), g(f, 'pI'), g(f, 'DI'), g(f, 'Om'), g(m, 'CS'), g(m, 'Om'), g(m, 'TW')))
print('  unit cost of the own room in the economy tier: %.4f; OTA objective with only its own hotel at lambda = 1: high-end %.4f, economy %.4f'
      % (C0 * L0**2 / 2, float(alone('H', 1.0)['Om']), float(alone('L', 1.0)['Om'])))
e0, e1 = eqm('LA', 0.0), eqm('LA', 1.0)
print('  economy tier from 0 to 1: consumer surplus %+.0f percent, total bookings %.3f to %.3f' % (pct(e0['CS'], e1['CS']), float(e0['DT'] + e0['DI']), float(e1['DT'] + e1['DI'])))
for name, k in [('r = 0.25', dict(r=0.25)), ('r = 0.30', dict(r=0.30)), ('c = 0.8', dict(c=0.8)), ('c = 0.9', dict(c=0.9)), ('l = 0.85', dict(l=0.85)), ('l = 0.95', dict(l=0.95))]:
    print('  %-9s price cut from: high-end %s, economy %s; equilibrium without incumbent bookings from: high-end %.3f, economy %.3f'
          % (name, cut_threshold('H', **k), cut_threshold('L', **k), no_booking_threshold('H', **k), no_booking_threshold('L', **k)))
for c in (0.92, 0.95):
    print('  Proposition 6, c = %.2f: price cut in the high-end tier from %s' % (c, cut_threshold('H', c=c)))
print('  consumer surplus, merchant minus own hotel only, relative to merchant: high-end %.4f, economy %.4f'
      % (1 - float(alone('H', 0.5)['CS'] / eqm('HM', 0.5)['CS']), 1 - float(alone('L', 0.5)['CS'] / eqm('LM', 0.5)['CS'])))
print('Section 5: the OTA lists the incumbent')
for tier in 'HL':
    for x in (0.0, 1.0):
        r = chosen_commission(tier, x)[0]
        print('  %s tier, lambda = %.0f: objective at the chosen commission %.4f, with only its own hotel %.4f' % (tier, x, float(eqm(tier + 'A', x, r=r)['Om']), float(alone(tier, x)['Om'])))
print('  bounds on c in Section 5: 2/(1+h) = %.3f, 2/(1+l) = %.3f' % (2 / (1 + H0), 2 / (1 + L0)))
