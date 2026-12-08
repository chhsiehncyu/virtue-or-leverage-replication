# -*- coding: utf-8 -*-
"""Table A7: how often each numerical observation of the paper holds.

The parameter values are h from 1.1 to 2.0 and c from 0.3 to 1.0 in steps of 0.1, l from
0.50 to 0.95 and r from 0.10 to 0.30 in steps of 0.05, restricted to the values that
satisfy the conditions of Section 3. Shares are percentages of these values. With the
commission chosen by the OTA the values are restricted to c < 2/(1+h) in the high-end tier
and c < 2/(1+l) in the economy tier (Section 5).
Run:  python3 table_observations.py    (writes output/table_A7.md)
"""
from pathlib import Path
import numpy as np
from model import eqm, alone, price_cut, no_booking_threshold, admissible, chosen_commission

out = Path(__file__).resolve().parent / 'output'
out.mkdir(exist_ok=True)
HS = np.round(np.arange(1.1, 2.01, 0.1), 2); LS = np.round(np.arange(0.50, 0.96, 0.05), 2)
CS_ = np.round(np.arange(0.3, 1.01, 0.1), 2); RS = (0.10, 0.15, 0.20, 0.25, 0.30)
G = np.linspace(0, 1, 201)
cnt = {}
gain = {'H': 0.0, 'L': 0.0}
first = {'H': [], 'L': []}
low = {'H': 9.9, 'L': 9.9}


def add(key, ok):
    a = cnt.setdefault(key, [0, 0]); a[0] += bool(ok); a[1] += 1


for h in HS:
    for l in LS:
        for c in CS_:
            for r in RS:
                if not admissible(h, l, c, r):
                    continue
                k = dict(h=h, l=l, c=c, r=r)
                E = {s: eqm(s, G, **k) for s in ('HM', 'HA', 'LM', 'LA')}
                g = np.asarray(E['HA']['Om'] - E['LA']['Om']) > 0
                n = int(np.sum(g[1:] != g[:-1]))
                pat = ('H then L' if g[0] else 'L then H') if n == 1 else (('H' if g[0] else 'L') if n == 0 else 'other')
                for name in ('H then L', 'H', 'L', 'L then H', 'other'):
                    add('tier: ' + name, pat == name)
                for t in 'HL':
                    dCS = np.asarray(E[t + 'M']['CS'] - E[t + 'A']['CS']); dOm = np.asarray(E[t + 'A']['Om'] - E[t + 'M']['Om'])
                    add(t + ' CS higher under agency at 0', dCS[0] < 0)
                    add(t + ' CS ranking changes once', int(np.sum((dCS[1:] > 0) != (dCS[:-1] > 0))) == 1)
                    add(t + ' OTA prefers agency at some intensity', np.any(dOm[1:] > 0))
                    add(t + ' OTA prefers merchant at 0', dOm[0] < 0)
                    add(t + ' rankings differ at some intensity', np.any((dOm > 0) & (dCS > 0)))
                    tw = np.asarray(E[t + 'A']['TW']); i = int(np.argmax(tw))
                    idx = np.flatnonzero(dOm > 0)
                    add(t + ' agency preferred on one interval', len(idx) > 0 and np.all(np.diff(idx) == 1))
                    add(t + ' both hotels booked wherever the OTA prefers agency', bool(np.all(np.asarray(E[t + 'A']['both'])[idx])))
                    pr = np.asarray(E[t + 'A']['piR'])
                    add(t + ' OTA profit above its level at 0 at some intensity', np.any(pr[1:] > pr[0]))
                    gain[t] = max(gain[t], float(pr.max() / pr[0] - 1))
                    add(t + ' welfare under agency highest at an interior intensity', 0 < i < len(G) - 1)
                    cut = np.asarray(price_cut(t, G, h, l, c, r))
                    add(t + ' incumbent without bookings at some intensity', cut.any())
                    if cut.any():
                        j = np.flatnonzero(cut)
                        first[t].append(G[j[0]])
                        add(t + ' no bookings on one interval up to one', j[-1] == len(G) - 1 and np.all(np.diff(j) == 1))
                        add(t + ' equilibrium without incumbent bookings exists there', G[j[0]] >= no_booking_threshold(t, h, l, c, r) - 1e-9)

G2 = np.linspace(0, 1, 41)
for tier, grid in (('H', [(h, 0.9, c) for h in HS for c in CS_ if c < 2 / (1 + h)]),
                   ('L', [(1.3, l, c) for l in LS for c in CS_ if c < 2 / (1 + l)])):
    for h, l, c in grid:
        res = [chosen_commission(tier, x, h, l, c) for x in G2]
        rs = np.array([v[0] for v in res])
        E = [eqm(tier + 'A', x, h, l, c, r, both=True) for x, r in zip(G2, rs)]
        margin = min(float(e['Om']) / float(alone(tier, x, h, l, c)['Om']) - 1 for e, x in zip(E, G2))
        low[tier] = min(low[tier], margin)
        add(tier + ' OTA lists the incumbent at every intensity', margin > 0)
        inner = all(v[1] for v in res)
        add(tier + ' chosen commission positive at every intensity', inner)
        if not inner:
            print('chosen commission not positive at every intensity:', tier, h, l, c, [round(float(x), 3) for x, v in zip(G2, res) if not v[1]])
            continue
        M = [eqm(tier + 'M', x, h, l, c) for x in G2]
        up = lambda key: all(float(b[key]) > float(a[key]) for a, b in zip(E[:-1], E[1:]))
        add(tier + ' chosen commission falls', np.all(np.diff(rs) < 0))
        add(tier + ' incumbent profit rises throughout', up('piI'))
        add(tier + ' welfare under agency rises throughout', up('TW'))
        add(tier + ' OTA prefers agency at every intensity', all(float(e['Om']) > float(m['Om']) for e, m in zip(E, M)))
        add(tier + ' CS higher under merchant at every intensity', all(float(m['CS']) > float(e['CS']) for e, m in zip(E, M)))

pc = lambda key: '%.1f' % (100 * cnt[key][0] / cnt[key][1])
two = [('Given commission', None),
       ('Consumer surplus is higher under the agency contract at $\\lambda = 0$', ' CS higher under agency at 0'),
       ('The ranking of the two contracts by consumer surplus changes once as $\\lambda$ rises', ' CS ranking changes once'),
       ('The OTA\'s objective is higher under the merchant contract at $\\lambda = 0$', ' OTA prefers merchant at 0'),
       ('The OTA\'s objective is higher under the agency contract at some intensity', ' OTA prefers agency at some intensity'),
       ('The intensities at which the OTA prefers the agency contract form one interval', ' agency preferred on one interval'),
       ('At some intensity the OTA prefers the agency contract while consumer surplus is higher under the merchant contract', ' rankings differ at some intensity'),
       ('Total welfare under the agency contract is highest at an interior intensity', ' welfare under agency highest at an interior intensity'),
       ('The OTA\'s profit under the agency contract exceeds its level at $\\lambda = 0$ at some intensity', ' OTA profit above its level at 0 at some intensity'),
       ('The threshold intensity of Proposition 3 is below one, so that the incumbent has no bookings at high intensities', ' incumbent without bookings at some intensity'),
       ('Commission chosen by the OTA', None),
       ('The chosen commission is positive at every intensity', ' chosen commission positive at every intensity'),
       ('The incumbent\'s profit rises with $\\lambda$ throughout', ' incumbent profit rises throughout'),
       ('Total welfare under the agency contract rises with $\\lambda$ throughout', ' welfare under agency rises throughout'),
       ('The OTA\'s objective is higher under the agency contract at every intensity', ' OTA prefers agency at every intensity'),
       ('Consumer surplus is higher under the merchant contract at every intensity', ' CS higher under merchant at every intensity')]
# Properties that the paper proves and that are therefore not rows of the table: both hotels are
# booked wherever the OTA prefers the agency contract (Section 4.3), the intensities at which the
# OTA gains from the price cut form an interval that ends at one and an equilibrium without
# bookings for the incumbent exists there (Proposition 3), and the OTA's objective at the chosen
# commission exceeds its objective when only its own hotel is booked (Proposition 7).
for key in (' both hotels booked wherever the OTA prefers agency', ' no bookings on one interval up to one',
            ' equilibrium without incumbent bookings exists there', ' OTA lists the incumbent at every intensity'):
    assert all(cnt[t + key][0] == cnt[t + key][1] for t in 'HL'), key
rows = ['| Observation | High-end tier | Economy tier |', '|:---|:--|:--|']
for text, key in two:
    rows.append('| %s | %s | %s |' % (text, '' if key is None else pc('H' + key), '' if key is None else pc('L' + key)))
rows += ['| Tier chosen under the agency contract with a given commission | | |',
         '| High-end tier at low intensities, economy tier at high intensities | %s | |' % pc('tier: H then L'),
         '| High-end tier at every intensity | %s | |' % pc('tier: H'),
         '| Economy tier at every intensity | %s | |' % pc('tier: L'),
         '| Economy tier at low intensities, high-end tier at high intensities | %s | |' % pc('tier: L then H'),
         '| Other patterns | %s | |' % pc('tier: other')]
(out / 'table_A7.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print('\n'.join(rows))
print('\nlargest gain of the OTA profit over its level at lambda = 0 (percent): high-end %.2f, economy %.2f' % (100 * gain['H'], 100 * gain['L']))
for t in 'HL':
    print('%s tier: lowest intensity from which the incumbent has no bookings: min %.3f, median %.3f; parameter values %d of %d'
          % (t, min(first[t]), float(np.median(first[t])), len(first[t]), cnt[t + ' incumbent without bookings at some intensity'][1]))
print('chosen commission: falls with lambda wherever positive at every intensity: H %s, L %s' % (pc('H chosen commission falls'), pc('L chosen commission falls')))
print('smallest relative excess of the objective at the chosen commission over the objective with only the own hotel (percent): high-end %.3f, economy %.3f' % (100 * low['H'], 100 * low['L']))
