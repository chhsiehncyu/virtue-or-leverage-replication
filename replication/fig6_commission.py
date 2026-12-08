# -*- coding: utf-8 -*-
"""Fig. 6: the commission chosen by the OTA and the incumbent's profit at the baseline.

Run:  python3 fig6_commission.py      (writes ../figures/Fig6.png)
"""
import numpy as np
from model import eqm, chosen_commission, bargained_commission, R0
from figstyle import plt, BLACK, DARK, MID, XLAB, NOTE, letter, save

lam = np.linspace(0, 1, 101)
rH = np.array([chosen_commission('H', x)[0] for x in lam])
rL = np.array([chosen_commission('L', x)[0] for x in lam])
rB = np.array([bargained_commission(x) for x in lam])
fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.3))
fig.subplots_adjust(left=0.09, right=0.985, top=0.915, bottom=0.42, wspace=0.34)

ax = axes[0]
ax.plot(lam, rH, color=BLACK, ls='-', label='Chosen by the OTA, high-end tier')
ax.plot(lam, rL, color=MID, ls='-', label='Chosen by the OTA, economy tier')
ax.plot(lam, rB, color=BLACK, ls=':', label='Bargained, high-end tier')
ax.axhline(R0, color=BLACK, lw=1.0, ls='--', label='Given commission')
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 0.52)
ax.set_xlabel(XLAB); ax.set_ylabel('Commission')
letter(ax, 'a', 'Commission')
ax.legend(loc='upper center', bbox_to_anchor=(0.46, -0.26), ncol=1)

ax = axes[1]
pi = lambda r: np.array([float(eqm('HA', x, r=rr)['piI']) for x, rr in zip(lam, r)])
ax.plot(lam, eqm('HM', lam)['piI'], color=MID, ls='-', label='Merchant contract')
ax.plot(lam, pi(rH), color=BLACK, ls='-', label='Agency contract, commission chosen by the OTA')
ax.plot(lam, pi(rB), color=BLACK, ls=':', label='Agency contract, bargained commission')
ax.plot(lam, eqm('HA', lam)['piI'], color=BLACK, ls='--', label='Agency contract, given commission')
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 0.018)
ax.set_xlabel(XLAB); ax.set_ylabel("Incumbent's profit")
letter(ax, 'b', "Incumbent's profit, high-end tier")
ax.legend(loc='upper center', bbox_to_anchor=(0.46, -0.26), ncol=1)
for name, r in (('chosen, high-end', rH), ('chosen, economy', rL), ('bargained, high-end', rB)):
    print('%-20s commission at 0, 0.5, 1: %.3f %.3f %.3f' % (name, r[0], r[50], r[100]))
print("incumbent's profit, chosen commission: %.4f to %.4f; bargained: %.4f to %.4f" % (pi(rH)[0], pi(rH)[-1], pi(rB)[0], pi(rB)[-1]))
save(fig, 'Fig6.png')
