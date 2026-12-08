# -*- coding: utf-8 -*-
"""Fig. 2: retail prices against the dual-purpose intensity at the baseline.

Run:  python3 fig2_prices.py      (writes ../figures/Fig2.png)
"""
import numpy as np
from model import eqm, H0, L0, C0
from figstyle import plt, BLACK, DARK, MID, XLAB, NOTE, letter, plot_parts, save

lam = np.linspace(0, 1, 2001)
fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.9))
fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.31, wspace=0.27)
for ax, tier, q, lab, name in ((axes[0], 'H', H0, 'a', 'High-end tier'), (axes[1], 'L', L0, 'b', 'Economy tier')):
    M, A = eqm(tier + 'M', lam), eqm(tier + 'A', lam)
    ax.plot(lam, M['pT'], color=BLACK, ls='-', label="OTA's own hotel, merchant contract")
    ax.plot(lam, M['pI'], color=MID, ls='-', label='Incumbent, merchant contract')
    # the price of the own hotel falls to its level under the merchant contract where the incumbent stops having bookings
    plot_parts(ax, lam, A['pT'], A['both'], color=BLACK, ls='--', label="OTA's own hotel, agency contract")
    ax.plot(lam, A['pI'], color=MID, ls='--', label='Incumbent, agency contract')     # ends where the incumbent has no bookings
    w, cost = float(M['w'][0]), C0 * q**2 / 2
    for y, text in ((w, 'wholesale rate'), (cost, 'unit cost of own room')):
        ax.axhline(y, color=DARK, lw=0.6, ls=':')
        ax.text(0.01, y - 0.006, text, fontsize=NOTE, color=DARK, ha='left', va='top')
    lo = min(w, cost) - 0.05
    ax.set_ylim(lo, float(max(M['pT'][0], M['pI'][0])) + 0.03)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(XLAB)
    letter(ax, lab, name)
axes[0].set_ylabel('Retail price')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.535, 0.0), columnspacing=2.0)
save(fig, 'Fig2.png')
