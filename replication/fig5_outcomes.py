# -*- coding: utf-8 -*-
"""Fig. 5: profits, consumer surplus and total welfare at the baseline with a given commission.

Run:  python3 fig5_outcomes.py      (writes ../figures/Fig5.png)
"""
import numpy as np
from model import eqm
from figstyle import plt, BLACK, DARK, MID, XLAB, letter, plot_parts, save

lam = np.linspace(0, 1, 2001)
STYLE = {'HM': (BLACK, '-', 'High-end tier, merchant contract'), 'HA': (BLACK, '--', 'High-end tier, agency contract'),
         'LM': (MID, '-', 'Economy tier, merchant contract'), 'LA': (MID, '--', 'Economy tier, agency contract')}
PANELS = (('piR', 'a', "OTA's profit"), ('piI', 'b', "Incumbent's profit"), ('CS', 'c', 'Consumer surplus'), ('TW', 'd', 'Total welfare'))
fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.75))
fig.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.215, wspace=0.30, hspace=0.42)
for ax, (key, lab, name) in zip(axes.ravel(), PANELS):
    for case, (col, ls, text) in STYLE.items():
        e = eqm(case, lam)
        y = np.asarray(e[key])
        plot_parts(ax, lam, y, e['both'], color=col, ls=ls, label=text)
        if key == 'TW' and case.endswith('A'):
            i = int(np.argmax(y))
            ax.plot([lam[i]], [y[i]], marker='o', ms=3.5, mfc='white', mec=col, mew=0.8, ls='none')
            print('total welfare under %s is highest at %.3f (%.4f; %.4f at 0, %.4f at 1)' % (case, lam[i], y[i], y[0], y[-1]))
    ax.set_xlim(-0.02, 1.02)
    if key in ('piR', 'piI'):
        ax.set_ylim(bottom=0)
    letter(ax, lab, name)
for ax in axes[1]:
    ax.set_xlabel(XLAB)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.54, 0.0), columnspacing=2.0)
save(fig, 'Fig5.png')
