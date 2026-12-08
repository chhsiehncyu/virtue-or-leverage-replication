# -*- coding: utf-8 -*-
"""Common settings for the figures: greyscale lines, serif type, 400 dpi."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLACK, DARK, MID, LIGHT = '#000000', '#555555', '#8a8a8a', '#bdbdbd'
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'lines.linewidth': 1.3, 'legend.frameon': False, 'legend.handlelength': 2.6,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
})
OUT = Path(__file__).resolve().parent.parent / 'figures'
XLAB = r'Dual-purpose intensity $\lambda$'
NOTE = 7.5          # size of text written inside a panel, in points


def letter(ax, s, label=''):
    """Bold panel letter outside the top-left corner, with a short panel label."""
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='right', va='bottom')
    if label:
        ax.text(0.0, 1.04, label, transform=ax.transAxes, fontsize=9, ha='left', va='bottom')


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    print('saved', OUT / name)


def parts(y, both):
    """Splits a curve of the agency contract where the incumbent stops having bookings, so
    that no line joins the two parts. Returns the part with both hotels booked and the part
    in which only the OTA's own hotel is booked."""
    y = np.asarray(y, dtype=float)
    both = np.asarray(both, dtype=bool)
    return np.where(both, y, np.nan), np.where(~both, y, np.nan)


def plot_parts(ax, x, y, both, **kw):
    """Plots a curve of the agency contract in two parts and joins them by a thin dotted
    vertical line at the intensity from which the incumbent has no bookings."""
    y = np.asarray(y, dtype=float)
    both = np.asarray(both, dtype=bool)
    y1, y2 = parts(y, both)
    line, = ax.plot(x, y1, **kw)
    kw2 = {k: v for k, v in kw.items() if k != 'label'}
    ax.plot(x, y2, **kw2)
    if both.any() and (~both).any():
        i = int(np.argmax(~both))
        ax.plot([x[i], x[i]], [y[i - 1], y[i]], color=kw.get('color'), ls=':', lw=0.8)
    return line
