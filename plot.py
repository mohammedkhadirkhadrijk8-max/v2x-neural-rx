"""Render exact 95% intervals from the paired GPU trials."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import summarize

results = summarize(pd.read_csv('gpu.csv'))
fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
for ax, (v, group) in zip(axes, results.groupby('kmh')):
    for i, (_, row) in enumerate(group.iterrows()):
        y = 100 * row.bler
        color = ['#627184','#00786b','#6342bc'][i]
        ax.errorbar(i, y, yerr=[[y-100*row.lower95],[100*row.upper95-y]], fmt='o', color=color, capsize=5, markersize=7)
        ax.annotate(f'{y:.3f}%', (i, 100*row.upper95), xytext=(0,9), textcoords='offset points', ha='center', color=color, weight='bold')
    ax.set(xticks=range(3), xticklabels=['Nearest','Linear','Neural'], xlim=(-.5,2.5), ylim=(0,135*group.upper95.max()))
    ax.set_title(f'{v} km/h', loc='left', weight='bold')
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0, pad=7)
axes[0].set_ylabel('Block error rate (%)')
fig.suptitle('Receiver performance at 7 GHz and 10 dB Eb/N₀', weight='bold', fontsize=16)
fig.text(.5,.04,'Independent vertical scales   •   Exact 95% intervals   •   Same received blocks for all receivers',ha='center')
fig.tight_layout(rect=(0,.09,1,.93))
fig.savefig('benchmark.png',dpi=180)
