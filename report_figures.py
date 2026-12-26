"""Generate two figures from the experiment's own output tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'results'
TEAL, NAVY, GOLD, LIGHT = '#08766F', '#193D62', '#AE4A16', '#E0E7ED'
plt.rcParams.update({'font.size': 11, 'text.color': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.edgecolor': LIGHT,
                     'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0})


def intervals():
    es = pd.read_csv(OUT/'bootstrap.csv').query("split == 'scaffold'").set_index('weighting')
    ex = pd.read_csv(OUT/'external_resampling.csv').query("split == 'scaffold'").set_index('weight')
    row = pd.read_csv(OUT/'external_summary.csv').set_index('split').loc['scaffold']
    ex['estimate'] = pd.Series({'molecule':row.gain, 'scaffold':row.macro_gain})
    ex = ex.rename(columns={'p025':'q025','p975':'q975'})
    fig, ax = plt.subplots(figsize=(8.2, 2.64))
    fig.subplots_adjust(left=.275, right=.88, top=.865, bottom=.255)
    ax.axvline(0, color=NAVY, ls='--', lw=1)
    ax.axhline(1.5, color=LIGHT, lw=1)
    ax.grid(axis='x', color=LIGHT)
    ax.set(xticks=[-.02,-.01,0,.01,.02], xlim=(-.023,.024), ylim=(-.5,3.5),
           xlabel='MAE(A) − MAE(B)   /   logS', yticks=[3,2,1,0],
           yticklabels=['ESOL · molecule','ESOL · scaffold','AqSolDB · molecule','AqSolDB · scaffold'])
    for i, data in enumerate([es, ex]):
        for j, key in enumerate(['molecule', 'scaffold']):
            r = data.loc[key]
            y = 3 - 2*i - j
            c = [TEAL, GOLD][j]
            ax.plot([r.q025, r.q975], [y, y], lw=2, color=c, marker='|', ms=10)
            ax.plot(r.estimate, y, marker=['o','s'][j], ms=8, color=c)
            ax.text(.025, y, f'{r.estimate:+.4f}', va='center', ha='left', color=c, weight='bold')
    ax.text(-.014,3.65,'A lower',ha='center',weight='bold')
    ax.text(.014,3.65,'B lower',ha='center',weight='bold')
    fig.savefig(OUT/'group_ranges.png',dpi=210)
    plt.close(fig)


def scaling():
    block = pd.read_csv(OUT/'scale_results.csv').query(
        "library == 100000 and method == 'block'").sort_values('block')
    runs = pd.read_csv(OUT/'parallel_scan.csv')
    repeat = runs.query("phase == 'repeat'").groupby('workers').seconds
    startup = runs.query("phase == 'startup'").sort_values('workers')
    fig, (a,b) = plt.subplots(1,2,figsize=(8.2,3.05))
    fig.subplots_adjust(left=.095,right=.98,top=.82,bottom=.235,wspace=.32)
    a.set_title('Local candidates (thousands)',weight='bold',fontsize=11,pad=12,color=NAVY)
    a.bar(range(4),block.local_candidates/1000,color=TEAL,width=.58)
    a.set(xticks=range(4), xticklabels=[f'{i:,}' for i in block.block],
          xlabel='Block size',ylim=(0,151),yticks=[0,40,80,120])
    for i,v in enumerate(block.local_candidates):
        a.text(i,v/1000+4,f'{v/1000:.2f}',ha='center',fontsize=10)
    b.set_title('Partitioned file scan (seconds)',weight='bold',fontsize=11,pad=12,color=NAVY)
    x=np.arange(len(startup))
    b.bar(x-.19,startup.seconds,width=.36,color='#8FA7BB',label='First batch')
    b.bar(x+.19,repeat.median(),width=.36,color=NAVY,label='Repeat median')
    b.vlines(x+.19,repeat.min(),repeat.max(),color=GOLD,lw=2.5)
    b.set(xticks=x,xticklabels=startup.workers,xlabel='Worker processes',
          ylim=(0,1.95),yticks=[0,.5,1,1.5])
    b.legend(frameon=False,fontsize=9,loc='upper right')
    for ax in (a,b):
        ax.grid(axis='y',color=LIGHT)
        ax.xaxis.labelpad=7
    fig.savefig(OUT/'scaling.png',dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    intervals()
    scaling()

