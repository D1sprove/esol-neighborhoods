"""Generate figures from the experiment's own output tables."""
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
    ax.set(xticks=[-.02,-.01,0,.01,.02], xlim=(-.023,.029), ylim=(-.5,3.5),
           xlabel='MAE(A) − MAE(B)   /   logS', yticks=[3,2,1,0],
           yticklabels=['ESOL · molecule','ESOL · scaffold','AqSolDB · molecule','AqSolDB · scaffold'])
    for i, data in enumerate([es, ex]):
        for j, key in enumerate(['molecule', 'scaffold']):
            r = data.loc[key]
            y = 3 - 2*i - j
            c = [TEAL, GOLD][j]
            ax.plot([r.q025, r.q975], [y, y], lw=2, color=c, marker='|', ms=10)
            ax.plot(r.estimate, y, marker=['o','s'][j], ms=8, color=c)
            ax.text(.030, y, f'{r.estimate:+.4f}', va='center', ha='left', color=c, weight='bold')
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



def frequency():
    c = pd.read_csv(OUT/'weight_curve.csv').query("split == 'scaffold'")
    d = pd.read_csv(OUT/'external_samples.csv')
    z = pd.read_csv(OUT/'weight_summary.csv').query("split=='scaffold' and dataset=='ESOL'").iloc[0]
    f,(a,b)=plt.subplots(1,2,figsize=(8.52,3.33),sharey=True,
                         gridspec_kw={'width_ratios':[1,1.14]})
    f.subplots_adjust(left=.109,right=.986,top=.828,bottom=.23,wspace=.105)
    for ax in (a,b):
        ax.set_ylim(-.009,.019)
        ax.axhline(0,color=NAVY,lw=.9)
        ax.grid(axis='y',color=LIGHT)
    a.set_title('Weight sensitivity',weight='bold',color=NAVY,fontsize=11)
    b.set_title('AqSolDB · 20 samples of 2,000',weight='bold',color=NAVY,fontsize=11)
    for key,col,style in [('ESOL',GOLD,'--'),('AqSolDB',TEAL,'-')]:
        x=c[c.dataset==key]
        a.plot(x.alpha,x.gain,style,color=col,lw=2.2,label=key)
    root=z.first_crossing
    a.plot(root,0,'o',ms=5,color=NAVY)
    a.annotate(f'{root:.3f}',(root,0),xytext=(.49,.0030),
               arrowprops=dict(arrowstyle='-',color=NAVY),fontsize=10)
    a.set(ylabel='MAE(A) − MAE(B)',xlabel=r'Scaffold weight exponent  $\alpha$',
          xlim=(-.02,1.02),xticks=[0,.25,.50,.75,1])
    a.legend(loc='upper left',frameon=False,fontsize=9,ncol=2,columnspacing=.9)
    x=np.arange(1,len(d)+1)
    b.vlines(x,d.macro_gain,d.gain,color='#94A9B8',lw=1.5)
    b.plot(x,d.gain,'o',ms=4,color=TEAL,label='Molecule')
    b.plot(x,d.macro_gain,'s',ms=3.8,color=GOLD,label='Scaffold')
    b.legend(loc='lower right',frameon=False,fontsize=9,ncol=2,columnspacing=1)
    b.set(xlim=(.2,20.8),xticks=[1,5,10,15,20],xlabel='Sample index (seeds 1729–1748)')
    f.savefig(OUT/'frequency.png',dpi=230)
    plt.close(f)


def engineering():
    s=pd.read_csv(OUT/'fair_summary.csv').sort_values(['workers','method'])
    f,ax=plt.subplots(figsize=(8.45,2.98))
    f.subplots_adjust(left=.106,right=.983,top=.825,bottom=.197)
    x=np.arange(len(s))
    for k,col,shift,title in [('separate',NAVY,-.178,'Two scans'),('AB',TEAL,.178,'Shared scan')]:
        ax.bar(x+shift,s[k],width=.34,color=col,label=title)
        for j,num in enumerate(s[k]):
            ax.text(j+shift,num+.10,f'{num:.2f}',color=col,fontsize=9.4,ha='center')
    ax.set(xticks=x,xticklabels=[str(n)+'  /  '+method for n,method in zip(s.workers,s.method)],
           ylabel='Batch time (s)',ylim=(0,s[['AB','separate']].max().max()*1.2))
    ax.grid(axis='y',color=LIGHT)
    ax.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,.98),fontsize=10)
    ax.text(0,1.05,'Workers  /  selector',transform=ax.transAxes,weight='bold')
    f.savefig(OUT/'fair.png',dpi=225)
    plt.close(f)
    d=pd.read_csv(OUT/'union_packets.csv')
    f,(a,b)=plt.subplots(1,2,figsize=(8.4,3.1))
    f.subplots_adjust(left=.095,right=.986,top=.80,bottom=.25,wspace=.25)
    for key,col,marker in [('shuffled',TEAL,'o'),('grouped',GOLD,'s')]:
        x=d[d.layout==key].sort_values('block')
        for ax,m in [(a,'mean_shared'),(b,'saved_pct')]:
            ax.plot(range(4),x[m],color=col,marker=marker,label=key.capitalize(),
                    linestyle='-' if key=='shuffled' else '--',lw=2,ms=6)
            ax.grid(axis='y',color=LIGHT)
            ax.set(xticks=range(4),xticklabels=[f'{n:,}' for n in x.block],xlabel='Block size',xlim=(-.17,3.17))
    a.set_ylim(1.5,5.2)
    b.set_ylim(18,47)
    a.set_title('Mean shared hits per packet',color=NAVY,fontsize=11,weight='bold')
    b.set_title('Bytes saved vs. two lists (%)',color=NAVY,fontsize=11,weight='bold')
    a.legend(loc='lower right',ncol=1,frameon=False,fontsize=9.5)
    f.savefig(OUT/'packets.png',dpi=225)
    plt.close(f)


if __name__ == '__main__':
    intervals()
    scaling()
    frequency()
    engineering()


