"""Make plots and validate the fixed inputs and trial design for the extensions."""
import json

import numpy as np
import pandas as pd
from report_figures import plt, TEAL, NAVY, GOLD, LIGHT, OUT


def stability():
    s = pd.read_csv(OUT/'groups_of_5_2031.csv')
    baseline = pd.read_csv(OUT/'reseed_summary.csv').iloc[0]
    g = pd.read_csv(OUT/'grid.csv')
    assert len(s) == 100 and s.original_flip.sum() == 100
    assert len(g) == 18 and (g.gap > 0).all()
    assert g.groupby('dataset').flip.sum().to_dict() == {'ESOL': 7, 'AqSolDB': 4}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.48))
    fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.86, wspace=.39)
    a.set_title('ESOL  /  100 groups of five repeats', fontsize=11, weight='bold', color=NAVY)
    a.hist(s.alpha, bins=np.arange(0, 1.001, .1), color=TEAL, rwidth=.88)
    for val, label, c, ls, ha, gap in [(s.alpha.median(), 'Median', NAVY, '-', 'right', -.025),
                                      (baseline.alpha, 'Original', GOLD, '--', 'left', .014)]:
        a.axvline(val, lw=1.6, ls=ls, color=c)
        a.text(val+gap, .98, f'{label}\n{val:.3f}', va='top', ha=ha,
               transform=a.get_xaxis_transform(), weight='bold', fontsize=9.6, color=c)
    a.set(xlim=(0,1), xlabel='Crossover exponent  α', ylabel='Groups')
    a.set_ylim(0, a.get_ylim()[1]*1.31)
    a.grid(axis='y', color=LIGHT)
    b.set_title('Paired effects  /  18 settings', fontsize=11, weight='bold', color=NAVY)
    b.plot([-.015,.016], [-.015,.016], ls='--', lw=1, color='#748C9E')
    b.axvline(0,color='#ABBBC8',lw=.8)
    b.axhline(0,color='#ABBBC8',lw=.8)
    for dataset, marker, color in [('ESOL','o',GOLD), ('AqSolDB','s',TEAL)]:
        q = g[g.dataset==dataset]
        b.scatter(q.delta_mol, q.delta_scaf, s=37, c=color, marker=marker,
                  edgecolors='white', linewidths=.65, label=dataset, zorder=4)
    b.set(xlim=(-.015,.016),ylim=(-.015,.016),xlabel='Δ  /  equal molecule weights',
          ylabel='Δ  /  equal scaffold weights',xticks=[-.01,0,.01],yticks=[-.01,0,.01])
    b.legend(loc='upper left', frameon=False,fontsize=9.3,handletextpad=.2)
    for ax in (a,b):
        ax.xaxis.labelpad=6
        ax.tick_params(labelsize=10)
    fig.savefig(OUT/'stability.png', dpi=220)
    plt.close(fig)


def transport():
    modes = ['split16','two16','union16','two8','union8']
    labels = ['2 scans / 16', '1 scan / 16', 'Union / 16', '1 scan / 8', 'Union / 8']
    setup = json.loads((OUT/'transport_setup.json').read_text(encoding='utf8'))
    t = pd.read_csv(OUT/'transport_trials.csv')
    s = pd.read_csv(OUT/'transport_summary.csv').set_index('mode').loc[modes]
    assert setup['queries']==128 and setup['query_library_overlap']==0
    assert setup['common_entries']==413 and setup['same_lists']==38
    assert len(t)==50 and (t.verified==128).all() and (t.seconds>0).all()
    assert (t.comparisons == t.scans * 12800000).all()
    assert t.groupby(['mode','position']).size().eq(2).all()
    assert t.groupby(['trial','mode']).size().eq(1).all()
    np.testing.assert_allclose(t.groupby('mode').seconds.median().loc[modes],s.median_s)
    assert (t.groupby('mode').frame_bytes.nunique()==1).all()
    assert s.at['two16','frame_bytes'] > s.at['union16','frame_bytes']
    assert s.at['two8','frame_bytes'] > s.at['union8','frame_bytes']
    u = pd.read_csv(OUT/'union_packets.csv')
    np.testing.assert_array_equal(u.separate8 - u.packed8, 8*u.duplicates)
    np.testing.assert_array_equal(u.packed8, 16*u.packets + 8*u.entries)
    fig,(a,b) = plt.subplots(1,2,figsize=(8.6,3.18))
    fig.subplots_adjust(left=.158,right=.979,top=.83,bottom=.22,wspace=.24)
    a.set_title('Returned bytes  /  KiB',fontsize=11,color=NAVY,weight='bold',pad=9)
    b.set_title('Wall time  /  seconds',fontsize=11,color=NAVY,weight='bold',pad=9)
    colors = [NAVY, '#6386A6', TEAL, '#6386A6', TEAL]
    a.barh(range(5), s.frame_bytes/1024, color=colors, height=.60)
    a.set(yticks=range(5),yticklabels=labels,xlim=(0,s.frame_bytes.max()/1024*1.25))
    b.set(yticks=[],xlim=(0,t.seconds.max()*1.24))
    for i,m in enumerate(modes):
        v = t[t['mode']==m].sort_values('trial').seconds.to_numpy()
        a.text(s.loc[m,'frame_bytes']/1024+2,i,f'{s.loc[m,"frame_bytes"]/1024:.1f}',fontsize=10, va='center')
        b.scatter(v,i+np.linspace(-.19,.19,len(v)),s=13,color=colors[i],alpha=.56)
        b.plot(np.median(v),i,marker='D',ms=7,mec='white',mew=.6,color=GOLD)
        b.text(max(v)+t.seconds.max()*.017,i,f'{np.median(v):.2f}',va='center',fontsize=10)
    for ax in (a,b):
        ax.set_ylim(4.56,-.56)
        ax.tick_params(labelsize=10)
        ax.grid(axis='x',color=LIGHT)
    fig.savefig(OUT/'transport.png',dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    stability()
    transport()
    print('PASS: stability and balanced transport figures.')
