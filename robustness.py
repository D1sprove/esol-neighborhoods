"""Scaffold contributions, cluster resampling, refits and fingerprint sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from run import OUT, PRIMARY, SEEDS, features, make_folds, loo_residual, predict

BENZENE = 'c1ccccc1'
BIPHENYL = 'c1ccc(-c2ccccc2)cc1'
BOOTSTRAPS = 20000


def decompose(d, p):
    p = p.assign(g=p.id.map(d.scaffold), A=(p.y-p.scaled).abs(), B=(p.y-p.diverse).abs())
    p['delta'] = p.A - p.B
    p['stratum'] = np.select([p.g == BENZENE, p.g == BIPHENYL],
                             ['benzene', 'biphenyl'], default='remaining')
    groups, blocks, ranges = [], [], []
    for split, z in p.groupby('split'):
        g = z.groupby('g', sort=True).agg(n=('id','nunique'), records=('id','size'),
                a=('A','mean'), b=('B','mean'), gain=('delta','mean'), net=('delta','sum'))
        assert (g.records == len(SEEDS)*g.n).all()
        assert np.isclose(g.net.sum(), z.delta.sum())
        g['positive_fraction'] = g.net.clip(lower=0) / g.net.clip(lower=0).sum()
        g['net_ratio'] = g.net / g.net.sum()
        groups.append(g.reset_index().rename(columns={'g':'scaffold'}).assign(split=split))
        for name, t in list(z.groupby('stratum')) + [('all',z)]:
            series = t.groupby('seed').delta.mean()
            blocks.append(dict(split=split, group=name, molecules=t.id.nunique(), records=len(t),
                a=t.A.mean(), b=t.B.mean(), gain=t.delta.mean(), net=t.delta.sum(),
                min_gain=series.min(), max_gain=series.max(), wins=int((series>0).sum())))
        # Uniformly resample entire scaffolds. Every repeat of each molecule travels together.
        idx = np.random.default_rng(76).integers(0,len(g),(BOOTSTRAPS,len(g)))
        mic = g.net.to_numpy()[idx].sum(1)/g.records.to_numpy()[idx].sum(1)
        mac = g.gain.to_numpy()[idx].mean(1)
        for weighting, point, x in [('molecule',z.delta.mean(),mic), ('scaffold',g.gain.mean(),mac)]:
            lo, hi = np.quantile(x,[.025,.975])
            ranges.append(dict(split=split, weighting=weighting, estimate=point, q025=lo, q975=hi,
                               n_draws=len(x), seed=76))
    pd.concat(groups).sort_values(['split','net'],ascending=[True,False]).to_csv(
        OUT/'scaffold_net.csv',index=False)
    pd.DataFrame(blocks).to_csv(OUT/'strata.csv',index=False)
    pd.DataFrame(ranges).to_csv(OUT/'bootstrap.csv',index=False)
    p.groupby(['split','seed','stratum']).delta.agg(['size','mean','sum']).to_csv(OUT/'strata_by_seed.csv')


def fold_estimates(d, p, radius, omit):
    # A dense reference ranking is used only for this 801-molecule sensitivity analysis.
    x, fps = features(d)
    if radius != 2:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius,fpSize=2048)
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smi]
    groups, y = d.scaffold.to_numpy(), d.y.to_numpy()
    sims = np.array([DataStructs.BulkTanimotoSimilarity(q,fps) for q in fps])
    rank = np.argsort(-sims, axis=1, kind='stable')
    for seed in SEEDS:
        for split, fold in make_folds(groups,seed).items():
            pred = np.zeros((len(d),2))
            for t in range(5):
                tr, te = np.where(fold!=t)[0], np.where(fold==t)[0]
                if split == 'scaffold':
                    assert not set(groups[tr]) & set(groups[te])
                beta, loo = loo_residual(x[tr],y[tr])
                rr = np.full(len(d),np.nan)
                rr[tr] = loo
                for i in te:
                    ordinary, diverse, seen = [], [], set()
                    for j in rank[i]:
                        if fold[j] == t:
                            continue
                        pair = (-sims[i,j],j)
                        if len(ordinary)<PRIMARY:
                            ordinary.append(pair)
                        if groups[j] in seen:
                            continue
                        seen.add(groups[j])
                        diverse.append(pair)
                        if len(diverse)==PRIMARY:
                            break
                    z = predict(ordinary,diverse,rr,y,x[i]@beta)
                    pred[i] = [z['scaled'],z['diverse']]
            if omit=='none' and radius==2:
                orig=p[(p.seed==seed)&(p.split==split)].sort_values('id')
                np.testing.assert_allclose(pred,orig[['scaled','diverse']],rtol=0,atol=1e-8)
            e = abs(pred-y[:,None])
            a,b = e.mean(0)
            yield dict(omitted=omit, radius=radius, split=split, seed=seed, n=len(d),
                       mae_a=a, mae_b=b, gain=a-b,
                       macro_gain=pd.Series(e[:,0]-e[:,1]).groupby(groups).mean().mean())


def main():
    d = pd.read_csv(OUT/'molecules.csv',keep_default_na=False).set_index('id')
    p = pd.read_csv(OUT/'predictions.csv')
    decompose(d,p)
    rows=[]
    for radius in (1,2,3):
        rows.extend(fold_estimates(d,p,radius,'none'))
    for name,exclude in [('benzene',[BENZENE]), ('biphenyl',[BIPHENYL]), ('both',[BENZENE,BIPHENYL])]:
        rows.extend(fold_estimates(d[~d.scaffold.isin(exclude)],p,2,name))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'refits_by_seed.csv',index=False)
    summary=df.groupby(['omitted','radius','split']).agg(n=('n','first'),mae_a=('mae_a','mean'),
        mae_b=('mae_b','mean'),gain=('gain','mean'),macro_gain=('macro_gain','mean'),
        min_gain=('gain','min'),max_gain=('gain','max'),wins=('gain',lambda x:int((x>0).sum())))
    summary.to_csv(OUT/'refits.csv')
    print(summary.to_string())
    print(pd.read_csv(OUT/'bootstrap.csv').to_string(index=False))


if __name__=='__main__':
    main()

