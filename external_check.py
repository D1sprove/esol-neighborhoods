"""AqSolDB full refit, equal-size resampling and scaffold frequency diagnostics."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from run import (CSV, SHA, URL, SEEDS, PRIMARY, features, make_folds,
                 loo_residual, predict)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
REV = "8e02b548fd9a78778ff89a5aa9a460d1a289cc3a"
UPSTREAM = f"https://raw.githubusercontent.com/mcsorkun/AqSolDB/{REV}/"
SOURCES = {
    "data_curated.csv": (
        UPSTREAM + "results/data_curated.csv",
        "363a42a4e4ea8e6039758146d34efdd95cde2da81c665316cacc1869e0a805ed"),
    "dataset-G.csv": (
        UPSTREAM + "data/dataset-G.csv",
        "e3b80a24edb5528fe3a7c4a808b26045804c73680183f43c21afbec905158071"),
    CSV.name: (URL, SHA),
}
SAMPLE = 2000
SAMPLE_SEEDS = range(1729, 1749)
METHODS = ["base", "scaled", "diverse", "consensus"]


def verified(name):
    src, sha = SOURCES[name]
    file = DATA / name
    if file.exists():
        raw = file.read_bytes()
    else:
        print("Downloading", name, flush=True)
        with urllib.request.urlopen(src, timeout=120) as resp:
            raw = resp.read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected checksum: {name}")
    if not file.exists():
        file.write_bytes(raw)
    return file


def identity(mol):
    # Canonical, non-isomeric SMILES plus the connectivity layer of Standard InChIKey.
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    key = Chem.MolToInchiKey(mol)
    return smiles, key.split("-")[0] if key else ""


def load():
    full = pd.read_csv(verified("data_curated.csv"),
                       usecols=["ID", "SMILES", "InChIKey", "Solubility"])
    source_g = pd.read_csv(verified("dataset-G.csv"), usecols=["SMILES", "InChIKey"])
    esol = pd.read_csv(verified(CSV.name), usecols=["smiles"])
    if (len(full), len(source_g), len(esol)) != (9982, 1144, 1128):
        raise ValueError("Unexpected source row counts")
    blocked_smi = set()
    blocked_keys = {k.split("-")[0] for k in source_g.InChIKey}
    for smi in [*source_g.SMILES, *esol.smiles]:
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            raise ValueError("Could not read a compound on the exclusion list")
        s, key = identity(mol)
        blocked_smi.add(s)
        if key:
            blocked_keys.add(key)

    totals = Counter()
    keep = []
    for row in full.itertuples(index=False):
        if not np.isfinite(row.Solubility):
            totals["nonfinite"] += 1
            continue
        if "." in row.SMILES:
            totals["multicomponent"] += 1
            continue
        mol = Chem.MolFromSmiles(row.SMILES.strip())
        if mol is None:
            totals["parse_failed"] += 1
            continue
        if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            totals["no_carbon"] += 1
            continue
        s, key = identity(mol)
        if not key:
            totals["no_connectivity_key"] += 1
            continue
        if (s in blocked_smi or key in blocked_keys or row.InChIKey.split("-")[0] in blocked_keys
                or row.ID.startswith("G-")):
            totals["overlap_or_G"] += 1
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not scaf:
            totals["acyclic"] += 1
            continue
        keep.append((s, key, scaf, row.Solubility))
    assert sum(totals.values()) + len(keep) == len(full)
    table = pd.DataFrame(keep, columns=["smi", "key", "scaffold", "y"])
    # Preserve a single unit of analysis for each non-isomeric canonical representation.
    pool = table.groupby("smi", as_index=False, sort=True).agg(
        key=("key", "first"), scaffold=("scaffold", "first"), y=("y", "mean"))
    assert set(pool.smi).isdisjoint(blocked_smi) and set(pool.key).isdisjoint(blocked_keys)
    # Remove ambiguous keys altogether, rather than leave duplicate connectivity across folds.
    ambiguous = pool.key.duplicated(keep=False)
    eligible = pool[~ambiguous].reset_index(drop=True)
    d = eligible
    assert d.smi.is_unique and d.key.is_unique
    counts = d.scaffold.value_counts()
    audit = dict(raw=len(full), source_G=len(source_g), esol=len(esol),
                 exclusion_smi=len(blocked_smi), exclusion_key=len(blocked_keys),
                 sequential_exclusions=dict(totals), retained_rows=len(table),
                 collapsed=len(table)-len(pool), ambiguous_connectivity_discarded=int(ambiguous.sum()),
                 eligible=len(eligible), n=len(d), subsample_n=SAMPLE,
                 subsample_seeds=list(SAMPLE_SEEDS),
                 sample_sha256=hashlib.sha256("\n".join(d.smi).encode()).hexdigest(),
                 scaffolds=int(len(counts)), singletons=int((counts == 1).sum()),
                 largest=int(counts.max()), sources_sha256={f:s for f,(_,s) in SOURCES.items()})
    for row in d.itertuples(index=False):
        m = Chem.MolFromSmiles(row.smi)
        assert identity(m)[1] == row.key
        assert MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) == row.scaffold
    return d, audit


def fit_folds(x, y, g, split_types):
    """Store O(n) baseline and training-only residuals per fixed design."""
    designs = []
    for seed in SEEDS:
        folds = make_folds(g, seed)
        np.testing.assert_array_equal(np.bincount(folds['random']), np.bincount(folds['scaffold']))
        for split in split_types:
            fold = folds[split]
            baseline = np.full(len(g), np.nan)
            residuals = np.full((5, len(g)), np.nan)
            for t in range(5):
                train, test = fold != t, fold == t
                if split == 'scaffold':
                    assert set(g[train]).isdisjoint(g[test])
                beta, residuals[t, train] = loo_residual(x[train], y[train])
                baseline[test] = x[test] @ beta
            designs.append((seed, split, fold, baseline, residuals))
    return designs


def evaluate(x, y, g, fps, split_types):
    """Recompute all folds for one dataset. Hold only one query's ranking at a time."""
    designs = fit_folds(x, y, g, split_types)
    errors = np.full((len(designs), len(g), len(METHODS)), np.nan)
    for i, fp in enumerate(fps):
        scores = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps))
        order = np.argsort(-scores, kind="stable")
        for r, (_, _, fold, baseline, residuals) in enumerate(designs):
            t = fold[i]
            ordinary, diverse, seen = [], [], set()
            for j in order:
                if fold[j] == t:
                    continue
                hit = (-scores[j], j)
                if len(ordinary) < PRIMARY:
                    ordinary.append(hit)
                if g[j] not in seen:
                    diverse.append(hit)
                    seen.add(g[j])
                if len(diverse) == PRIMARY:
                    break
            assert len(ordinary) == len(diverse) == PRIMARY
            h = predict(ordinary, diverse, residuals[t], y, baseline[i])
            errors[r, i] = [abs(h[key]-y[i]) for key in METHODS]
    assert np.isfinite(errors).all()
    metrics, groups = [], []
    for (seed, split, fold, _, _), values in zip(designs, errors):
        err = pd.DataFrame(values, columns=METHODS)
        avg = err.mean()
        by_group = err.groupby(g).mean()
        macro = by_group.mean()
        item = dict(split=split, seed=seed, n=len(g),
                    logical_pairs=int(len(g)**2 - (np.bincount(fold)**2).sum()))
        for m in METHODS:
            item[m] = avg[m]
            item["macro_"+m] = macro[m]
        item.update(gain=avg.scaled-avg.diverse, macro_gain=macro.scaled-macro.diverse)
        metrics.append(item)
        groups.append(by_group[['scaled','diverse']].assign(split=split))
    grouped = pd.concat(groups).rename_axis('scaffold').reset_index()
    grouped = grouped.groupby(['split','scaffold'])[['scaled','diverse']].mean().reset_index()
    grouped['n'] = grouped.scaffold.map(pd.Series(g).value_counts())
    grouped['gain'] = grouped.scaled - grouped.diverse
    grouped['net'] = grouped.gain * grouped.n * len(SEEDS)
    return pd.DataFrame(metrics), grouped


def summarize_metrics(metrics):
    cols = ['base','scaled','diverse','consensus','gain','macro_scaled','macro_diverse','macro_gain']
    grouped = metrics.groupby("split")
    summary = grouped[cols].mean()
    for prefix in ('', 'macro_'):
        summary[prefix+'rounds_favoring_B'] = metrics[prefix+'gain'].gt(0).groupby(metrics.split).sum()
    return summary


def report_full(metrics, grouped):
    metrics.to_csv(OUT/'external_metrics.csv', index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(OUT/'external_summary.csv')
    print(summary.to_string(), flush=True)
    subsets, uncertainty = [], []
    names = {'benzene': 'c1ccccc1', 'biphenyl': 'c1ccc(-c2ccccc2)cc1'}
    for split, part in grouped.groupby('split'):
        n, gain, net = (part[col].to_numpy() for col in ('n','gain','net'))
        assert n.sum() == 5477 and len(part) == 1563
        np.testing.assert_allclose([np.average(gain,weights=n), gain.mean()],
            summary.loc[split,['gain','macro_gain']].to_numpy(dtype=float), atol=1e-10, rtol=0)
        for name in ['benzene', 'biphenyl', 'other']:
            sub = part[part.scaffold == names[name]] if name in names else part[~part.scaffold.isin(names.values())]
            subsets.append(dict(split=split, scaffold=name, n=sub.n.sum(), net=sub.net.sum(),
                                gain=np.average(sub.gain, weights=sub.n)))
        # Resample complete scaffolds and all repeated predictions in each scaffold.
        rng = np.random.default_rng(76)
        micro_samples, macro_samples = [], []
        for _ in range(100):
            idx = rng.integers(0, len(part), size=(200,len(part)))
            micro_samples.append(net[idx].sum(1)/(len(SEEDS)*n[idx].sum(1)))
            macro_samples.append(gain[idx].mean(1))
        for name, samples in (('molecule',micro_samples), ('scaffold',macro_samples)):
            lo, hi = np.quantile(np.concatenate(samples), [.025,.975])
            uncertainty.append(dict(split=split, weight=name, draws=20000, seed=76, p025=lo, p975=hi))
    pd.DataFrame(uncertainty).to_csv(OUT/'external_resampling.csv', index=False)
    pd.DataFrame(subsets).to_csv(OUT/'external_groups.csv', index=False)
    np.testing.assert_allclose(summary.loc[['random','scaffold'],['gain','macro_gain']],
        [[-.05076339654,-.00430742324],[.01305443133,.00286184631]], atol=1e-8, rtol=0)


def esol_groups():
    """Read only the ESOL predictions from run.py, no refitting for this decomposition."""
    m = pd.read_csv(OUT/'molecules.csv', keep_default_na=False)
    p = pd.read_csv(OUT/'predictions.csv', usecols=['split','seed','id','y','scaled','diverse'])
    assert len(m)==801 and len(p)==2*len(SEEDS)*len(m)
    assert not p.duplicated(['split','seed','id']).any()
    p['scaffold'] = p.id.map(m.set_index('id').scaffold)
    assert p.scaffold.notna().all()
    for model in ['scaled','diverse']:
        p[model] = (p[model]-p.y).abs()
    g = p.groupby(['split','scaffold'])[['scaled','diverse']].mean().reset_index()
    g['gain'] = g.scaled - g.diverse
    g['n'] = g.scaffold.map(m.scaffold.value_counts())
    return g


def profile(part, dataset, split):
    """Interpolate between equal scaffold weight and equal molecule weight."""
    n = part.n.to_numpy(dtype=float)
    d = part.gain.to_numpy(dtype=float)
    def value(a):
        return np.average(d, weights=n**a)
    grid = np.linspace(0., 1., 101)
    vals = np.array([value(a) for a in grid])
    roots = []
    for i, v in enumerate(vals):
        if v == 0:
            roots.append(grid[i])
        elif i and v*vals[i-1] < 0:
            left, right = grid[i-1], grid[i]
            for _ in range(45):
                mid = (left+right)/2
                if value(mid)*vals[i-1] > 0:
                    left = mid
                else:
                    right = mid
            roots.append((left+right)/2)
    cov = ((n-n.mean())*(d-d.mean())).mean()
    np.testing.assert_allclose(vals[-1]-vals[0], cov/n.mean(), atol=1e-12, rtol=0)
    stats = dict(dataset=dataset, split=split, n=int(n.sum()), groups=len(n),
                 gain=vals[-1], macro_gain=vals[0], gap=vals[-1]-vals[0],
                 covariance=cov, mean_group_size=n.mean(), crossings=len(roots),
                 first_crossing=roots[0] if roots else np.nan,
                 grid_min=vals.min(), grid_max=vals.max())
    curve = [dict(dataset=dataset,split=split,alpha=round(a,2),gain=v) for a,v in zip(grid,vals)]
    return stats, curve


def frequency(aq):
    rows, stats, curves = [], [], []
    for dataset, by_group in [('ESOL', esol_groups()), ('AqSolDB', aq)]:
        for split, p in by_group.groupby('split'):
            vals, curve = profile(p,dataset,split)
            stats.append(vals)
            curves.extend(curve)
            n = p.n
            for name, mask in [('1', n==1), ('2-5', n.between(2,5)), ('6-20', n.between(6,20)),
                               ('21+', n>=21), ('2+', n>=2), ('all', n>=1)]:
                t = p[mask]
                x = dict(dataset=dataset, split=split, band=name, groups=len(t), n=t.n.sum(),
                         molecule_share=t.n.sum()/n.sum(), scaffold_share=len(t)/len(n))
                for col in ['scaled','diverse','gain']:
                    x[col] = np.average(t[col],weights=t.n)
                    x['macro_'+col] = t[col].mean()
                x['contribution'] = x['gain']*x['molecule_share']
                x['macro_contribution'] = x['macro_gain']*x['scaffold_share']
                rows.append(x)
            assert sum(t['n'] for t in rows[-6:-2]) == n.sum()
            assert sum(t['groups'] for t in rows[-6:-2]) == len(p)
            for key,delta in [('contribution','gain'),('macro_contribution','macro_gain')]:
                np.testing.assert_allclose(sum(t[key] for t in rows[-6:-2]),vals[delta],atol=1e-12)
    pd.DataFrame(rows).to_csv(OUT/'frequency_strata.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'weight_summary.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'weight_curve.csv',index=False)
    print(pd.DataFrame(stats).to_string(index=False),flush=True)


def smaller_sets(d, x, fps):
    """Each equal-sized sample is independently refit, using the same five split seeds."""
    records = []
    for seed in SAMPLE_SEEDS:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(d), size=SAMPLE, replace=False))
        sub = d.iloc[idx]
        m, _ = evaluate(x[idx],sub.y.to_numpy(),sub.scaffold.to_numpy(),[fps[i] for i in idx],['scaffold'])
        z = summarize_metrics(m).loc['scaffold']
        counts = sub.scaffold.value_counts()
        digest = hashlib.sha256('\n'.join(sub.smi).encode()).hexdigest()
        item = dict(sample_seed=seed, n=len(idx), groups=len(counts), singletons=int((counts==1).sum()),
                    scaled=z.scaled, diverse=z.diverse, gain=z.gain, macro_scaled=z.macro_scaled,
                    macro_diverse=z.macro_diverse, macro_gain=z.macro_gain,
                    rounds_favoring_B=int(z.rounds_favoring_B),
                    macro_rounds_favoring_B=int(z.macro_rounds_favoring_B),
                    flip=int(z.gain*z.macro_gain<0), attenuated=int(z.macro_gain<z.gain),
                    sample_sha256=digest)
        records.append(item)
        print('AqSolDB',seed,'gain',z.gain,'macro_gain',z.macro_gain,flush=True)
    samples = pd.DataFrame(records)
    samples.to_csv(OUT/'external_samples.csv',index=False)
    assert samples.sample_sha256.nunique() == len(SAMPLE_SEEDS)
    assert samples.iloc[0].sample_sha256 == '4d58cb0dd425806a8ad9941fab3bf255e68f4ea2111d5787d4111d8108a99c50'
    np.testing.assert_allclose(samples.loc[0,['gain','macro_gain']].to_numpy(dtype=float),
                               [.00225006515,-.00237156925],atol=1e-8,rtol=0)
    assert (samples.gain>0).all() and samples.flip.sum()==5 and samples.attenuated.sum()==19


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not all((OUT/name).exists() for name in ('molecules.csv','predictions.csv')):
        raise FileNotFoundError('Run python run.py first to prepare the ESOL part.')
    with rdBase.BlockLogs():
        d, audit = load()
        assert len(d)==5477 and audit['scaffolds']==1563
        (OUT/'external_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
        print('AqSolDB full set',len(d),flush=True)
        x, fps = features(d)
        full, groups = evaluate(x,d.y.to_numpy(),d.scaffold.to_numpy(),fps,['random','scaffold'])
        report_full(full, groups)
        frequency(groups)
        smaller_sets(d, x, fps)
    print('PASS: full retraining, frequency profiles, legacy subsample and 20 matched-size refits.')


