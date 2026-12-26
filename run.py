"""ESOL: compare ordinary and scaffold-diverse neighborhoods. See README.md."""
from pathlib import Path
import hashlib
import json
import urllib.request
import sys

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
import sklearn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CSV = ROOT / "data" / "delaney-processed.csv"
URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/" + CSV.name
SHA = "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"
TARGET = "measured log solubility in mols per litre"
SEEDS = range(2026, 2031)
KS = (3, 5, 9)
PRIMARY = 5
BLOCK = 128
METHODS = ["base", "knn", "raw", "half", "scaled", "diverse", "consensus", "rf"]


def get_data():
    CSV.parent.mkdir(exist_ok=True)
    if CSV.exists():
        b = CSV.read_bytes()
    else:
        print("Fetching", URL, flush=True)
        with urllib.request.urlopen(URL, timeout=90) as r:
            b = r.read()
    if hashlib.sha256(b).hexdigest() != SHA:
        raise ValueError("Unexpected data version. Check URL and SHA-256 in README.")
    if not CSV.exists():
        CSV.write_bytes(b)
    src = pd.read_csv(CSV, usecols=["smiles", TARGET]).rename(columns={TARGET: "y"})
    assert src.notna().all().all()
    src["smi"] = [Chem.MolToSmiles(Chem.MolFromSmiles(s.strip()), isomericSmiles=True)
                  for s in src.smiles]
    d = src.groupby("smi", as_index=False, sort=True).agg(
        y=("y", "mean"), copies=("y", "size"), ymin=("y", "min"), ymax=("y", "max"))
    d["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(
        mol=Chem.MolFromSmiles(s), includeChirality=False) for s in d.smi]
    stats = dict(raw=len(src), unique=len(d), duplicates=int((d.copies > 1).sum()),
                 conflicting=int((d.ymin != d.ymax).sum()), acyclic=int(d.scaffold.eq("").sum()))
    d = d[d.scaffold.ne("")].reset_index(drop=True)
    d.index.name = "id"
    stats.update(n=len(d), groups=d.scaffold.nunique(),
                 largest=int(d.scaffold.value_counts().iloc[0]),
                 singletons=int(d.scaffold.value_counts().eq(1).sum()),
                 y_min=d.y.min(), y_max=d.y.max(), y_median=d.y.median(),
                 merged_cyclic=int((d.copies > 1).sum()),
                 conflicting_cyclic=int((d.ymin != d.ymax).sum()))
    d.to_csv(OUT / "molecules.csv")
    return d, stats


def features(d):
    mols = [Chem.MolFromSmiles(s) for s in d.smi]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]
    x = np.array([[1., Crippen.MolLogP(m), Descriptors.MolWt(m),
                   Lipinski.NumRotatableBonds(m),
                   sum(a.GetIsAromatic() for a in m.GetAtoms()) / m.GetNumHeavyAtoms()]
                  for m in mols])
    return x, fps


def make_folds(groups, seed):
    """Shuffle whole groups, assigning each to the smallest fold, largest group first.
    Match the random control to the resulting five fold sizes, including the big group.
    """
    g, count = np.unique(groups, return_counts=True)
    r1, r2 = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    big = np.argmax(count)
    order = [big, *r1.permutation(np.delete(np.arange(len(g)), big))]
    loads = np.zeros(5, int)
    f = np.empty(len(groups), int)
    for j in order:
        k = int(loads.argmin())
        f[groups == g[j]] = k
        loads[k] += count[j]
    return {"random": r2.permutation(f), "scaffold": f}


def loo_residual(x, y):
    """PRESS identity for a full-rank design with an intercept (column 0)."""
    q, r = np.linalg.qr(x, mode="reduced")
    assert np.linalg.matrix_rank(r) == x.shape[1]
    beta = np.linalg.solve(r, q.T @ y)
    h = (q*q).sum(1)
    assert h.max() < 1 - 1e-10
    return beta, (y - x @ beta) / (1 - h)


def take(pairs, groups, k, distinct=False):
    # Sort (-similarity, integer ID) so ties are resolved the same way in every block.
    picked, seen = [], set()
    for p in sorted(pairs):
        g = groups[p[1]]
        if distinct and g in seen:
            continue
        picked.append(p)
        seen.add(g)
        if len(picked) == k:
            break
    return picked


def neighbors(query, train, fps, groups, block=BLOCK, k=max(KS)):
    """Blockwise exact scan. Keep only two top-k lists between training blocks."""
    normal, unique = [], []
    for start in range(0, len(train), block):
        ids = train[start:start+block]
        sim = DataStructs.BulkTanimotoSimilarity(fps[query], [fps[i] for i in ids])
        pairs = list(zip((-s for s in sim), ids))
        normal = take(normal + pairs, groups, k)
        unique = take(unique + pairs, groups, k, True)
    assert len(normal) == len(unique) == k
    return normal, unique


def weighted(pairs, z):
    denom = sum(-s for s, _ in pairs)
    return sum(-s*z[j] for s, j in pairs)/denom if denom else 0.


def predict(normal, unique, residual, y, baseline):
    """Two residual estimates. Return to the baseline on sign disagreement."""
    smax = -normal[0][0]
    a = weighted(normal, residual)
    b = weighted(unique, residual)
    agreed = np.sign(a)*min(abs(a), abs(b)) if a*b > 0 else 0.
    return dict(base=baseline, knn=weighted(normal, y) if smax else baseline,
                raw=baseline+a, half=baseline+0.5*a, scaled=baseline+smax*a,
                diverse=baseline+smax*b, consensus=baseline+smax*agreed,
                smax=smax, c1=a, c2=b, agree=int(a*b > 0))


def run(d):
    x, fps = features(d)
    y, g = d.y.to_numpy(), d.scaffold.to_numpy()
    rows, sensitivity, audit = [], [], []
    designs = set()
    for seed in SEEDS:
        folds = make_folds(g, seed)
        assert np.array_equal(*[np.bincount(f) for f in folds.values()])
        designs.add(tuple(folds["scaffold"]))
        for split, f in folds.items():
            print(seed, split, np.bincount(f), flush=True)
            for j in range(5):
                tr, te = np.flatnonzero(f != j), np.flatnonzero(f == j)
                if split == "scaffold":
                    assert not set(g[tr]) & set(g[te])
                beta, residual = loo_residual(x[tr], y[tr])
                r = np.full(len(d), np.nan)
                r[tr] = residual
                rf = RandomForestRegressor(n_estimators=200, random_state=seed+j,
                                           n_jobs=1, max_features=1.0)
                forest = rf.fit(x[tr, 1:], y[tr]).predict(x[te, 1:])
                same = np.isin(g[te], g[tr])
                audit.append(dict(seed=seed, split=split, fold=j+1, train=len(tr),
                                  test=len(te), pairs=len(tr)*len(te),
                                  shared_test=int(same.sum())))
                for pos, i in enumerate(te):
                    ordinary, different = neighbors(i, tr, fps, g)
                    if seed == SEEDS[0]:
                        # Full-sort reference independent of the block partition.
                        all_sim = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[t] for t in tr])
                        ref = sorted((-s, t) for s, t in zip(all_sim, tr))
                        reps = {}
                        for pair in ref:
                            reps.setdefault(g[pair[1]], pair)
                        assert ref[:max(KS)] == ordinary
                        assert list(reps.values())[:max(KS)] == different
                    key = dict(split=split, seed=seed, fold=j+1, id=i, y=y[i])
                    for k in KS:
                        a, b = ordinary[:k], different[:k]
                        res = predict(a, b, r, y, x[i] @ beta)
                        sensitivity.append(dict(**key, k=k, **res))
                        if k == PRIMARY:
                            rows.append(dict(**key, **res, rf=forest[pos], same=int(same[pos]),
                                             n_scaf=len({g[t] for _,t in a}),
                                             ordinary_ids=" ".join(str(t) for _,t in a),
                                             diverse_ids=" ".join(str(t) for _,t in b)))
    assert len(designs) == len(SEEDS)
    pd.DataFrame(audit).to_csv(OUT / "folds.csv", index=False)
    preds = pd.DataFrame(rows).sort_values(["split", "seed", "id"])
    assert preds.notna().all().all()
    assert not preds.duplicated(["split", "seed", "id"]).any()
    preds.to_csv(OUT / "predictions.csv", index=False)
    return preds, pd.DataFrame(sensitivity)


def summarize(p, sens, d):
    def metrics(df, methods, group):
        records = []
        for keys, part in df.groupby(group):
            for m in methods:
                e = (part.y-part[m]).to_numpy()
                records.append(dict(zip(group, keys), model=m, n=len(e),
                                    mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean())))
        return pd.DataFrame(records)
    m = metrics(p, METHODS, ["split", "seed"])
    m.to_csv(OUT / "metrics.csv", index=False)
    summary = m.groupby(["split", "model"]).agg(
        mae=("mae", "mean"), lo=("mae", "min"), hi=("mae", "max"),
        rmse=("rmse", "mean")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    s = metrics(sens, ["base","raw","half","scaled","diverse","consensus"], ["split","k","seed"])
    s.to_csv(OUT / "sensitivity.csv", index=False)
    p = p.assign(scaffold=p.id.map(d.scaffold))
    parts = []
    for split, group in p.groupby("split"):
        for label, part in [("all",group), ("disagree",group[group.agree == 0]),
                            ("agree",group[group.agree == 1]),
                            ("largest",group[group.scaffold == d.scaffold.mode()[0]]),
                            ("others",group[group.scaffold != d.scaffold.mode()[0]]),
                            ("s<0.3",group[group.smax < .3]),
                            ("0.3<=s<0.5",group[group.smax.between(.3,.5,inclusive="left")]),
                            ("s>=0.5",group[group.smax >= .5])]:
            if not len(part):
                continue
            scores = {m:(part.y-part[m]).abs().mean() for m in METHODS}
            parts.append(dict(split=split, subset=label, n=len(part), ids=part.id.nunique(),
                              mean_s=part.smax.mean(), same=part.same.mean(), **scores))
    pd.DataFrame(parts).to_csv(OUT / "subsets.csv", index=False)
    macro = []
    for m in METHODS:
        a = p.assign(ae=(p.y-p[m]).abs()).groupby(["split","seed","scaffold"]).ae.mean()
        macro.append(a.groupby(["split","seed"]).mean().rename(m))
    pd.concat(macro, axis=1).to_csv(OUT / "macro.csv")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data, stats = get_data()
    print(stats, flush=True)
    stats.update(python=sys.version.split()[0], rdkit=rdkit.__version__,
                 numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                 sha256=SHA, block=BLOCK)
    preds, sensitivity = run(data)
    summarize(preds, sensitivity, data)
    (OUT / "audit.json").write_text(json.dumps(stats, indent=2, default=int), encoding="utf-8")

