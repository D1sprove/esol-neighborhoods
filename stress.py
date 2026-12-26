"""Secondary analysis. Remove all molecules of the largest scaffold BEFORE splitting."""
import numpy as np
import pandas as pd
from rdkit import DataStructs
from run import OUT, SEEDS, PRIMARY, features, make_folds, loo_residual, predict


def main():
    d = pd.read_csv(OUT / "molecules.csv", keep_default_na=False)
    d = d.loc[d.scaffold != d.scaffold.mode()[0]].reset_index(drop=True)
    x, fps = features(d)
    y, g = d.y.to_numpy(), d.scaffold.to_numpy()
    rows = []
    for seed in SEEDS:
        for split, f in make_folds(g, seed).items():
            for fold in range(5):
                tr, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
                beta, r = loo_residual(x[tr], y[tr])
                residual = np.full(len(d), np.nan)
                residual[tr] = r
                refs = [fps[j] for j in tr]
                for i in te:
                    scores = DataStructs.BulkTanimotoSimilarity(fps[i], refs)
                    pairs = sorted((-s,j) for s,j in zip(scores,tr))
                    distinct = {}
                    for pair in pairs:
                        distinct.setdefault(g[pair[1]], pair)
                        if len(distinct) == PRIMARY:
                            break
                    h = predict(pairs[:PRIMARY], list(distinct.values()), residual, y, x[i] @ beta)
                    rows.append(dict(split=split, seed=seed, fold=fold+1, id=d.id[i],
                                     y=y[i], **h))
    p = pd.DataFrame(rows)
    cols = ["base", "scaled", "diverse", "consensus"]
    for c in cols:
        p[c] = (p.y-p[c]).abs()
    m = p.groupby(["split","seed"])[cols].mean()
    m.to_csv(OUT/"stress.csv")
    print("Re-fit after dropping largest scaffold:", len(d), "molecules")
    print(m)
    print(m.groupby(level=0).mean())


if __name__ == "__main__":
    main()

