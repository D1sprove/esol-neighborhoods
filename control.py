"""Negative control: permute scaffold labels only inside each training fold."""
import numpy as np
import pandas as pd
from rdkit import DataStructs
from run import OUT, PRIMARY, features, loo_residual

PERMUTATIONS = 50


def main():
    d = pd.read_csv(OUT / "molecules.csv", keep_default_na=False).set_index("id")
    x, fps = features(d)
    y, g = d.y.to_numpy(), d.scaffold.to_numpy()
    pred = pd.read_csv(OUT / "predictions.csv")
    out = []
    for (split, seed), df in pred.groupby(["split", "seed"]):
        error = np.zeros(PERMUTATIONS)
        for fold, test in df.groupby("fold"):
            tr = df.loc[df.fold != fold, "id"].to_numpy()
            beta, r = loo_residual(x[tr], y[tr])
            rng = np.random.default_rng([901, int(seed), int(fold), int(split == "scaffold")])
            perm = [rng.permutation(g[tr]) for _ in range(PERMUTATIONS)]
            f = [fps[i] for i in tr]
            for i in test.id:
                sim = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], f))
                order = np.lexsort((tr, -sim))
                base = x[i] @ beta
                smax = sim[order[0]]
                for h, labels in enumerate(perm):
                    used = set()
                    z = w = 0.
                    for j in order:
                        if labels[j] in used:
                            continue
                        used.add(labels[j])
                        z += sim[j] * r[j]
                        w += sim[j]
                        if len(used) == PRIMARY:
                            break
                    error[h] += abs(y[i] - (base + (smax*z/w if w else 0.)))
        for h, e in enumerate(error):
            out.append(dict(split=split, seed=seed, permutation=h+1, mae=e/len(df)))
    errors = pd.DataFrame(out)
    errors.to_csv(OUT / "control.csv", index=False)
    print(errors.groupby(["split","permutation"]).mae.mean().groupby(level=0).agg(["mean","min","max"]))


if __name__ == "__main__":
    main()

