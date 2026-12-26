"""Independent audit of the ESOL predictions. Run with python validate.py."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parent
TARGET = "measured log solubility in mols per litre"
MODELS = ["base", "knn", "raw", "half", "scaled", "diverse", "consensus"]
SPLITS = ("random", "scaffold")
SEEDS = range(2026, 2031)
FOLDS = range(1, 6)
ATOL = 1e-7


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(observed, expected, label):
    np.testing.assert_allclose(
        observed, expected, atol=ATOL, rtol=0, equal_nan=False, err_msg=label
    )


def make_dataset():
    path = ROOT / "data" / "delaney-processed.csv"
    if not path.exists():
        path = ROOT / path.name
    df = pd.read_csv(path, usecols=["smiles", TARGET])
    check(np.isfinite(df[TARGET]).all(), "Missing or nonfinite measured logS")
    measurements = {}
    for smi, value in zip(df.smiles, df[TARGET]):
        mol = Chem.MolFromSmiles(smi.strip())
        check(mol is not None, f"Unparseable SMILES: {smi}")
        key = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        measurements.setdefault(key, []).append(value)

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    features, y, groups, fps = [], [], [], []
    for key in sorted(measurements):
        mol = Chem.MolFromSmiles(key)
        group = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not group:
            continue
        n_aromatic = sum(atom.GetIsAromatic() for atom in mol.GetAtoms())
        features.append([
            1.0, Crippen.MolLogP(mol), Descriptors.MolWt(mol),
            Lipinski.NumRotatableBonds(mol), n_aromatic / mol.GetNumHeavyAtoms()
        ])
        y.append(np.mean(measurements[key]))
        groups.append(group)
        fps.append(generator.GetFingerprint(mol))

    print(f"Rows: {len(df)}, unique: {len(measurements)}, cyclic: {len(y)}, "
          f"scaffolds: {len(set(groups))}")
    check(len(y) == 801, "Unexpected number of unique cyclic molecules")
    return np.asarray(features), np.asarray(y), np.asarray(groups), fps


def formulas(base, smax, c1, c2):
    agree = np.where(c1 * c2 > 0, np.sign(c1) * np.minimum(abs(c1), abs(c2)), 0.0)
    return {
        "raw": base + c1,
        "half": base + 0.5*c1,
        "scaled": base + smax * c1,
        "diverse": base + smax * c2,
        "consensus": base + smax * agree,
    }


def audit_fold(tag, test, train_ids, x, y, groups, fps):
    # Refit from scratch after deleting the actual neighbor, never using a
    # leverage formula. Cache only within this fold's training population.
    def fit(ids):
        return np.linalg.lstsq(x[ids], y[ids], rcond=None)[0]

    @lru_cache(maxsize=None)
    def loo(j):
        beta = fit(train_ids[train_ids != j])
        return y[j] - x[j] @ beta

    beta = fit(train_ids)
    test_ids = test.index.to_numpy()
    compare(test.base, x[test_ids] @ beta, f"{tag} baseline")
    train_fps = [fps[j] for j in train_ids]
    for i in test_ids[:3]:
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], train_fps)
        ranked = sorted(zip(train_ids, sims), key=lambda pair: (-pair[1], pair[0]))
        ordinary = ranked[:5]
        distinct = []
        seen = set()
        for j, similarity in ranked:
            if groups[j] not in seen:
                seen.add(groups[j])
                distinct.append((j, similarity))
                if len(distinct) == 5:
                    break
        check(len(distinct) == 5, f"{tag} too few training scaffolds")

        def weighted(neighbors, outcome):
            total = sum(s for _, s in neighbors)
            if total == 0:
                return 0.0
            return sum(s * outcome(j) for j, s in neighbors) / total

        base = x[i] @ beta
        smax = ordinary[0][1]
        c1, c2 = weighted(ordinary, loo), weighted(distinct, loo)
        knn = weighted(ordinary, lambda j: y[j]) if smax else base
        expected = dict(base=base, knn=knn, smax=smax, c1=c1, c2=c2)
        expected.update(formulas(base, smax, c1, c2))
        for col, value in expected.items():
            compare(test.at[i, col], value, f"{tag} id={i} {col}")
    return len(test_ids[:3]), loo.cache_info().misses


def main():
    x, y, groups, fps = make_dataset()
    pred = pd.read_csv(ROOT / "results" / "predictions.csv")
    models = MODELS + [col for col in ("rf",) if col in pred]
    numeric = ["seed", "fold", "id", "y", "smax", "c1", "c2"] + models
    check(np.isfinite(pred[numeric].to_numpy(dtype=float)).all(), "Nonfinite CSV values")
    check(set(pred.split) == set(SPLITS), "Unexpected split labels")
    check(set(pred.seed) == set(SEEDS), "Unexpected seed labels")
    check(pred.smax.between(0, 1).all(), "Similarity out of range")
    for col, expected in formulas(pred.base, pred.smax, pred.c1, pred.c2).items():
        compare(pred[col], expected, f"All-row formula for {col}")

    ids = np.arange(len(y))
    scores = []
    probes = refits = fold_count = 0
    for seed in SEEDS:
        sizes = {}
        for split in SPLITS:
            tag = f"{split} seed={seed}"
            rows = pred[(pred.split == split) & (pred.seed == seed)]
            rows = rows.set_index("id").sort_index()
            check(np.array_equal(rows.index.to_numpy(), ids), f"{tag} ID coverage")
            rows.index = ids
            check(set(rows.fold) == set(FOLDS), f"{tag} missing or extra fold")
            compare(rows.y, y, f"{tag} measured logS")
            sizes[split] = []
            for fold in FOLDS:
                label = f"{tag} fold={fold}"
                mask = rows.fold.to_numpy() == fold
                train_ids, test_ids = ids[~mask], ids[mask]
                sizes[split].append(len(test_ids))
                if split == "scaffold":
                    shared = set(groups[test_ids]) & set(groups[train_ids])
                    check(not shared, f"{label} overlapping scaffolds: {shared}")
                n, m = audit_fold(label, rows.loc[test_ids], train_ids, x, y, groups, fps)
                probes += n
                refits += m
                fold_count += 1
            score = {model: mean_absolute_error(y, rows[model]) for model in models}
            scores.append(dict(split=split, seed=seed, **score))
        check(sizes["random"] == sizes["scaffold"], f"Seed {seed} fold sizes: {sizes}")

    check(fold_count == 50 and probes == 150, "Incomplete audit")
    print(f"PASS: {fold_count} folds, {len(pred)} baseline and formula checks, "
          f"{probes} neighbor checks, {refits} explicit leave-one-out refits.")
    table = pd.DataFrame(scores).set_index(["split", "seed"]).sort_index()
    print("\nOut-of-fold MAE for each seed")
    print(table.to_string(float_format="{:.8f}".format))
    print("\nMean of the five seed-level MAEs")
    print(table.groupby(level="split").mean().to_string(float_format="{:.8f}".format))


if __name__ == "__main__":
    main()
