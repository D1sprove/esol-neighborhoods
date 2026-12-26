"""AqSolDB sensitivity check: exclude ESOL, then retrain on a new sample."""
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
SAMPLE_SEED = 1729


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
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = np.sort(rng.choice(len(eligible), size=SAMPLE, replace=False))
    d = eligible.iloc[rows].reset_index(drop=True)
    assert d.smi.is_unique and d.key.is_unique
    counts = d.scaffold.value_counts()
    audit = dict(raw=len(full), source_G=len(source_g), esol=len(esol),
                 exclusion_smi=len(blocked_smi), exclusion_key=len(blocked_keys),
                 sequential_exclusions=dict(totals), retained_rows=len(table),
                 collapsed=len(table)-len(pool), ambiguous_connectivity_discarded=int(ambiguous.sum()),
                 eligible=len(eligible), sample_seed=SAMPLE_SEED, n=len(d),
                 sample_sha256=hashlib.sha256("\n".join(d.smi).encode()).hexdigest(),
                 scaffolds=int(len(counts)), singletons=int((counts == 1).sum()),
                 largest=int(counts.max()), sources_sha256={f:s for f,(_,s) in SOURCES.items()})
    for row in d.itertuples(index=False):
        m = Chem.MolFromSmiles(row.smi)
        assert identity(m)[1] == row.key
        assert MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) == row.scaffold
    return d, audit


def evaluate(d):
    x, fps = features(d)
    y = d.y.to_numpy()
    g = d.scaffold.to_numpy()
    # These caches use structures only. Every prediction skips its entire test fold.
    scores = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
    order = np.argsort(-scores, axis=1, kind="stable")
    methods = ["base", "scaled", "diverse", "consensus"]
    metrics, contributions = [], []
    for seed in SEEDS:
        designs = make_folds(g, seed)
        np.testing.assert_array_equal(np.bincount(designs["random"]),
                                      np.bincount(designs["scaffold"]))
        for split, fold in designs.items():
            print("AqSolDB", seed, split, np.bincount(fold), flush=True)
            pred = np.full((len(d),len(methods)), np.nan)
            for t in range(5):
                train, test = np.flatnonzero(fold != t), np.flatnonzero(fold == t)
                if split == "scaffold":
                    assert set(g[train]).isdisjoint(g[test])
                beta, loo = loo_residual(x[train], y[train])
                r = np.full(len(d), np.nan)
                r[train] = loo
                for i in test:
                    ordinary, diverse, seen = [], [], set()
                    for j in order[i]:
                        if fold[j] == t:
                            continue
                        hit = (-scores[i, j], j)
                        if len(ordinary) < PRIMARY:
                            ordinary.append(hit)
                        if g[j] not in seen:
                            diverse.append(hit)
                            seen.add(g[j])
                        if len(diverse) == PRIMARY:
                            break
                    assert len(ordinary) == len(diverse) == PRIMARY
                    h = predict(ordinary, diverse, r, y, x[i] @ beta)
                    pred[i] = [h[k] for k in methods]
            assert np.isfinite(pred).all()
            err = pd.DataFrame(np.abs(pred - y[:,None]), columns=methods)
            avg = err.mean()
            macro = err.groupby(g).mean().mean()
            summary = dict(split=split, seed=seed, n=len(d), logical_pairs=int(len(d)**2 -
                           (np.bincount(fold)**2).sum()))
            for m in methods:
                summary[m] = avg[m]
                summary["macro_"+m] = macro[m]
            summary.update(gain=avg.scaled-avg.diverse, macro_gain=macro.scaled-macro.diverse)
            metrics.append(summary)
            contrib = (err.scaled-err.diverse).groupby(g).sum().rename("net").reset_index()
            contrib.columns = ["scaffold","net"]
            contrib["split"] = split
            contributions.append(contrib)
    m = pd.DataFrame(metrics)
    m.to_csv(OUT/"external_metrics.csv",index=False)
    a = m.groupby("split")[["base","scaled","diverse","consensus","gain",
                            "macro_scaled","macro_diverse","macro_gain"]].mean()
    a["rounds_favoring_B"] = m.gain.gt(0).groupby(m.split).sum()
    a.to_csv(OUT/"external_summary.csv")
    print(a.to_string())
    by_group = pd.concat(contributions).groupby(["split","scaffold"]).net.sum().reset_index()
    by_group["n"] = by_group.scaffold.map(d.scaffold.value_counts())
    by_group["gain"] = by_group.net/(len(SEEDS)*by_group.n)
    result = []
    for split, part in by_group.groupby("split"):
        total = part.net.sum()
        assert np.isclose(total/(len(SEEDS)*len(d)), a.loc[split, "gain"])
        for name in ("c1ccccc1", "c1ccc(-c2ccccc2)cc1", "other"):
            grp = part[~part.scaffold.isin(["c1ccccc1","c1ccc(-c2ccccc2)cc1"])] if name=="other" else part[part.scaffold==name]
            if not len(grp):
                continue
            result.append(dict(split=split, scaffold=name, n=grp.n.sum(), net=grp.net.sum(),
                               gain=grp.net.sum()/(len(SEEDS)*grp.n.sum())))
    uncertainty = []
    for split, part in by_group.groupby("split"):
        # Reweight whole scaffold groups with predictions held fixed, no retraining.
        rng = np.random.default_rng(76)
        net = part.net.to_numpy()
        counts = part.n.to_numpy()
        gain = part.gain.to_numpy()
        micro_samples, macro_samples = [], []
        for _ in range(100):
            idx = rng.integers(0, len(part), size=(200,len(part)))
            micro_samples.append(net[idx].sum(1)/(len(SEEDS)*counts[idx].sum(1)))
            macro_samples.append(gain[idx].mean(1))
        for name, samples in (("molecule",micro_samples), ("scaffold",macro_samples)):
            lo, hi = np.quantile(np.concatenate(samples), [.025,.975])
            uncertainty.append(dict(split=split, weight=name, draws=20000, seed=76,
                                    p025=lo, p975=hi))
    sensitivity = pd.DataFrame(uncertainty)
    sensitivity.to_csv(OUT/"external_resampling.csv",index=False)
    print(sensitivity.to_string(index=False))
    groups = pd.DataFrame(result)
    groups.to_csv(OUT/"external_groups.csv",index=False)
    print(groups.to_string(index=False))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with rdBase.BlockLogs():
        sample, audit = load()
        print(json.dumps(audit,indent=2),flush=True)
        (OUT/"external_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
        evaluate(sample)

