"""Check the sensitivity of the paired A/B comparison. Run after external_check.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import brentq

import external_check as aq
import run

OUT = Path(__file__).resolve().parent / "results"


def close(got, expected):
    np.testing.assert_allclose(got, expected, atol=1e-8, rtol=0, equal_nan=False)


def esol_endpoints(m, p):
    """Fixed out-of-fold predictions including the same-descriptor forest."""
    p = p.copy()
    p["scaffold"] = p.id.map(m.scaffold)
    for col in ["scaled", "diverse", "rf"]:
        p[col] = (p.y - p[col]).abs()
    a = p.groupby("scaffold").agg(
        n=("id", "nunique"),
        A=("scaled", "mean"),
        B=("diverse", "mean"),
        RF=("rf", "mean"),
    )
    a["gain"] = a.A - a.B

    def rfeval(alpha):
        return np.average(a[["A", "B", "RF"]].to_numpy(), weights=a.n**alpha, axis=0)

    grid = pd.DataFrame(
        [rfeval(aa) for aa in np.linspace(0, 1, 101)], columns=["A", "B", "RF"]
    )
    print(
        "ESOL best on the 101-point grid", grid.idxmin(axis=1).value_counts().to_dict()
    )
    intersection = brentq(lambda t: rfeval(t)[1] - rfeval(t)[2], 0, 1)
    print("B/RF switch", intersection)
    grid.insert(0, "alpha", np.linspace(0, 1, 101))
    grid.to_csv(OUT / "forest.csv", index=False)

    assert grid[["A", "B", "RF"]].idxmin(axis=1).value_counts().to_dict() == {
        "B": 7,
        "RF": 94,
    }
    close(intersection, 0.9383030130134506)
    return a


def paired(a, bg):
    """Resample the same scaffolds for each weighting, holding predictions fixed."""
    rows = []

    def test(subset, z):
        n, g = z.n.to_numpy(), z.gain.to_numpy()
        u, v = np.average(g, weights=n), np.mean(g)
        rng = np.random.default_rng(76)
        draws = []
        for j in range(100):
            ix = rng.integers(0, len(n), (200, len(n)))
            nn, gg = n[ix], g[ix]
            draws.append(np.column_stack([(gg * nn).sum(1) / nn.sum(1), gg.mean(1)]))
        dm, ds = np.concatenate(draws).T
        lo, hi = np.quantile(dm - ds, [0.025, 0.975])
        rows.append(
            {
                "subset": subset,
                "n": n.sum(),
                "groups": len(n),
                "high_n": n[n >= 21].sum(),
                "delta_mol": u,
                "delta_scaf": v,
                "gap": u - v,
                "paired_low": lo,
                "paired_high": hi,
                "draws": len(dm),
                "mol_pos_scaf_neg": ((dm > 0) & (ds < 0)).sum(),
                "end_sign_diff": (dm * ds < 0).sum(),
            }
        )

    for name, z, other in [("ESOL", a, bg), ("AqSolDB", bg, a)]:
        test(name, z)
        test(name + " shared", z[z.index.isin(other.index)])
        test(name + " nonshared", z[~z.index.isin(other.index)])
    test("ESOL omit biphenyl from scoring", a.drop("c1ccc(-c2ccccc2)cc1"))
    test("ESOL omit benzene from scoring", a.drop("c1ccccc1"))
    w = pd.DataFrame(rows)
    w.to_csv(OUT / "paired.csv", index=False)

    assert list(w.n) == [801, 649, 152, 5477, 3112, 2365, 762, 548]
    assert list(w.groups) == [268, 140, 128, 1563, 140, 1423, 267, 267]
    assert list(w.high_n) == [313, 313, 0, 2612, 2528, 84, 274, 60]
    close(
        w.loc[[0, 3, 5], ["gap", "paired_low", "paired_high"]],
        [
            [0.01346317734, -0.00610663257, 0.02869744595],
            [0.01019258502, 0.00041839161, 0.02353373000],
            [0.00077696793, -0.00461595296, 0.00643976662],
        ],
    )
    assert w.mol_pos_scaf_neg.iloc[0] == 12898


def transfer(m, b, x, fp):
    """Fit on ESOL only. All candidate neighbors are drawn from ESOL."""
    tx, tf = run.features(m)
    ty, tg = m.y.to_numpy(), m.scaffold.to_numpy()
    beta, res = run.loo_residual(tx, ty)
    err = []
    for i, q in enumerate(fp):
        sim = DataStructs.BulkTanimotoSimilarity(q, tf)
        pairs = [(-s, j) for j, s in enumerate(sim)]
        av = run.take(pairs, tg, 5)
        bv = run.take(pairs, tg, 5, True)
        pred = run.predict(av, bv, res, ty, x[i] @ beta)
        err.append(
            {key: abs(pred[key] - b.y[i]) for key in ("base", "scaled", "diverse")}
        )
    z = pd.DataFrame(err)
    z["scaffold"] = b.scaffold
    z["gain"] = z.scaled - z.diverse
    common = z.scaffold.isin(m.scaffold)
    summ = []
    for name, ss in [("all", z), ("shared", z[common]), ("nonshared", z[~common])]:
        for unit, v in [("molecule", ss), ("scaffold", ss.groupby("scaffold").mean())]:
            summ.append(
                dict(
                    subset=name,
                    n=len(ss),
                    groups=ss.scaffold.nunique(),
                    unit=unit,
                    **v[["scaled", "diverse", "gain"]].mean().to_dict(),
                )
            )
    t = pd.DataFrame(summ)
    t.to_csv(OUT / "transfer.csv", index=False)

    close(
        t.gain,
        [
            -0.0091554278,
            -0.0031561702,
            -0.0151498276,
            0.0117665991,
            -0.0012676595,
            -0.0046243274,
        ],
    )


def parameter_check(dataset, d, x):
    """Recompute all pairs by full ranking, sharing the regression fits across parameters."""
    ks = [3, 5, 9]
    scores_at = np.asarray(ks) - 1
    rows = []
    y = d.y.to_numpy()
    g = d.scaffold.to_numpy()
    # Reuse exact fold definitions and residuals throughout.
    designs = aq.fit_folds(x, y, g, ("scaffold",))
    mol = [Chem.MolFromSmiles(s) for s in d.smi]
    _, gid, n = np.unique(g, return_inverse=True, return_counts=True)
    for radius in [1, 2, 3]:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=2048)
        fps = [gen.GetFingerprint(m) for m in mol]
        gain = np.zeros((len(designs), len(d), len(ks)))
        for i, q in enumerate(fps):
            s = np.asarray(DataStructs.BulkTanimotoSimilarity(q, fps))
            ii = np.argsort(-s, kind="stable")
            for t, (_, _, f, base, resid) in enumerate(designs):
                tr = ii[f[ii] != f[i]]
                b = []
                used = set()
                for j in tr:
                    if gid[j] not in used:
                        b.append(j)
                        used.add(gid[j])
                        if len(b) == max(ks):
                            break
                pair = np.asarray([tr[: max(ks)], b])
                weights = s[pair]
                den = weights.cumsum(axis=1)
                num = (weights * resid[f[i], pair]).cumsum(axis=1)
                residual = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
                err = np.abs((base[i] - y[i]) + s[tr[0]] * residual)
                gain[t, i, :] = (err[0] - err[1])[scores_at]
        for col, k in enumerate(ks):
            m = gain[:, :, col].mean(axis=0)
            dm = m.mean()
            dg = np.bincount(gid, weights=m) / n
            ds = dg.mean()
            if radius == 2 and k == 5:
                ref = pd.read_csv(OUT / "weight_summary.csv")
                expected = ref[
                    (ref.dataset == dataset) & (ref.split == "scaffold")
                ].iloc[0]
                np.testing.assert_allclose(
                    [dm, ds], [expected.gain, expected.macro_gain], atol=1e-10, rtol=0
                )
            curve = np.array(
                [np.average(dg, weights=n**a) for a in np.linspace(0, 1, 1001)]
            )
            rows.append(
                {
                    "dataset": dataset,
                    "radius": radius,
                    "k": k,
                    "delta_mol": dm,
                    "delta_scaf": ds,
                    "gap": dm - ds,
                    "singletons": dg[n == 1].mean(),
                    "flip": int(dm * ds < 0),
                    "min_grid": curve.min(),
                    "max_grid": curve.max(),
                    "crossings": int((curve[1:] * curve[:-1] < 0).sum()),
                }
            )

        print(dataset, "radius", radius, flush=True)
    return rows


def reseed(m, x, sims):
    """ESOL only. Average the per-molecule error differences before solving for alpha."""
    g = m.scaffold.to_numpy()
    y = m.y.to_numpy()
    summary = []
    rank = np.argsort(-sims, kind="stable")
    nc = m.scaffold.map(m.scaffold.value_counts()).to_numpy(dtype=float)

    # A group weight n**alpha gives each member weight n**(alpha - 1).
    def score(delta):
        def f(alpha):
            return np.average(delta, weights=nc ** (alpha - 1))

        micro = f(1)
        macro = f(0)
        return {
            "micro": micro,
            "macro": macro,
            "gap": micro - macro,
            "alpha": brentq(f, 0, 1) if micro * macro < 0 else np.nan,
            "original_flip": int(micro > 0 and macro < 0),
        }

    def refit(seed):
        fold = run.make_folds(g, seed)["scaffold"]
        beta = np.zeros((5, 5))
        res = np.full((5, len(g)), np.nan)
        for f in range(5):
            tr = fold != f
            assert set(g[tr]).isdisjoint(g[~tr])
            beta[f], res[f, tr] = run.loo_residual(x[tr], y[tr])
        delta = np.zeros(len(g))
        for i in range(len(g)):
            aa = []
            bb = []
            seen = set()
            t = fold[i]
            for j in rank[i]:
                if fold[j] == t:
                    continue
                hit = (-sims[i, j], j)
                if len(aa) < 5:
                    aa.append(hit)
                if g[j] not in seen:
                    bb.append(hit)
                    seen.add(g[j])
                    if len(bb) == 5:
                        break
            pred = run.predict(aa, bb, res[t], y, x[i] @ beta[t])
            delta[i] = abs(y[i] - pred["scaled"]) - abs(y[i] - pred["diverse"])
        return delta

    for start, stop in [(2026, 2031), (2031, 2531)]:
        ds = np.stack([refit(seed) for seed in range(start, stop)])
        if start == 2031:
            wt = nc[None, :] ** (np.linspace(0, 1, 101)[:, None] - 1)
            gains = ds @ wt.T / wt.sum(axis=1)
            cases = gains.reshape(100, 5, 101).mean(axis=1)
            assert np.all((cases[:, :-1] * cases[:, 1:] < 0).sum(axis=1) == 1)
            assert (gains[:, :-1] * gains[:, 1:] < 0).sum() == 416
            assert np.sum(gains.mean(axis=0)[:-1] * gains.mean(axis=0)[1:] < 0) == 1
            pd.DataFrame(cases, columns=[f"alpha_{j:03d}" for j in range(101)]).assign(
                first_seed=np.arange(2031, 2531, 5)
            ).to_csv(OUT / "reseed_grid.csv", index=False)
        summary.append(
            dict(first_seed=start, last_seed=stop - 1, **score(ds.mean(axis=0)))
        )
        rows = pd.DataFrame(
            [dict(first_seed=start + i, **score(d)) for i, d in enumerate(ds)]
        )
        grouped = pd.DataFrame(
            [
                dict(first_seed=start + i, **score(ds[i : i + 5].mean(axis=0)))
                for i in range(0, len(ds), 5)
            ]
        )
        rows.to_csv(OUT / f"round_{start}.csv", index=False)
        grouped.to_csv(OUT / f"groups_of_5_{start}.csv", index=False)

    pd.DataFrame(summary).to_csv(OUT / "reseed_summary.csv", index=False)
    assert len(rows) == 500 and len(grouped) == 100
    assert rows.original_flip.sum() == 416 and grouped.original_flip.sum() == 100
    close([summary[0]["alpha"], summary[1]["alpha"]], [0.7507158678, 0.54012915398])
    close([summary[1]["micro"], summary[1]["macro"]], [0.01008393997, -0.00406623614])


def ties(m, p, x, sim):
    """Use a single global priority order for each replicate, across all folds."""
    n = m.groupby("scaffold").size().to_numpy()

    def compute(y):
        def f(a):
            return np.average(y, weights=n**a)

        micro, macro = f(1), f(0)
        return (
            micro,
            macro,
            micro - macro,
            brentq(f, 0, 1) if micro * macro < 0 else np.nan,
        )

    yr = m.y.to_numpy()

    def error(lst, baseline, mx, rr, i):
        ss = sim[i, lst]
        denom = np.sum(ss, axis=1)
        num = np.sum(ss * rr[lst], axis=1)
        correction = np.divide(mx * num, denom, out=np.zeros_like(num), where=denom > 0)
        return np.abs(baseline + correction - yr[i])

    trials = 200
    priorities = np.stack(
        [
            np.arange(len(m)),
            -np.arange(len(m)),
            *[np.random.default_rng(i).permutation(len(m)) for i in range(trials)],
        ]
    )
    tiedA = tiedB = 0
    code = pd.factorize(m.scaffold)[0]
    out = np.zeros((trials + 2, len(m)))
    for seed, grp in p.groupby("seed"):
        ff = grp.sort_values("id").fold.to_numpy()
        for t in range(1, 6):
            tr = np.where(ff != t)[0]
            b, res = run.loo_residual(x[tr], yr[tr])
            rr = np.zeros(len(m))
            rr[tr] = res
            for i in np.where(ff == t)[0]:
                baseline = x[i] @ b
                rank = tr[np.argsort(-sim[i, tr], kind="stable")]
                unique = np.sort(np.unique(code[rank], return_index=True)[1])
                mx = sim[i, rank[0]]
                # Include all score ties at the fifth distinct scaffold before reordering.
                cand = rank[sim[i, rank] >= sim[i, rank[unique[4]]]]
                s = sim[i, cand]
                rankings = np.lexsort(
                    (
                        priorities[:, cand],
                        np.broadcast_to(-s, (len(priorities), len(s))),
                    ),
                    axis=-1,
                )
                ids = cand[rankings]
                al = ids[:, :5]
                tiedA += int(np.any(np.sort(al, axis=1) != np.sort(al[0])))
                bl = []
                for row in ids:
                    chosen = set()
                    one = []
                    for j in row:
                        if code[j] in chosen:
                            continue
                        chosen.add(code[j])
                        one.append(j)
                        if len(one) == 5:
                            break
                    bl.append(one)
                bl = np.array(bl)
                tiedB += int(np.any(np.sort(bl, axis=1) != np.sort(bl[0])))

                out[:, i] += (
                    error(al, baseline, mx, rr, i) - error(bl, baseline, mx, rr, i)
                ) / len(run.SEEDS)
        print("ties completed", seed, flush=True)
    print("Records with ties changing A/B membership", tiedA, tiedB, flush=True)
    assert (tiedA, tiedB) == (834, 989)
    rows = []
    for seed, vals in zip(["canonical", "reverse", *range(trials)], out):
        y = pd.Series(vals).groupby(m.scaffold).mean().to_numpy()
        A, B, gap, theta = compute(y)
        rows.append(
            {"priority": seed, "micro": A, "macro": B, "gap": gap, "theta": theta}
        )
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "ties.csv", index=False)

    assert np.isfinite(z.theta).all()
    assert len(z) == 202 and (z.micro > 0).all() and (z.macro < 0).all()
    close(z.theta.iloc[0], 0.7507158678)


def main():
    for name in ("molecules", "predictions", "weight_summary"):
        if not (OUT / (name + ".csv")).is_file():
            raise FileNotFoundError("First run run.py and external_check.py")
    m = (
        pd.read_csv(OUT / "molecules.csv", keep_default_na=False)
        .sort_values("id")
        .reset_index(drop=True)
    )
    p = pd.read_csv(OUT / "predictions.csv").query("split=='scaffold'").copy()
    assert np.array_equal(m.id, np.arange(801)) and len(p) == 4005
    assert not p.duplicated(["seed", "id"]).any()
    assert sorted(p.seed.unique()) == list(run.SEEDS)
    assert (p.groupby("seed").id.nunique() == len(m)).all()
    assert p.id.between(0, len(m) - 1).all()
    close(p.y, p.id.map(m.y))
    x, fps = run.features(m)
    sim = np.array([DataStructs.BulkTanimotoSimilarity(q, fps) for q in fps])
    a = esol_endpoints(m, p)
    reseed(m, x, sim)
    ties(m, p, x, sim)
    with rdBase.BlockLogs():
        d, _ = aq.load()
        bx, bfp = run.features(d)
    _, bg = aq.evaluate(bx, d.y.to_numpy(), d.scaffold.to_numpy(), bfp, ["scaffold"])
    paired(a, bg.set_index("scaffold").sort_index())
    print("Paired bootstrap and overlap complete", flush=True)
    transfer(m, d, bx, bfp)
    print("Direct transfer complete", flush=True)
    rows = parameter_check("ESOL", m, x) + parameter_check("AqSolDB", d, bx)
    grid = pd.DataFrame(rows)
    assert len(grid) == 18 and grid.gap.min() > 0
    assert grid.groupby("dataset").flip.sum().to_dict() == {"ESOL": 7, "AqSolDB": 4}
    assert (grid.flip == grid.crossings).all()
    grid.to_csv(OUT / "grid.csv", index=False)
    print(
        "PASS: split seeds, tied scores, paired resampling, overlap, transfer, forest and 18 parameter settings."
    )


if __name__ == "__main__":
    main()
