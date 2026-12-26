"""Similarity- and replacement-matched controls for the ESOL top-five analysis.

Run after run.py. See MATCHING.md for the estimand and design limitations.
"""
import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy.optimize import linear_sum_assignment

from run import OUT, PRIMARY, features, loo_residual

CALIPERS = (0.02, 0.01)
REPEATS = 50
SEED = 5407
EPS = 1e-12


def draw_controls(a, b, sim, train, tol, rng):
    """Use only structures and fold membership. Return arrays aligned to B slots.

    A member of the intersection of A and B is never replaced. Match each
    remaining slot to a different molecule outside the union of A and B.
    """
    slots = np.flatnonzero(~np.isin(b, a))
    pool = train[~np.isin(train, np.r_[a, b])]
    diff = np.abs(sim[b[slots], None] - sim[pool])
    ok = diff <= tol + EPS
    keep = ok.any(axis=0)
    if keep.sum() < len(slots) or not ok.any(axis=1).all():
        return None
    pool, diff, ok = pool[keep], diff[:, keep], ok[:, keep]
    base = np.where(ok, diff/tol, np.inf)
    try:
        linear_sum_assignment(base)
    except ValueError:  # no complete one-to-one match within the caliper
        return None
    costs = base + rng.random((REPEATS, *base.shape))
    chosen = np.array([linear_sum_assignment(c)[1] for c in costs])
    sets = np.tile(b, (REPEATS, 1))
    sets[:, slots] = pool[chosen]
    # Sorting by B slot allows a direct comparison of similarity and weight.
    assert np.all(sets[:, 0] == a[0])
    assert np.all(np.diff(np.sort(sets, axis=1), axis=1) > 0)
    assert np.all(np.isin(sets, a).sum(axis=1) == len(a) - len(slots))
    assert np.all(np.abs(sim[sets] - sim[b]) <= tol + EPS)
    return sets


def weights(scores):
    total = scores.sum(axis=-1, keepdims=True)
    return np.divide(scores, total, out=np.zeros_like(scores), where=total > 0)


def analyze():
    d = pd.read_csv(OUT / "molecules.csv", keep_default_na=False).set_index("id").sort_index()
    p = pd.read_csv(OUT / "predictions.csv")
    assert np.array_equal(d.index, np.arange(len(d)))
    x, fp = features(d)
    codes, _ = pd.factorize(d.scaffold, sort=True)
    y = d.y.to_numpy()
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fp) for f in fp])
    details, repeat_rows = [], []
    for (split, seed), trial in p.groupby(["split","seed"]):
        assert np.array_equal(np.sort(trial.id), np.arange(len(d)))
        for fold, test in trial.groupby("fold"):
            tr = np.sort(trial.loc[trial.fold != fold, "id"].to_numpy())
            beta, resid = loo_residual(x[tr], y[tr])
            rr = np.full(len(d), np.nan)
            rr[tr] = resid
            for row in test.itertuples():
                i = row.id
                s = sim[i]
                a = np.array([int(v) for v in row.ordinary_ids.split()])
                b = np.array([int(v) for v in row.diverse_ids.split()])
                assert a[0] == b[0] and len(a) == len(b) == PRIMARY == 5
                assert len(set(codes[b])) == PRIMARY
                assert np.isin(np.r_[a,b], tr).all()
                m = len(set(b) - set(a))
                assert m == PRIMARY - len(set(codes[a]))
                base = x[i] @ beta
                wb = weights(s[b])
                smax = s[b[0]]
                assert abs(base+smax*(wb @ rr[b])-row.diverse) < 1e-8
                assert abs(base+smax*(weights(s[a]) @ rr[a])-row.scaled) < 1e-8
                for tol in CALIPERS:
                    rec = dict(split=split, seed=seed, id=i, caliper=tol, replaced=m,
                               a_mae=abs(row.scaled-y[i]), b_mae=abs(row.diverse-y[i]),
                               sim_a=s[a].mean(), sim_b=s[b].mean(),
                               n_scaf_a=PRIMARY-m, n_scaf_b=PRIMARY)
                    details.append(rec)
                    if not m:
                        rec["status"] = "unchanged"
                        continue
                    rng = np.random.default_rng([SEED, int(split=="scaffold"), int(seed),
                                                 int(fold), i, round(100*tol)])
                    ctrl = draw_controls(a, b, s, tr, tol, rng)
                    if ctrl is None:
                        rec["status"] = "unmatched"
                        continue
                    # Query outcome enters only the error calculation, never matching.
                    wc = weights(s[ctrl])
                    assert np.all(s[ctrl].max(axis=1) == smax)
                    err = np.abs(base + smax*(wc * rr[ctrl]).sum(axis=1) - y[i])
                    n_scaf = 1 + (np.diff(np.sort(codes[ctrl], axis=1), axis=1) != 0).sum(axis=1)
                    nsets = len({tuple(z) for z in np.sort(ctrl, axis=1)})
                    rec.update(status="matched", control_mae=err.mean(), sim_control=s[ctrl].mean(),
                               n_scaf_control=n_scaf.mean(), p_five_scaf=(n_scaf == PRIMARY).mean(),
                               p_one_set=int(nsets == 1), n_sets=nsets,
                               slot_diff=np.abs(s[ctrl] - s[b]).mean(),
                               changed_slot_diff=np.abs(s[ctrl] - s[b]).sum()/REPEATS/m,
                               weight_tv=(np.abs(wc - wb).sum(axis=1)*0.5).mean())
                    repeat_rows.append((split, tol, err))
    return pd.DataFrame(details), repeat_rows


def main():
    det, draws = analyze()
    aggs = []
    for (split, tol, status), subset in det.groupby(["split", "caliper", "status"]):
        scores = subset.drop(columns=["seed", "id", "caliper"]).mean(numeric_only=True)
        rec = dict(split=split, caliper=tol, status=status, n=len(subset), ids=subset.id.nunique(),
                   **scores.to_dict())
        rec["a_minus_b"] = rec["a_mae"] - rec["b_mae"]
        rec["control_minus_b"] = rec["control_mae"] - rec["b_mae"]
        aggs.append(rec)
    summary = pd.DataFrame(aggs)
    summary.to_csv(OUT/"matching.csv", index=False)
    trials = []
    for (split,tol), frame in det.groupby(["split","caliper"]):
        good = frame[frame.status=="matched"]
        assert len(good)>0
        errors = np.vstack([v for sp,t,v in draws if sp==split and t==tol])
        assert len(errors) == len(good)
        assert abs(errors.mean()-good.control_mae.mean()) < EPS
        for j,mae in enumerate(errors.mean(axis=0)):
            trials.append(dict(split=split, caliper=tol, repeat=j+1, n=len(good),
                               control_mae=mae, control_minus_b=mae-good.b_mae.mean()))
    pd.DataFrame(trials).to_csv(OUT/"matching_draws.csv", index=False)
    seeds = (det[det.status=="matched"].groupby(["split","caliper","seed"])
             .agg(n=("id","size"), a_mae=("a_mae","mean"),
                  b_mae=("b_mae","mean"), control_mae=("control_mae","mean")))
    seeds.to_csv(OUT/"matching_seeds.csv")
    # These are descriptive, post hoc strata, not additional matching constraints.
    group = pd.read_csv(OUT/"molecules.csv", keep_default_na=False).set_index("id").scaffold
    det["group"] = det.id.map(group).map({"c1ccccc1":"benzene",
                                           "c1ccc(-c2ccccc2)cc1":"biphenyl"}).fillna("other")
    strata = (det.groupby(["split","caliper","group","status"])
              .agg(n=("id","size"), ids=("id","nunique"), a_mae=("a_mae","mean"),
                   b_mae=("b_mae","mean"), control_mae=("control_mae","mean"),
                   replaced=("replaced","mean")))
    strata["control_minus_b"] = strata.control_mae - strata.b_mae
    strata.to_csv(OUT/"matching_bygroup.csv")
    print(summary.to_string(index=False, float_format=lambda x:f"{x:.6f}"))


if __name__ == "__main__":
    main()
