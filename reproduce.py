"""Rebuild the results from the source CSV and check the reported quantities."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
STEPS = [
    ["run.py"], ["control.py"], ["stress.py"], ["stream_topk.py", "demo"],
    ["validate.py"], ["figures.py"],
]


def check_results():
    def close(name, got, expected):
        np.testing.assert_allclose(got, expected, atol=1e-7, rtol=0, equal_nan=False,
                                   err_msg=name)

    def table(name, count):
        t = pd.read_csv(OUT / (name + ".csv"))
        close(name + " row count", len(t), count)
        return t

    def check_json(name, fields):
        obj = json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))
        for key, expected in fields.items():
            close(name + "." + key, obj[key], expected)

    check_json("audit", dict(raw=1128, unique=1117, acyclic=316, n=801, groups=268,
                             largest=253, conflicting=6, block=128))
    check_json("stream_check", dict(training_blocks=29, similarity_pairs=502498,
                                    mapper_rows=4553, ordinary_sent=22765,
                                    diverse_sent=22765, total_sent=45530,
                                    reducer_rows=801, exact_matches_both_lists=801))
    folds = table("folds", 50)
    close("scaffold overlap", folds.loc[folds.split == "scaffold", "shared_test"], 0)
    scores = table("metrics", 80).groupby(["split", "model"]).mae.mean().sort_index()
    summary = table("summary", 16).set_index(["split", "model"]).sort_index()
    close("seed-average MAE", scores, summary.mae)
    for split, expected in {
        "random": [0.7816117574, 0.6163479370, 0.6578348944],
        "scaffold": [0.8180508283, 0.7178592642, 0.7111584953],
    }.items():
        close(split + " MAEs",
              summary.loc[split].loc[["base", "scaled", "diverse"], "mae"], expected)

    def gain(t):
        return (t.scaled - t.diverse).groupby(t.split).mean().loc[["random", "scaffold"]]

    macro = table("macro", 10)
    close("macro gain", gain(macro), [-0.0053131866, -0.0067624084])
    close("refit gain", gain(table("stress", 10)), [-0.0273475874, -0.0017543281])
    ctrl = table("control", 500).groupby("split").mae.mean()
    close("permuted controls", ctrl.loc[["random", "scaffold"]], [0.6196736476, 0.7210886300])
    contrib = table("contribution", 2).set_index("split")
    close("benzene net ratio (not share of positive gains)", contrib.at["scaffold", "large_share"], 0.9458761438)
    close("macro gain across tables", contrib.loc[gain(macro).index, "macro_gain"], gain(macro))
    composition = table("composition", 10)
    close("no change with five distinct scaffolds", composition.loc[composition.n_scaf == 5, "mean"], 0)
    sens = table("sensitivity", 180).pivot(index=["split", "k", "seed"], columns="model", values="mae")
    by_k = (sens.scaled - sens.diverse).groupby(["split", "k"]).mean().unstack()
    close("scaffold gain by k", by_k.loc["scaffold", [3, 5, 9]],
          [0.0044814990, 0.0067007689, 0.0077231416])
    table("subsets", 16)
    for name in ("effects.png", "neighbors.png"):
        with Image.open(OUT / name) as img:
            img.verify()
    print("PASS: data, predictions, streaming, sensitivity, controls, gains and figures.")



def check_extended(full):
    def read(name):
        return pd.read_csv(OUT / (name + '.csv'))

    def close(got, expected):
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-7, equal_nan=False)

    pred = read('predictions')
    ids = pred.query("split == 'scaffold' and smax == 1").id.nunique()
    fold = pred.pivot(index='id',columns=['split','seed'],values='fold').to_numpy()
    unique_pairs = np.any(fold[None] != fold[:, None], axis=-1).sum() // 2
    close([ids, unique_pairs, read('folds').pairs.sum()], [12, 320370, 5024596])
    groups = read('strata').query("split == 'scaffold'").set_index('group')
    close(groups.loc[['benzene', 'biphenyl', 'remaining', 'all'], 'net'],
          [25.3840804572, 27.257311887, -25.8048127111, 26.8365796331])
    close(groups.loc['remaining', 'wins'], 0)
    net = read('scaffold_net').query("split == 'scaffold'")
    close([len(net), net.positive_fraction.sum(), net.net.sum()], [268, 1, groups.at['all', 'net']])
    boot = read('bootstrap').query("split == 'scaffold'").set_index('weighting')
    close(boot.loc[['molecule', 'scaffold'], ['q025','q975']],
          [[-.0149966884,.0223324516],[-.0172648105,.0030372793]])
    refit = read('refits').query("split == 'scaffold'")
    close(refit.query("radius == 2").set_index('omitted').loc[['benzene','biphenyl','both'],'gain'],
          [-.0017543281, -.0052297459, -.0012106709])
    close(refit.query("omitted == 'none'").sort_values('radius').gain,
          [-.0122853573, .0067007689, .0093192491])
    match = read('matching')
    close(match.groupby(['split','caliper']).n.sum(),4005)
    paired = match.query("caliper == 0.02 and status == 'matched'").set_index('split')
    close(paired.loc[['random','scaffold'],['n','control_minus_b']],
          [[2693,-.0255227201],[2558,.0137165333]])
    fail = match.query("caliper == 0.02 and status == 'unmatched' and split == 'scaffold'")
    close(fail[['n','a_minus_b']], [[358,-.0181070340]])
    print("PASS: refits, group totals, resampling, radius and matched replacements.")
    if not full:
        return
    ext = json.loads((OUT/'external_audit.json').read_text('utf8'))
    close([ext['eligible'], ext['n'], ext['scaffolds']], [5477,5477,1563])
    if ext['sample_sha256'] != 'e4ec9160442c83e42dc8af6460f1085c6dab50c956c2524f55b9fd0835e6fdc2':
        raise AssertionError('AqSolDB sample changed')
    close(read('external_summary').set_index('split').loc[['random','scaffold'],['gain','macro_gain']],
          [[-.05076339654,-.004307423244],[.013054431326,.002861846306]])
    close(read('external_resampling').query("split == 'scaffold'").sort_values('weight')[['p025','p975']],
          [[.00341794057,.02677747457],[-.00427492971,.00995641766]])
    samples = read('external_samples')
    close(samples.sample_seed, np.arange(1729,1749))
    close(samples.n,2000)
    close([(samples.gain>0).sum(),samples.flip.sum(),samples.attenuated.sum()],[20,5,19])
    close(samples.loc[samples.flip==1,'sample_seed'],[1729,1732,1741,1743,1747])
    strata = read('frequency_strata').query("split == 'scaffold' and band == '1'").set_index('dataset')
    close(strata.loc[['ESOL','AqSolDB'],['n','gain']],[[197,-.01015029558],[1108,.00262302025]])
    wc = read('weight_summary').query("split == 'scaffold'").set_index('dataset')
    close([wc.at['ESOL','first_crossing'], wc.at['AqSolDB','crossings']],[.7507158678,0])
    close(wc.gap,wc.covariance/wc.mean_group_size)
    curves = read('weight_curve').query("split == 'scaffold'")
    close(curves.groupby('dataset').size(),101)
    assert curves[curves.dataset=='AqSolDB'].gain.min()>0
    bench = read('scale_results')
    close([len(bench),bench.library.nunique()], [15,4])
    close(bench.both_correct,32)
    close(bench.pairs,32*bench.library)
    close(bench.groupby('library').hits_sha256.nunique(),1)
    top = bench.query("library == 100000 and method == 'block'").sort_values('block')
    close(top.local_candidates,[125120,31360,8000,2240])
    encoded = read('block_bytes').sort_values('block')
    close(encoded.encoded_bytes, [2202112,551936,140800,39424])
    close(encoded.unfiltered_bytes, [51400192,51250176,51212800,51203584])
    close(encoded.exact_queries,32)
    for fig in ('group_ranges.png', 'scaling.png'):
        with Image.open(OUT / fig) as img:
            img.verify()
    scan = read('parallel_scan')
    close(scan.groupby('workers').size().reindex([1,2,4]),[4,4,4])
    close(scan.exact_queries,32)
    close(scan.payload_bytes,5120*scan.workers)
    close(scan.comparisons,3200000)
    close(scan.response_bytes,scan.payload_bytes+scan.workers*8)
    msg=read('union_packets')
    close([len(msg),msg.digest.nunique()],[8,1])
    assert set(msg.digest)==set(bench[bench.library==100000].hits_sha256)
    close(msg.separate-msg.packed,16*msg.duplicates)
    close(msg.query("block==4096").sort_values('layout').packed,[97936,84864])
    fair=read('fair_trials')
    close([len(fair),fair.exact_queries.min(),fair.exact_queries.max()],[72,32,32])
    close(fair.comparisons,np.where(fair['mode']=='separate',6400000,3200000))
    close(fair.groupby(['workers','method','mode']).size(),3)
    summary=read('fair_summary').set_index(['workers','method']).sort_index()
    actual=fair.groupby(['workers','method','mode']).seconds.median().unstack()
    close(summary[actual.columns],actual)
    for name in ('frequency.png','fair.png','packets.png','stability.png','transport.png'):
        with Image.open(OUT/name) as img:
            img.verify()
    print("PASS: frequency, 20 subsamples, union packets and 72 timed benchmark batches.")
    print("PASS: AqSolDB, QM9, exact rankings and partitioned scans. Timing is machine dependent.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--esol-only', action='store_true', help='Skip AqSolDB and QM9')
    args = parser.parse_args()
    steps = STEPS + [['robustness.py'], ['match_control.py']]
    if not args.esol_only:
        steps += [['external_check.py'], ['frequency_checks.py'], ['scale_bench.py'],
                  ['test_partition.py'], ['test_compact.py'], ['test_verifier.py'], ['test_transport.py'], ['parallel_scan.py'],
                  ['fair_bench.py'], ['block_bytes.py'], ['union_payload.py'], ['report_figures.py'],
                  ['transport_bench.py'], ['extension_figures.py']]
    for step in steps:
        print("\n>>>", *step, flush=True)
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
    check_results()
    check_extended(not args.esol_only)
