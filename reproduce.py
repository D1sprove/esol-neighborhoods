"""Rebuild the results from the source CSV and check the reported quantities."""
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
    close("largest share", contrib.at["scaffold", "large_share"], 0.9458761438)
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


if __name__ == "__main__":
    for step in STEPS:
        print("\n>>>", *step, flush=True)
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
    check_results()
