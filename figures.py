"""Make the two data figures. Only matplotlib's bundled fonts are required."""
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from run import OUT

BLUE, ORANGE, INK = "#135F78", "#B75327", "#1B303C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def structure(s):
    m = Chem.MolFromSmiles(s)
    draw = rdMolDraw2D.MolDraw2DCairo(450, 300)
    opts = draw.drawOptions()
    opts.bondLineWidth = 4
    opts.padding = .12
    opts.useBWAtomPalette()
    opts.maxFontSize = 43
    draw.DrawMolecule(m)
    draw.FinishDrawing()
    return Image.open(io.BytesIO(draw.GetDrawingText())).convert("RGB")


def neighborhood():
    mol = pd.read_csv(OUT / "molecules.csv").set_index("id")
    pred = pd.read_csv(OUT / "predictions.csv")
    row = pred[(pred.split=="scaffold") & (pred.seed==2026) & (pred.id==518)].iloc[0]
    fig = plt.figure(figsize=(7.5, 2.55))
    for j, (field, name, color, est) in enumerate([
        ("ordinary_ids", "A", ORANGE, "scaled"), ("diverse_ids", "B", BLUE, "diverse")]):
        bottom = .565 - j*.495
        fig.text(.035, bottom+.18, name, weight="bold", color=color, size=14, va="center")
        ids = [int(x) for x in row[field].split()]
        for l, idx in enumerate(ids):
            a = fig.add_axes([.088+.147*l, bottom, .14, .365])
            a.imshow(structure(mol.at[idx, "scaffold"]))
            a.set_axis_off()
            fig.text(.158+.147*l, bottom-.025, f"ID {idx}", ha="center", size=10)
        fig.text(.92, bottom+.245, "logS", size=10, color=color, ha="center")
        fig.text(.92, bottom+.10, f"{row[est]:.3f}", weight="bold", size=11.5, color=color, ha="center")
    from matplotlib.lines import Line2D
    fig.add_artist(Line2D([.02,.99],[.502,.502],color="#B5C4CA",lw=.8))
    fig.savefig(OUT / "neighbors.png", dpi=360, facecolor="white", metadata={"Software":"matplotlib"})
    plt.close(fig)


def effect():
    d = pd.read_csv(OUT / "sensitivity.csv").pivot(index=["split","k","seed"],columns="model",values="mae")
    diff = d.scaled-d.diverse
    fig, ax = plt.subplots(figsize=(7.25,2.62))
    fig.subplots_adjust(left=.105, right=.97, bottom=.23,top=.94)
    ax.axvline(0, color=INK, lw=1, zorder=1)
    for j, k in enumerate([3,5,9]):
        for key, color, marker in [("random", ORANGE, "o"),("scaffold", BLUE, "s")]:
            val = diff.loc[key,k].to_numpy()
            y = 2-j
            ax.plot([val.min(),val.max()],[y,y],color=color, lw=2.0)
            ax.scatter(val, np.full(len(val),y),color="white",s=23, marker=marker,
                       edgecolors=color,linewidths=1,zorder=4)
            ax.scatter([val.mean()],[y],marker=marker,color=color,edgecolors="white",s=60,linewidths=.65,zorder=5)
            ax.text(val.mean(),y+.20,f"{val.mean():+.4f}", ha="center",color=color,weight="bold",size=10)
    ax.set(ylim=(-.36,2.58), xlim=(-.052,.017), yticks=[2,1,0],yticklabels=["k = 3","k = 5","k = 9"],
           xticks=np.arange(-.05,.015,.01),xlabel="MAE(A) − MAE(B)   /   logS")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: "0" if abs(x)<1e-8 else f"{x:.2f}"))
    ax.grid(axis="x",ls=":",color="#BFC9CF", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(OUT / "effects.png", dpi=360, facecolor="white", metadata={"Software":"matplotlib"})
    plt.close(fig)


def evidence():
    d = pd.read_csv(OUT / "molecules.csv").set_index("id")
    p = pd.read_csv(OUT / "predictions.csv")
    p["scaffold"] = p.id.map(d.scaffold)
    p["gain"] = abs(p.y-p.scaled)-abs(p.y-p.diverse)
    saved = []
    for split,t in p.groupby("split"):
        largest = t.scaffold == d.scaffold.mode()[0]
        means = t.groupby("scaffold").gain.mean()
        saved.append({"split":split, "mean_gain":t.gain.mean(),
                      "macro_gain":means.mean(),"large_gain":t.loc[largest,"gain"].mean(),
                      "other_gain":t.loc[~largest,"gain"].mean(),
                      "large_share":t.loc[largest,"gain"].sum()/t.gain.sum(),
                      "large_net":t.loc[largest,"gain"].sum(),"total_net":t.gain.sum(),
                      "better":int((means>1e-12).sum()),"worse":int((means < -1e-12).sum()),
                      "equal":int((abs(means)<=1e-12).sum())})
    gains = pd.DataFrame(saved)
    gains.to_csv(OUT/"contribution.csv",index=False)
    print(gains.to_string(index=False))
    p.groupby(["split","n_scaf"]).gain.agg(["size","mean"]).to_csv(OUT/"composition.csv")


if __name__ == "__main__":
    neighborhood()
    effect()
    evidence()

