"""Write every table, figure and in-text number of si.tex from committed data. Run from paper/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
OUT = Path("generated")
OUT.mkdir(exist_ok=True)
num = {}

COND = ["acid", "isatin", "edot", "toluene", "time_s"]
d = pd.read_csv("../results.csv").rename(columns={
    "H2SO4": "acid", "isatin (mL)": "isatin", "edot (mL)": "edot", "toluene (mL)": "toluene",
    "time (s)": "time_s", "bis (mol)": "bis", "mono (mol)": "mono", "bis:mono concentration": "ratio"})
d["h"] = d.time_s / 3600
d["cond"] = d.groupby(COND, sort=False).ngroup() + 1
COURSE = ["Aug 26", "Sep 5", "Sep 11"]
AUG = ["Aug 11", "Aug 13", "Aug 15", "Aug 19"]
d["stage"] = np.select([d.Date.isin(COURSE), d.Date.isin(AUG), d.Date.eq("Feb 23")], ["T", "F", "B"], "I")
num["nRuns"], num["nCond"] = len(d), d.cond.nunique()
num["ratioMin"], num["ratioMax"] = f"{d.ratio.min():.2f}", f"{d.ratio.max():.2f}"
for s, name in dict(I="Initial", F="Further", T="Course", B="Batch").items():
    num[f"n{name}"] = int((d.stage == s).sum())
    num[f"nCond{name}"] = d[d.stage == s].cond.nunique()

# Full record
def sci(v):
    if pd.isna(v):
        return "--"
    m, e = f"{v:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"

d["ex"] = pd.read_csv("data/experiment_numbers.csv").experiment
rows = []
for _, r in d.sort_values("ex").iterrows():
    note = "\\textsuperscript{a}" if abs(r.edot - 3.271306) < 1e-6 else ""
    rows.append(f"{r.ex} & {r.cond} & {r.stage} & {r.Date} & {r.acid:.3f} & {r.isatin:.3f} & {r.edot:.3f}{note} & "
                f"{r.toluene:.3f} & {r.h:.2f} & {sci(r.bis)} & {sci(r.mono)} & {r.ratio:.3f} \\\\")
(OUT / "record.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# Suggested batch against measurements
b = pd.read_csv("../campaign_2025-09/suggestions_202509251930.csv")
rows = []
for _, r in b.iterrows():
    hit = d[(d.stage == "B") & ((d.acid - r.h2so4).abs() < 1e-4) & ((d.isatin - r.isatin).abs() < 1e-4)]
    meas = ", ".join(f"{v:.2f}" for v in hit.ratio) or "--"
    rows.append(f"{int(r.trial_idx)} & {r.h2so4:.3f} & {r.isatin:.3f} & {r.edot:.3f} & {r.toluene:.3f} & {r.time:.2f} & "
                f"{r.predicted_bis_mono_concentration:.2f} $\\pm$ {r.predicted_bis_mono_sem:.2f} & {meas} \\\\")
(OUT / "batch.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# Spread between repeats
def pooled(groups):
    dev = groups.transform(lambda s: s - s.mean())
    return np.sqrt((dev**2).sum() / (len(dev) - groups.ngroups))

num["sdSameDay"] = f"{pooled(d.groupby(['cond', 'Date']).ratio):.3f}"
num["sdPooled"] = f"{pooled(d.groupby('cond').ratio):.3f}"
course = d[d.stage == "T"]
num["sdCourse"] = f"{pooled(course.groupby('cond').ratio):.3f}"
num["diffSameDay"] = f"{1.96 * 2**0.5 * pooled(d.groupby(['cond', 'Date']).ratio):.2f}"
num["diffCourse"] = f"{1.96 * 2**0.5 * pooled(course.groupby('cond').ratio):.2f}"
pair = d.groupby(["cond", "Date"]).ratio.agg(np.ptp)
num["maxPairGap"] = f"{pair.max():.2f}"
top = d.groupby("cond").ratio.agg(["mean", "size"]).sort_values("mean", ascending=False)
num["topMean"], num["topN"] = f"{top['mean'].iloc[0]:.2f}", int(top["size"].iloc[0])
num["nextMean"], num["nextN"] = f"{top['mean'].iloc[1]:.2f}", int(top["size"].iloc[1])
assert d[d.cond == top.index[0]].stage.eq("B").all()
num["nSameDayPairs"] = int((d.groupby(["cond", "Date"]).size() == 2).sum())

# Time course
p = course.pivot(index="h", columns="Date", values="ratio")[COURSE]
(OUT / "course.tex").write_text("\n".join(
    f"{h:.1f} & " + " & ".join(f"{v:.3f}" for v in r) + f" & {r.mean():.3f} & {r.std():.3f} \\\\" for h, r in p.iterrows()) + "\n", encoding="utf-8")
num["courseStart"] = f"{p.iloc[0].min():.2f} to {p.iloc[0].max():.2f}"
num["courseEnd"] = f"{p.iloc[-1].min():.2f} to {p.iloc[-1].max():.2f}"
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for c, m, k in zip(COURSE, "osD", ["#0072B2", "#D55E00", "#009E73"]):
    ax.plot(p.index, p[c], marker=m, ms=5, lw=1, color=k, label=f"{c.split()[1]} {dict(Aug='August', Sep='September')[c[:3]]}")
ax.set(xlabel="Reaction time (h)", ylabel="Bis-Indo:Mono-Indo ratio", ylim=(0, 1.25))
ax.legend(frameon=False, title="2025", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "course.pdf"); plt.close(fig)

# Share of isatin in each product (two isatin per molecule, 0.0285 M stock)
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
for ax, c in zip(axes, COURSE):
    s = course[course.Date == c].sort_values("h")
    for col, m, k, lab in [("mono", "o", "#D55E00", "Mono-Indo"), ("bis", "s", "#0072B2", "Bis-Indo")]:
        ax.plot(s.h, 100 * 2 * s[col] / (s.isatin * 0.0285e-3), marker=m, ms=4, lw=1, color=k, label=lab)
    ax.set(title=f"{c.split()[1]} {dict(Aug='August', Sep='September')[c[:3]]} 2025", xlabel="Reaction time (h)")
axes[0].set(ylabel="Isatin converted (%)", ylim=(0, None))
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "products.pdf"); plt.close(fig)

# Held-out prediction
q = pd.read_csv("data/loco_predictions.csv", keep_default_na=False)
def r2(y, m): return 1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def score(s): return r2(s.observed, s.predicted), (s.observed - s.predicted).abs().mean()
def rng(v):
    lo, hi = f"{min(v):.2f}", f"{max(v):.2f}"
    return (f"${lo}$" if lo == hi else f"${lo}$ to ${hi}$").replace("-0.00", "0.00")

rows = []
for title, model, noise, data, key in [
    ("GP, zero noise", "SAASBO GP", "zero", "batch", "rTwoZeroBatch"),
    ("GP, noise inferred", "SAASBO GP", "learned", "batch", "rTwoLearnedBatch"),
    ("Random forest", "random forest", "", "batch", "rTwoRFBatch"),
    ("Mean of the other conditions", None, "", "batch", "rTwoMeanBatch"),
    ("GP, zero noise", "SAASBO GP", "zero", "all", "rTwoZeroAll"),
    ("GP, noise inferred", "SAASBO GP", "learned", "all", "rTwoLearnedAll"),
    ("Random forest", "random forest", "", "all", "rTwoRF"),
    ("Random forest, EDOT entry as recorded", "random forest", "", "recorded", "rTwoRFRecorded"),
    ("Mean of the other conditions", None, "", "all", "rTwoMean"),
]:
    s = q[(q.model == (model or "random forest")) & (q.noise == noise) & (q.data == data)]
    if model is None:
        s = s[s.seed == 0].copy()
        s["predicted"] = [s.observed[s.condition != c].mean() for c in s.condition]
    res = [score(x) for _, x in s.groupby("seed")]
    num[key] = rng([x[0] for x in res])
    if key == "rTwoZeroAll":
        rows.append("\\addlinespace")
    rows.append(f"{title} & {s.row.nunique()} & {s.condition.nunique()} & {len(res) if model else '--'} & {num[key]} & {np.mean([x[1] for x in res]):.2f} \\\\")
(OUT / "cv.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
base = q[(q.model == "SAASBO GP") & (q.noise == "zero") & (q.data == "all") & (q.seed == 0)]

fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), sharex=True, sharey=True)
for ax, s, t in [(axes[0], base, "Gaussian process"),
                 (axes[1], q[(q.model == "random forest") & (q.data == "all") & (q.seed == 0)], "Random forest")]:
    ax.plot([0.2, 1.2], [0.2, 1.2], "--", color="0.5", lw=1)
    if t.startswith("G"):
        ax.errorbar(s.observed, s.predicted, yerr=s.sd.astype(float), fmt="none", ecolor="0.75", lw=0.8)
    ax.scatter(s.observed, s.predicted, s=16, color="#0072B2", zorder=3)
    ax.set(title=t, xlabel="Measured ratio", aspect="equal")
axes[0].set_ylabel("Predicted ratio, condition held out")
fig.tight_layout(); fig.savefig(OUT / "parity.pdf"); plt.close(fig)

(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in num.items()), encoding="utf-8")
print(num)
