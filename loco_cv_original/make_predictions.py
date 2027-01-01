"""Collect gz_*.json from gp_campaign_settings.py, add the random forest, and write ../paper/data/loco_predictions.csv."""
import glob, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import common
rows = []
for f in glob.glob("gz_*.json"):
    _, noise, data, seed, _ = f[:-5].split("_")
    rows += [dict(model="SAASBO GP", noise=noise, data=data, seed=int(seed), row=q["row"], condition=q["g"],
                  observed=q["y"], predicted=q["mu"], sd=q["sd"]) for q in json.load(open(f))]
real = pd.read_csv
for data in ["batch", "all", "recorded"]:  # recorded = all 54 with the Feb 23 EDOT entry left at 3.271 mL
    raw = real("results.csv")
    if data != "recorded": raw.loc[(raw["edot (mL)"] - 3.271306).abs() < 1e-6, "edot (mL)"] = 2.371306
    if data == "batch": raw = raw[raw.Date != "Feb 23"].reset_index(drop=True)
    pd.read_csv = lambda *a, **k: raw.copy()
    d = common.load(); pd.read_csv = real
    X, y, g = d[common.F].values, d.y.values, d.g.values
    for s in range(5):
        for k in np.unique(g):
            te = g == k
            p = RandomForestRegressor(100, random_state=s).fit(X[~te], y[~te]).predict(X[te])
            rows += [dict(model="random forest", noise="", data=data, seed=s, row=int(i), condition=int(k), observed=y[i], predicted=v, sd="") for i, v in zip(np.where(te)[0], p)]
pd.DataFrame(rows).sort_values(["model", "noise", "data", "seed", "row"]).to_csv("../paper/data/loco_predictions.csv", index=False, float_format="%.6f")
