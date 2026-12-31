"""Leave-one-condition-out CV of the SAASBO GP with the campaign's settings.
usage: gp_campaign_settings.py {zero,learned} {batch,all} seed fold
Writes gz_*.json here; make_predictions.py collects them.
  zero    = standard error 0 passed to Ax, as in the script that generated the final batch (commit a47b618)
  learned = noise inferred from replicates
  batch   = the 46 reactions available when that batch was generated; all = all 54, Feb 23 EDOT entry taken as 2.371 mL
Search bounds are the campaign's (0.5-2.5 mL for isatin and EDOT)."""
import sys, json, warnings; warnings.filterwarnings("ignore")
import torch; torch.set_num_threads(1)
import pandas as pd, numpy as np
import common
from common import *
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.modelbridge.factory import Models
from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
from ax.core.observation import ObservationFeatures
noise, data, seed, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
raw = pd.read_csv("results.csv"); real = pd.read_csv
raw.loc[(raw["edot (mL)"] - 3.271306).abs() < 1e-6, "edot (mL)"] = 2.371306
if data == "batch": raw = raw[raw.Date != "Feb 23"].reset_index(drop=True)
pd.read_csv = lambda *a, **q: raw.copy()
d = load(); pd.read_csv = real
if k > d.g.max(): sys.exit()
B = {"h2so4": [.08, .18], "edot": [.5, 2.5], "isatin": [.5, 2.5], "time": [.5, 5.]}
torch.manual_seed(seed)
c = AxClient(generation_strategy=GenerationStrategy([GenerationStep(model=Models.SAASBO, num_trials=-1)]), verbose_logging=False, random_seed=seed)
c.create_experiment(parameters=[{"name": a, "type": "range", "bounds": b, "value_type": "float"} for a, b in B.items()],
                    objectives={"y": ObjectiveProperties(minimize=False)}, parameter_constraints=["h2so4 + edot + isatin <= 5.0"])
for _, r in d[d.g != k].iterrows():
    _, i = c.attach_trial({a: float(r[a]) for a in F})
    c.complete_trial(i, raw_data={"y": (float(r.y), 0.0) if noise == "zero" else float(r.y)})
c.fit_model(); m = c.generation_strategy.model; te = d[d.g == k]
mu, cov = m.predict([ObservationFeatures({a: float(te.iloc[0][a]) for a in F})])
json.dump([dict(row=int(i), g=k, y=float(v), mu=mu["y"][0], sd=cov["y"]["y"][0] ** .5) for i, v in te.y.items()], open(f"gz_{noise}_{data}_{seed}_{k}.json", "w"))
