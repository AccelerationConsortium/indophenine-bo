import pandas as pd, numpy as np
F=["h2so4","edot","isatin","time"]
def load():
    d=pd.read_csv("results.csv"); d.columns=[c.strip() for c in d.columns]
    d=d.rename(columns={"H2SO4":"h2so4","isatin (mL)":"isatin","edot (mL)":"edot","toluene (mL)":"toluene","time (s)":"time","bis:mono concentration":"y"})
    d["time"]/=3600
    v=["h2so4","edot","isatin","toluene"]
    d["g"]=d.groupby(v+["time"],sort=False).ngroup()
    d[v]=d[v].mul(5/d[v].sum(axis=1),axis=0)   # same rescale as indophenine_bo.py
    return d
