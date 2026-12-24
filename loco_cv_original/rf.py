import warnings; warnings.filterwarnings("ignore")
from common import *; import shap
from sklearn.ensemble import RandomForestRegressor as RF
from sklearn.metrics import r2_score, mean_absolute_error as mae
d=load(); X,y,g=d[F].values,d.y.values,d.g.values
print("rows",len(d),"conditions",d.g.nunique()); print(d.groupby("Date",sort=False).g.agg(["size","nunique"]))
def cv(groups,seed):
    p=np.zeros(len(y))
    for k in np.unique(groups):
        t=groups==k; p[t]=RF(100,random_state=seed,n_jobs=1).fit(X[~t],y[~t]).predict(X[t])
    return p
for n,gr in [("leave-one-ROW-out",np.arange(len(y))),("leave-one-CONDITION-out",g)]:
    r=[(r2_score(y,p),mae(y,p)) for p in (cv(gr,s) for s in range(5))]; print("RF",n,"R2 %.2f±%.2f MAE %.3f"%(np.mean([a for a,_ in r]),np.std([a for a,_ in r]),np.mean([b for _,b in r])))
print("RF in-sample R2 %.2f"%r2_score(y,RF(100,random_state=42).fit(X,y).predict(X)))
def imp(tr,s):
    v=np.abs(shap.TreeExplainer(RF(100,random_state=s).fit(X[tr],y[tr])).shap_values(X)).mean(0); return v/v.sum()
A=np.array([imp(np.arange(len(y)),s) for s in range(20)]); print("SHAP share, 20 seeds",dict(zip(F,zip(A.mean(0).round(3),A.std(0).round(3)))))
rng=np.random.default_rng(0); B=[]
for s in range(200):
    c=rng.choice(np.unique(g),g.max()+1); B.append(imp(np.concatenate([np.where(g==k)[0] for k in c]),s))
B=np.array(B); print("condition bootstrap median",dict(zip(F,np.median(B,0).round(3))),"2.5-97.5%",dict(zip(F,np.percentile(B,[2.5,97.5],0).T.round(2).tolist())))
rk=(-B).argsort(1); print("top-ranked freq",{f:float((rk[:,0]==i).mean()) for i,f in enumerate(F)}); print("second freq",{f:float((rk[:,1]==i).mean()) for i,f in enumerate(F)})
J=np.array([imp(np.where(g!=k)[0],42) for k in np.unique(g)]); print("leave-one-condition-out rank1",{f:int((J.argmax(1)==i).sum()) for i,f in enumerate(F)}, "rank2",{f:int(((-J).argsort(1)[:,1]==i).sum()) for i,f in enumerate(F)})
