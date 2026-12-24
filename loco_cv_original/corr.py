import sys; from common import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import RandomForestRegressor as RF
from scipy.stats import pearsonr,spearmanr
import json,glob
d=load(); X=d[F].to_numpy(); y=d.y.to_numpy(); g=d.g.to_numpy()
def loco(X,y,g,s,n=100):
    p=np.empty(len(y))
    for k in np.unique(g):
        t=g==k; p[t]=RF(n,random_state=s,n_jobs=1).fit(X[~t],y[~t]).predict(X[t])
    return p
def meanp(y,g): return np.array([y[g!=k].mean() for k in g])
def st(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum(),pearsonr(y,p)[0]
def perm(s):
    r=np.random.default_rng(s); K=np.unique(g); m=dict(zip(K,r.permutation(K)))   # shuffle condition inputs, keep replicates together
    first={k:X[g==k][0] for k in K}; Xp=np.array([first[m[k]] for k in g]); return st(y,loco(Xp,y,g,s,60))
if __name__=="__main__":
    P=[loco(X,y,g,s) for s in range(5)]; print("RF LOCO R2,r per seed",[tuple(np.round(st(y,p),2)) for p in P])
    p=np.mean(P,0); print("spearman",round(spearmanr(y,p)[0],2)); print("leave-out mean predictor R2,r",np.round(st(y,meanp(y,g)),2))
    # sign-flipped recalibration, nested: slope learned only from other conditions' held-out predictions
    q=np.empty(len(y))
    for k in np.unique(g):
        t=g==k; b=np.polyfit(p[~t],y[~t],1); q[t]=np.polyval(b,p[t])
    print("flipped/recalibrated RF, nested R2,r",np.round(st(y,q),2))
    with ProcessPoolExecutor(12) as e: N=np.array(list(e.map(perm,range(200))))
    r0=st(y,p); print("null r: mean %.2f, 2.5-97.5%% %s; P(r<=obs)=%.2f"%(N[:,1].mean(),np.round(np.percentile(N[:,1],[2.5,97.5]),2),(N[:,1]<=r0[1]).mean()),"| null R2 mean %.2f, P(R2>=obs)=%.2f"%(N[:,0].mean(),(N[:,0]>=r0[0]).mean()))
    u=[(q["y"],q["mu"]) for f in glob.glob("g2_cv_rec_learned_*.json") for q in json.load(open(f))["rows"]]; print("SAASBO R2,r",np.round(st(*np.array(u).T),2))
