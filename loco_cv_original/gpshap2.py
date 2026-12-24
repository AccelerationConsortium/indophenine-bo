import sys,json,time,warnings; warnings.filterwarnings("ignore")
import torch; torch.set_num_threads(1)
import common
from common import *
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.modelbridge.factory import Models
from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
from ax.core.observation import ObservationFeatures
B={"h2so4":[.08,.18],"edot":[0.,3.5],"isatin":[0.,2.5],"time":[.5,5.]}
mode,data,noise,k=sys.argv[1:5]; k=int(k); t=time.time()
def load2():
    d=pd.read_csv("sheet/437552242.csv" if data.startswith("all") else "results.csv"); d.columns=[c.strip() for c in d.columns]
    if data=="alltrim": d=d[pd.to_numeric(d["bis:mono concentration"])<3].reset_index(drop=True)
    if data!="rec": d.loc[(d["edot (mL)"]-3.271306).abs()<1e-6,"edot (mL)"]=2.371306
    real=pd.read_csv; pd.read_csv=lambda *a,**q:d.copy()
    r=load(); pd.read_csv=real; return r
d=load2()
if data.startswith("all"): d["g"]=d.groupby([d.h2so4.round(3),d.edot.round(2),d.isatin.round(2),d.time.round(1)],sort=False).ngroup()
n=len(d)-d.g.nunique()
pool=float((d.groupby("g").y.transform(lambda s:s-s.mean())**2).sum()/n)**.5
def fit(d,seed):
    torch.manual_seed(seed)
    c=AxClient(generation_strategy=GenerationStrategy([GenerationStep(model=Models.SAASBO,num_trials=-1)]),verbose_logging=False,random_seed=seed)
    c.create_experiment(parameters=[{"name":a,"type":"range","bounds":b,"value_type":"float"} for a,b in B.items()],objectives={"y":ObjectiveProperties(minimize=False)},parameter_constraints=["h2so4 + edot + isatin <= 5.0"])
    for _,r in d.iterrows():
        _,i=c.attach_trial({a:float(r[a]) for a in F}); c.complete_trial(i,raw_data={"y":float(r.y) if noise=="learned" else (float(r.y),pool)})
    c.fit_model(); m=c.generation_strategy.model
    return m,m.model.surrogate.model
def bot(gp):
    while hasattr(gp,"models"): gp=gp.models[0]
    return gp
tr=d if mode=="shap" else d[d.g!=k]
m,gp=fit(tr,k if mode=="shap" else 0); gp=bot(gp)
lo=np.array([B[f][0] for f in F]); hi=np.array([B[f][1] for f in F]); mu,sd=tr.y.mean(),tr.y.std()
nv=np.asarray(gp.likelihood.noise.detach()).reshape(-1)
nsd=float(sd*np.sqrt(nv.mean())) 
def f(X):
    out=[]
    for i in range(0,len(X),2048):
        with torch.no_grad(): p=gp.posterior(torch.tensor(np.asarray(X[i:i+2048],float))).mean
        out.append(p.mean(dim=0).squeeze(-1).numpy() if p.dim()==3 else p.squeeze(-1).numpy())
    return mu+sd*np.concatenate(out)
o=dict(mode=mode,data=data,noise=noise,k=k,n=int(gp.train_inputs[0].shape[-2]),pooled_sd=pool,model_noise_sd=nsd)
if mode=="shap":
    import shap
    X=d[F].to_numpy(float); a=f(X); b=np.array(m.predict([ObservationFeatures({q:float(v) for q,v in zip(F,x)}) for x in X[:6]])[0]["y"])
    o["check_maxdiff"]=float(abs(a[:6]-b).max())
    S=shap.KernelExplainer(f,X).shap_values(X,silent=True)
    s=abs(S).mean(0); o.update(share=dict(zip(F,(s/s.sum()).round(4).tolist())),insample_r2=float(1-((d.y-a)**2).sum()/((d.y-d.y.mean())**2).sum()),S=S.tolist(),X=X.tolist(),ls_imp=m.feature_importances("y"))
else:
    te=d[d.g==k]; p,c=m.predict([ObservationFeatures({q:float(te.iloc[0][q]) for q in F})])
    o["rows"]=[dict(y=float(v),mu=p["y"][0],sd=c["y"]["y"][0]**.5) for v in te.y]
o["sec"]=time.time()-t
json.dump(o,open(f"g2_{mode}_{data}_{noise}_{k}.json","w"))
