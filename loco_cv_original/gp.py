import sys,time,json,warnings,logging; warnings.filterwarnings("ignore")
import torch; torch.set_num_threads(1)
from common import *
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.modelbridge.factory import Models
from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
from ax.core.observation import ObservationFeatures
def fit(d,seed):
    torch.manual_seed(seed)
    c=AxClient(generation_strategy=GenerationStrategy([GenerationStep(model=Models.SAASBO,num_trials=-1)]),verbose_logging=False,random_seed=seed)
    b={"h2so4":[.08,.18],"edot":[0.,3.5],"isatin":[0.,2.5],"time":[.5,5.]}
    c.create_experiment(parameters=[{"name":k,"type":"range","bounds":v,"value_type":"float"} for k,v in b.items()],objectives={"y":ObjectiveProperties(minimize=False)},parameter_constraints=["h2so4 + edot + isatin <= 5.0"])
    for _,r in d.iterrows():
        _,i=c.attach_trial({k:float(r[k]) for k in F}); c.complete_trial(i,raw_data={"y":float(r.y)})
    c.fit_model(); return c.generation_strategy.model
d=load(); mode,a,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t=time.time(); out=[]
if mode=="cv":
    for k in [k for k in range(d.g.max()+1) if k%n==a]:
        te=d[d.g==k]; m=fit(d[d.g!=k],0); mu,cov=m.predict([ObservationFeatures({f:float(te.iloc[0][f]) for f in F})])
        out+=[dict(g=k,y=float(v),mu=mu["y"][0],sd=cov["y"]["y"][0]**.5) for v in te.y]
else:
    m=fit(d,a); out=[m.feature_importances("y")]
json.dump(out,open(f"out_{mode}_{a}.json","w")); print(mode,a,"%.0fs"%(time.time()-t),out if mode=="imp" else "")
