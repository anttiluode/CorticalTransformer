"""Reproduce the original lookup exclusion control (Claude's paired design).

The forced q%V set is OOD only for exclusion-trained models; it is deliberately
called "forced_qmod", not OOD, for the inclusive training condition.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from cortical import Config,CorticalTransformer
from autodiff import Adam,cross_entropy
from tasks import RoutingTask
from experiment import inspect

def run(c,seed,exclude,variant,args):
    c=replace(c,recode=variant=="lattice")
    t=RoutingTask(c);m=CorticalTransformer(c,t.input_dim,t.classes,seed)
    opt=Adam(m.params.values(),lr=.003);rng=np.random.default_rng(seed+1000)
    start=time.perf_counter()
    for step in range(1,args.train_steps+1):
        x,r,y,_=t.batch(rng,args.batch,exclude=exclude)
        loss=cross_entropy(m.forward(x,r,train=True),y);loss.backward();opt.step()
        if step%200==0 or step==args.train_steps:
            print("TRAIN",seed,variant,exclude,step,round(float(loss.data),3),flush=True)
    tests={"excluded_iid":t.batch(np.random.default_rng(seed+3000),args.eval_size),
           "forced_qmod":t.batch(np.random.default_rng(seed+4000),args.eval_size,ood=True),
           "inclusive_iid":t.batch(np.random.default_rng(seed+5000),args.eval_size,exclude=False)}
    scores={name:inspect(m,t,batch) for name,batch in tests.items()}
    row=dict(seed=seed,variant=variant,exclude=exclude,config=asdict(c),steps=args.train_steps,
             batch=args.batch,eval_size=args.eval_size,seconds=time.perf_counter()-start,scores=scores)
    print("FINAL",seed,variant,exclude,[(k,round(v["accuracy"],3)) for k,v in scores.items()],flush=True)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/shortcut27.json"))
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--variants",nargs="+",choices=["lattice","no_recode"],default=["lattice"])
    p.add_argument("--train-steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--eval-size",type=int,default=256)
    p.add_argument("--small",action="store_true")
    a=p.parse_args()
    c=Config() if a.small else Config(depth=3,rows=3,cols=3,width=32,heads=4,steps=7)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in a.seeds:
        for v in a.variants:
            for exclude in (True,False):
                rows.append(run(c,seed,exclude,v,a))
                a.out.write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    main()
