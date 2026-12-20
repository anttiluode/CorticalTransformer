"""Frozen original lookup checkpoint diagnostic; no fitting or new weights."""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from cortical import Config,CorticalTransformer
from tasks import RoutingTask


def diagnostic(run, n=512):
    receipt=json.loads((run/"report.json").read_text())
    if receipt["task"].get("name","lookup")!="lookup":
        raise ValueError("lookup diagnostic only")
    config=Config(**receipt["config"])
    task=RoutingTask(config)
    x,r,y,meta=task.batch(np.random.default_rng(receipt["seed"]+95231),n,ood=True)
    # Construct identical scenarios with the target returned to an allowed class.
    held=y.copy()
    allowed=(held+1)%task.values
    alt=x.copy()
    j=np.array([m["source_node"] for m in meta])
    alt[np.arange(n),j,task.keys+held]=0
    alt[np.arange(n),j,task.keys+allowed]=1
    rows={}
    for recode in (config.recode, not config.recode):
        model=CorticalTransformer(replace(config,recode=recode),task.input_dim,task.classes,receipt["seed"])
        model.load(run/"weights.npz")
        a=model.forward(x,r).data
        b=model.forward(alt,r).data
        other=np.ones((n,task.values),bool);other[np.arange(n),held]=False
        def margin(z):
            return float(np.mean(z[np.arange(n),held]-z[:,:task.values][other].reshape(n,-1).mean(1)))
        rows[str(recode)]={"held_accuracy":float(np.mean(a.argmax(1)==held)),
                            "allowed_accuracy":float(np.mean(b.argmax(1)==allowed)),
                            "held_logit_minus_other_present":margin(a),
                            "held_logit_minus_other_present_on_allowed":margin(b),
                            "held_logit_response_to_payload_change":float(np.mean(a[np.arange(n),held]-b[np.arange(n),held])),
                            "paired_both_correct":float(np.mean((a.argmax(1)==held)&(b.argmax(1)==allowed)))}
    return dict(run=run.name,seed=receipt["seed"],variant=receipt["variant"],trained_recode=config.recode,n=n,tests=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("runs/exclusion_diagnostic.json"))
    p.add_argument("--n",type=int,default=512)
    args=p.parse_args()
    reports=[]
    for run in args.runs:
        report=diagnostic(run,args.n);reports.append(report)
        print(run.name,report["tests"])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(reports,indent=2))
if __name__=="__main__":
    main()
