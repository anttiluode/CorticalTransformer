"""Intervene on a *frozen* trained circuit without refitting anything."""
from dataclasses import replace
import argparse
from pathlib import Path
import json
import numpy as np
from cortical import Config,CorticalTransformer
from experiment import inspect, VARIANTS
from tasks import RoutingTask,RuleTask

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="individual trained run directory")
    args=parser.parse_args()
    receipt=json.loads((args.run/"report.json").read_text())
    c=Config(**receipt["config"])
    kind=receipt["task"].get("name","lookup")
    task=(RoutingTask if kind=="lookup" else RuleTask)(c)
    seed=receipt["seed"]
    n=receipt["eval_size"]
    iid=task.batch(np.random.default_rng(receipt["task"]["iid_rng"]),n)
    ood=task.batch(np.random.default_rng(receipt["task"]["ood_rng"]),n,ood=True)
    results={}
    # Compare one intervention at a time to the exact trained configuration.
    arms={"unchanged":{},**{k:v for k,v in VARIANTS.items() if k!="lattice"}}
    for arm,delta in arms.items():
        model=CorticalTransformer(replace(c,**delta),task.input_dim,task.classes,seed)
        model.load(args.run/"weights.npz")
        results[arm]={"config":dict(delta),"iid":inspect(model,task,iid),
                      "ood":inspect(model,task,ood)}
        print(f"{arm:15} IID {results[arm]['iid']['accuracy']:.3f} "
              f"OOD {results[arm]['ood']['accuracy']:.3f}")
    out={"scope":"acute intervention after training; no retraining; same IID/OOD examples",
         "source_variant":receipt["variant"],"seed":seed,"task":kind,"results":results}
    (args.run/"acute.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
