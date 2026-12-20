"""Per-rule frozen accuracy for any multi-rule development run."""
import argparse,json
from pathlib import Path
import numpy as np
from cortical import Config,CorticalTransformer
from development import DevelopmentalTransformer,MODES
from development_tasks import BalancedTask
from develop_experiment import metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path,default=Path("runs/rule_replay.json"))
    args=p.parse_args()
    rows=[]
    for path in sorted(args.run.glob("*/report.json")):
        j=json.loads(path.read_text())
        c=Config(**j["config"]);t=BalancedTask(c,j["kind"]);v=j["variant"]
        if not t.rules:
            continue
        if v in MODES:
            m=DevelopmentalTransformer(c,t.input_dim,t.classes,t.cue_channels,
                                        seed=j["seed"],recurrent=v!="isolated")
        else:
            m=CorticalTransformer(c,t.input_dim,t.classes,j["seed"])
        m.load(path.parent/"weights.npz")
        ood=t.batch(np.random.default_rng(j["seed"]+4000),j["eval_size"],ood=True)
        iid=t.batch(np.random.default_rng(j["seed"]+3000),j["eval_size"])
        rows.append(dict(variant=v,seed=j["seed"],iid=metrics(m,t,iid,v)["by_rule"],
                         held_layout=metrics(m,t,ood,v)["by_rule"]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2))
    print("Saved",args.out)
if __name__=="__main__":
    main()
