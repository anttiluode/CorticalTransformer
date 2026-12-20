"""Frozen long-horizon stress and measured slow-state retention constants."""
import argparse,json
from pathlib import Path
import numpy as np
from cortical import Config
from development import DevelopmentalTransformer
from slow_controller import SlowRuleTransformer
from development_tasks import BalancedTask
from persistence import evaluate

def run(path,length,n):
    r=json.loads((path/"report.json").read_text())
    c=Config(**r["config"]);t=BalancedTask(c,"switch");seed=r["seed"]
    mode=r.get("memory","fast")
    if mode=="slow":
        m=SlowRuleTransformer(c,t.input_dim,t.classes,t.cue_channels,t.rule_slice,seed)
    else:
        m=DevelopmentalTransformer(c,t.input_dim,t.classes,t.cue_channels,seed,recurrent=True)
    m.load(path/"weights.npz")
    z=evaluate(m,t,seed+97200,"carry",n,length,length//2,True)
    result=dict(seed=seed,memory=mode,n=n,length=length,held_layout=z)
    if mode=="slow":
        b=float(m.params["slow_bias"].data[0])
        w=m.params["slow_gate"].data[:,0]
        leak=float(1/(1+np.exp(-b)))
        retain=1-leak
        result.update(leak_per_silent_trial=leak,retention_per_silent_trial=retain,
                      amplitude_half_life_trials=float(np.log(.5)/np.log(retain)),
                      write_gate=(1/(1+np.exp(-(w+b)))).tolist())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs",type=Path,nargs="+")
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--out",type=Path,default=Path("runs/memory_horizon.json"))
    a=p.parse_args()
    rows=[]
    for parent in a.run_dirs:
        for path in sorted(parent.glob("*/report.json")):
            z=run(path.parent,a.length,a.n);rows.append(z)
            print(z["memory"],z["seed"],"silent",z["held_layout"]["mean_silent"],"half-life",z.get("amplitude_half_life_trials"),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    main()
