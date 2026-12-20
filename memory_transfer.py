"""Frozen transplant of a remembered command between unrelated histories.

Donor histories have unrelated keys, payloads and cue positions but matching
or opposite initial rule. Neither donor nor recipient receives a new rule on
the target trial. All accuracies below use distinct A/B pairs.
"""
import argparse,json
from pathlib import Path
import numpy as np
from cortical import Config
from development import DevelopmentalTransformer
from slow_controller import SlowRuleTransformer
from development_tasks import BalancedTask
from persistence import rollout

def history(task,rng,rule,length,ood=True):
    n=len(rule);frames=[]
    for t in range(length):
        x,r,_,meta=task.batch(rng,n,ood,absent_rate=0.)
        x[:,:,task.rule_slice]=0
        cue=x.copy()
        if t==0:
            cue[np.arange(n),r.argmax(1),task.rule_slice.start+rule]=1
        a=np.array([m["a"][m["source_node"]] for m in meta])
        b=np.array([m["b"][m["source_node"]] for m in meta])
        y=np.where(rule==0,a,b)
        frames.append((x,r,y,cue,t==0))
    return frames

def audit(path,n=256):
    receipt=json.loads((path/"report.json").read_text())
    c=Config(**receipt["config"]);t=BalancedTask(c,"switch")
    seed=receipt["seed"];slow=receipt.get("memory","fast")=="slow"
    if slow:
        m=SlowRuleTransformer(c,t.input_dim,t.classes,t.cue_channels,t.rule_slice,seed)
    else:
        m=DevelopmentalTransformer(c,t.input_dim,t.classes,t.cue_channels,seed,recurrent=True)
    m.load(path/"weights.npz")
    rng=np.random.default_rng(seed+99111)
    rule=rng.integers(2,size=n)
    recipient=history(t,np.random.default_rng(seed+99112),rule,16)
    same=history(t,np.random.default_rng(seed+99113),rule,16)
    opposite=history(t,np.random.default_rng(seed+99113),1-rule,16)
    alt=history(t,np.random.default_rng(seed+99112),1-rule,16)
    rec=rollout(m,t,recipient,"carry")
    sd=rollout(m,t,same,"carry");od=rollout(m,t,opposite,"carry")
    results=[]
    for d in (1,3,5,15):
        x,r,y,cue,_=recipient[d]
        yy=alt[d][2]
        distinct=y!=yy
        def pred(state):
            return m.forward(x,r,control_drive=cue,initial_control=state).data.argmax(1)
        p0=rec[d][0].data.argmax(1)
        p1=pred(sd[d-1][2])
        p2=pred(od[d-1][2])
        p3=pred(None)
        def acc(p,target):return float((p[distinct]==target[distinct]).mean())
        results.append(dict(delay=d,n_distinct=int(distinct.sum()),
                            own_rule=acc(p0,y),same_rule_donor=acc(p1,y),
                            opposite_rule_donor_follows_donor=acc(p2,yy),
                            opposite_rule_donor_follows_recipient=acc(p2,y),
                            reset=acc(p3,y),
                            both_donor_directions_correct=float(((p1==y)&(p2==yy))[distinct].mean())))
    return dict(seed=seed,memory="slow" if slow else "fast",results=results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("runs/memory_transfer.json"))
    a=p.parse_args()
    rows=[]
    for parent in a.run_dirs:
        for path in sorted(parent.glob("*/report.json")):
            z=audit(path.parent);rows.append(z)
            print(z["memory"],z["seed"],z["results"],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    main()
