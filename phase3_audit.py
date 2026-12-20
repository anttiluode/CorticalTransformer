"""Frozen amplitude/ratio and held-layout controls.

Uniform scaling multiplies ALL controller cue channels, including role.
Direction-only manipulation rescales query/rule relative to role, then
restores the original cue-vector norm at each active node.
Layout intervention moves the exact same key, payload, and rule between
allowed and withheld source positions by swapping two entire sensory rows.
"""
import argparse,json
from pathlib import Path
import numpy as np
from cortical import Config,CorticalTransformer
from development import DevelopmentalTransformer,MODES
from development_tasks import BalancedTask

def cue_intervention(task,x,scale,kind):
    return task.stress(x,cue_scale=scale,cue_mode=kind)


def moved_layout(task,batch):
    x,r,y,meta=batch
    a=x.copy()
    for i,m in enumerate(meta):
        held=m["source_node"]
        if held!=task.held_source(m["cue_node"]%task.sources):
            raise ValueError("expected held layout frame")
        # A deterministic alternate allowed source (no label dependency).
        allowed=(held+1)%task.sources
        a[i,[held,allowed],:]=a[i,[allowed,held],:]
    return a,r,y

def margin(logits,y,classes):
    p=logits[:,:classes];true=p[np.arange(len(y)),y]
    return true-(p.sum(1)-true)/(classes-1)

def run(path):
    rep=json.loads((path/"report.json").read_text())
    mode=rep["variant"];c=Config(**rep["config"]);t=BalancedTask(c,rep["kind"])
    is_ctl=mode in MODES
    if is_ctl:
        m=DevelopmentalTransformer(c,t.input_dim,t.classes,t.cue_channels,rep["seed"],recurrent=mode!="isolated")
    else:
        m=CorticalTransformer(c,t.input_dim,t.classes,rep["seed"])
    m.load(path/"weights.npz")
    def logits(x,r,control=None):
        if is_ctl:
            return m.forward(x,r,exposure=float(mode=="exposed"),control_drive=control).data
        return m.forward(x,r).data
    seed=rep["seed"]
    n=rep["eval_size"]
    result=dict(variant=mode,seed=seed,kind=rep["kind"],width=c.width,params=m.parameter_count())
    if is_ctl:
        scores={}
        for name,ood in (("iid",False),("held_layout",True)):
            x,r,y,_=t.batch(np.random.default_rng(seed+73000+int(ood)),n,ood,absent_rate=0.)
            base=logits(x,r).argmax(1)
            rows=[]
            for scale in (.1,.25,.5,1.,2.,4.):
                for kind in ("uniform","query_rule_only","direction_only","flag_only"):
                    a=cue_intervention(t,x,scale,kind)
                    z=logits(x,r,a).argmax(1)
                    mask=t.cue_channels.astype(bool)
                    active=x[:,:,mask].reshape(-1,int(mask.sum()))
                    changed=a[:,:,mask].reshape(active.shape)
                    keep=(np.linalg.norm(active,axis=1)>0)
                    q=active[keep];p=changed[keep]
                    cos=(q*p).sum(1)/(np.linalg.norm(q,axis=1)*np.linalg.norm(p,axis=1))
                    ratio=np.linalg.norm(p,axis=1)/np.linalg.norm(q,axis=1)
                    rows.append(dict(scale=scale,kind=kind,accuracy=float((z==y).mean()),
                                     mean_cue_norm_ratio=float(ratio.mean()),mean_cue_cosine=float(cos.mean())))
            scores[name]=dict(baseline=float((base==y).mean()),sweep=rows)
        result["cue_sweep"]=scores
    batch=t.batch(np.random.default_rng(seed+91010),n*2,True,absent_rate=0.)
    x,r,y,_=batch
    a,_,_=moved_layout(t,batch)
    h=logits(x,r);l=logits(a,r)
    hc=h.argmax(1)==y;lc=l.argmax(1)==y
    g1=margin(h,y,t.values);g2=margin(l,y,t.values)
    result["layout_swap"]=dict(n=len(y),held_accuracy=float(hc.mean()),
                               allowed_accuracy=float(lc.mean()),
                               both_correct=float((hc&lc).mean()),
                               allowed_correct_held_wrong=float((lc&~hc).mean()),
                               held_correct_allowed_wrong=float((hc&~lc).mean()),
                               held_true_logit_gap=float(g1.mean()),
                               allowed_true_logit_gap=float(g2.mean()),
                               paired_gap_held_minus_allowed=float((g1-g2).mean()))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("runs/phase3_audit.json"))
    a=p.parse_args()
    rows=[]
    for parent in a.run_dirs:
        for path in sorted(parent.glob("*/report.json")):
            z=run(path.parent);rows.append(z)
            print(z["kind"],z["variant"],z["seed"],z["layout_swap"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    main()
