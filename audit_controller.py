"""Frozen crossed-cue and amplitude interventions.

Change the rule in just one stream while holding operands, keys, positions,
read mask, weights and all other features fixed. No refitting. Report
follow-controller vs follow-content vs neither on changed-answer pairs,
and on the subset where both canonical (congruent) trials were correct.
"""
import argparse,json
from pathlib import Path
import numpy as np
from cortical import Config
from development import DevelopmentalTransformer,MODES
from development_tasks import BalancedTask


def run_audit(run):
    report=json.loads((run/"report.json").read_text())
    mode=report["variant"]
    if mode not in MODES:
        return None
    c=Config(**report["config"]);t=BalancedTask(c,report["kind"])
    m=DevelopmentalTransformer(c,t.input_dim,t.classes,t.cue_channels,
                               seed=report["seed"],recurrent=mode!="isolated")
    m.load(run/"weights.npz")
    e=float(mode=="exposed")
    def predict(content,read,control=None,**kw):
        return m.forward(content,read,exposure=e,control_drive=control,**kw).data.argmax(1)
    scores={}
    for ood in (False,True):
        batch=t.batch(np.random.default_rng(report["seed"]+73000+int(ood)),
                      report["eval_size"],ood,absent_rate=0.)
        x,r,y,meta=batch
        pred=predict(x,r)
        name="held_layout" if ood else "iid"
        s=dict(canonical_accuracy=float(np.mean(pred==y)))
        if t.rules:
            a,_,ay,_=t.counterfactual(batch,"rule",1)
            p2=predict(a,r)
            mask=y!=ay
            clean=mask&(pred==y)&(p2==ay)
            def classify(p,content_y,control_y,selection):
                n=int(selection.sum())
                if not n:
                    return dict(n=0,controller=None,content=None,neither=None)
                follow_ctrl=p[selection]==control_y[selection]
                follow_content=p[selection]==content_y[selection]
                return dict(n=n,controller=float(follow_ctrl.mean()),
                            content=float(follow_content.mean()),
                            neither=float((~(follow_ctrl|follow_content)).mean()))
            # 2 reciprocal directions, same underlying pair.
            only_ctrl=predict(x,r,a)
            only_content=predict(a,r,x)
            # Replay the alternate controller field exclusively into its query
            # branch or its scalar MLP gain branch, retaining the original
            # content cue. Downstream state changes are allowed to propagate.
            _,alt_states,_=m.forward(a,r,exposure=e,details=True)
            query_only=predict(x,r,query_states=alt_states)
            recode_only=predict(x,r,recode_states=alt_states)
            s["crossed_rule"]={
                "control_changed":classify(only_ctrl,y,ay,mask),
                "content_changed":classify(only_content,ay,y,mask),
                "control_changed_both_canonical_correct":classify(only_ctrl,y,ay,clean),
                "content_changed_both_canonical_correct":classify(only_content,ay,y,clean),
                "query_only_both_canonical_correct":classify(query_only,y,ay,clean),
                "recode_only_both_canonical_correct":classify(recode_only,y,ay,clean),
                "eligible":int(mask.sum()),"both_canonical_correct":int(clean.sum())}
        # Test which stream is sensitive to weak cue. This is a causal split
        # of the ordinary stress evaluation, not a learned robustness fix.
        weak=t.stress(x,cue_scale=.25)
        s["cue_quarter"]={
            "both_weak":float(np.mean(predict(weak,r)==y)),
            "content_weak_only":float(np.mean(predict(weak,r,x)==y)),
            "control_weak_only":float(np.mean(predict(x,r,weak)==y))}
        scores[name]=s
    return dict(variant=mode,seed=report["seed"],kind=report["kind"],scores=scores)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs",type=Path,nargs="+",help="directories holding per-arm checkpoints")
    p.add_argument("--out",type=Path,default=Path("runs/controller_audit.json"))
    args=p.parse_args()
    reports=[]
    for parent in args.run_dirs:
        for path in sorted(parent.glob("*/report.json")):
            r=run_audit(path.parent)
            if r is not None:
                reports.append(r)
                cross=r["scores"]["held_layout"].get("crossed_rule")
                if cross:
                    print(r["kind"],r["variant"],r["seed"],cross["control_changed_both_canonical_correct"],cross["content_changed_both_canonical_correct"])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(reports,indent=2))
if __name__=="__main__":
    main()
