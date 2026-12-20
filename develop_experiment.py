"""Matched CPU comparison: independent-payload benchmark and controller development.

The old files/results are unchanged. Test sets are fixed, not used to select
checkpoints. JSON contains all attempted variants, including failures.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from autodiff import Adam,cross_entropy
from cortical import Config,CorticalTransformer
from development import DevelopmentalTransformer,MODES,exposure_at
from development_tasks import BalancedTask

VARIANTS=("original","no_recode",*MODES)

def forward(model,x,r,mode,exposure=None,**kw):
    if mode in ("original","no_recode"):
        return model.forward(x,r,**kw)
    return model.forward(x,r,exposure=float(mode=="exposed") if exposure is None else exposure,**kw)

def metrics(model,task,batch,mode,exposure=None,**kw):
    x,r,y,meta=batch
    logits,trace=forward(model,x,r,mode,exposure,trace=True,**kw)
    guess=logits.data.argmax(-1)
    known=y!=task.absent
    def acc(mask):
        return float(np.mean(guess[mask]==y[mask])) if mask.any() else None
    rules=np.asarray([m["rule"] for m in meta])
    return dict(accuracy=float(np.mean(guess==y)),known=acc(known),absent=acc(~known),
                n=len(y),loss=float(cross_entropy(logits,y).data),
                max_gain=max(t["max_gain_sum"] for t in trace),
                by_rule={str(i):acc(known & (rules==i)) for i in range(task.rules)})

def panel(model,task,batch,mode,kind,exposure=None):
    """Match counterfactual trials with different correct answers.
    Full payload panel tests every possible desired answer at same context.
    Rule panel tests every operation on exactly the same data.
    """
    x,r,y,_=batch
    shifts=task.values if kind=="payload" else task.rules
    iscontroller=mode in MODES
    base=None
    all_correct=np.ones(len(y),bool)
    total=0;correct=0; changed_control=[];changed_gain=[];pair_ok=[];different_n=0
    for s in range(shifts):
        xx,rr,yy,_=task.counterfactual(batch,kind,s)
        if iscontroller:
            logits,cc,gg=forward(model,xx,rr,mode,exposure,details=True)
            if s==0:
                base=cc;g0=gg
            else:
                changed_control.append(float(np.sqrt(np.mean((cc-base)**2))))
                changed_gain.append(float(np.sqrt(np.mean((gg-g0)**2))))
        else:
            logits=forward(model,xx,rr,mode,exposure)
        good=logits.data.argmax(-1)==yy
        all_correct &= good
        correct+=int(good.sum());total+=len(yy)
        if s==0:
            base_good=good
        else:
            different=yy!=y
            different_n+=int(different.sum())
            pair_ok.extend((good[different]&base_good[different]).tolist())
    return dict(per_trial_accuracy=correct/total,all_alternatives_correct=float(all_correct.mean()),
                changed_answer_pair_accuracy=float(np.mean(pair_ok)) if pair_ok else None,
                changed_answer_pairs=different_n,contexts=len(y),
                controller_rms_change=float(np.mean(changed_control)) if changed_control else None,
                recode_gain_rms_change=float(np.mean(changed_gain)) if changed_gain else None)

def train_one(config,variant,seed,args):
    task=BalancedTask(config,args.task)
    if variant in ("original","no_recode"):
        model=CorticalTransformer(replace(config,recode=variant!="no_recode"),task.input_dim,task.classes,seed)
    else:
        model=DevelopmentalTransformer(config,task.input_dim,task.classes,task.cue_channels,
                                        seed=seed,recurrent=variant!="isolated")
    rng=np.random.default_rng(seed+1000)
    opt=Adam(model.params.values(),lr=args.lr)
    val=task.batch(np.random.default_rng(seed+2000),args.eval_size)
    iid=task.batch(np.random.default_rng(seed+3000),args.eval_size)
    ood=task.batch(np.random.default_rng(seed+4000),args.eval_size,ood=True)
    matched=task.batch(np.random.default_rng(seed+5000),args.eval_size,absent_rate=0.)
    matched_ood=task.batch(np.random.default_rng(seed+6000),args.eval_size,ood=True)
    history=[]; t0=time.perf_counter();exposures=[]
    for step in range(1,args.train_steps+1):
        x,r,y,_=task.batch(rng,args.batch)
        e=exposure_at(variant,step,args.train_steps) if variant in MODES else 0.
        exposures.append(e)
        logits=forward(model,x,r,variant,e,train=True)
        loss=cross_entropy(logits,y)
        loss.backward();grad=opt.step()
        if step==1 or step%args.log_every==0 or step==args.train_steps:
            # For curriculum variants report both native stage and adult/isolated.
            v=metrics(model,task,val,variant,e)
            adult=metrics(model,task,val,variant,0.) if variant in MODES and e else v
            history.append(dict(step=step,exposure=e,loss=float(loss.data),grad_norm=grad,
                                val_accuracy=v["accuracy"],adult_val_accuracy=adult["accuracy"]))
            print(f"{args.task:7s} {variant:11s} seed={seed} step={step:4d} exposure={e:.2f} val={v['accuracy']:.3f} adult={adult['accuracy']:.3f}",flush=True)
    scores=dict(iid=metrics(model,task,iid,variant),
                held_layout=metrics(model,task,ood,variant))
    for label,batch in (("iid",matched),("held_layout",matched_ood)):
        for kind in (["payload","rule"] if task.rules else ["payload"]):
            scores[f"{label}_{kind}_panel"]=panel(model,task,batch,variant,kind)
    x,r,y,m=iid
    scores["stress"]={}
    for scale in (.25,.5,2.,4.):
        for kind in ("cue_uniform","cue_direction","cue_ratio","value"):
            cue_mode={"cue_uniform":"uniform","cue_direction":"direction_only",
                      "cue_ratio":"query_rule_only","value":"query_rule_only"}[kind]
            xx=task.stress(x,cue_scale=scale if kind!="value" else 1.,
                          value_scale=scale if kind=="value" else 1.,cue_mode=cue_mode)
            scores["stress"][f"{kind}_{scale:g}"]=metrics(model,task,(xx,r,y,m),variant)
        # Backwards compatibility for old report readers, not pure amplitude.
        scores["stress"][f"cue_{scale:g}"]=scores["stress"][f"cue_ratio_{scale:g}"]
    if variant in MODES:
        scores["acute"]={}
        for name,e,off in (("disconnected",0.,False),("sensory_connected",1.,False),("controller_off",0.,True)):
            scores["acute"][name]=dict(iid=metrics(model,task,iid,variant,e,control_off=off),
                                       held_layout=metrics(model,task,ood,variant,e,control_off=off))
    directory=args.out/f"{variant}_seed{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    model.save(directory/"weights.npz")
    report=dict(config=asdict(model.c),variant=variant,seed=seed,kind=args.task,
                param_count=model.parameter_count(),train_steps=args.train_steps,batch=args.batch,
                lr=args.lr,eval_size=args.eval_size,mean_training_exposure=float(np.mean(exposures)),
                exposure_eval=float(variant=="exposed"),history=history,scores=scores,
                seconds=time.perf_counter()-t0)
    (directory/"report.json").write_text(json.dumps(report,indent=2))
    print(f"FINAL {args.task} {variant} {seed} iid={scores['iid']['accuracy']:.3f} layout={scores['held_layout']['accuracy']:.3f} payload_all={scores['held_layout_payload_panel']['all_alternatives_correct']:.3f}",flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=["lookup","switch","mixed"],default="mixed")
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--train-steps",type=int,default=700)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--eval-size",type=int,default=256)
    p.add_argument("--width",type=int,default=24)
    p.add_argument("--heads",type=int,default=2)
    p.add_argument("--depth",type=int,default=2)
    p.add_argument("--rows",type=int,default=2)
    p.add_argument("--cols",type=int,default=2)
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--log-every",type=int,default=100)
    p.add_argument("--out",type=Path,default=None)
    args=p.parse_args()
    if min(args.train_steps,args.batch,args.eval_size,args.log_every)<1:
        p.error("positive train/eval/batch/log sizes required")
    if args.out is None:
        args.out=Path("runs")/("develop-"+args.task+"-"+time.strftime("%Y%m%d-%H%M%S"))
    args.out.mkdir(parents=True,exist_ok=True)
    config=Config(depth=args.depth,rows=args.rows,cols=args.cols,width=args.width,heads=args.heads,steps=args.steps)
    reports=[]
    for seed in args.seeds:
        for v in args.variants:
            reports.append(train_one(config,v,seed,args))
            (args.out/"summary.json").write_text(json.dumps(reports,indent=2))
    print("Saved",args.out)
if __name__=="__main__":
    main()
