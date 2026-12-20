"""Train/evaluate the lattice and matched mechanism ablations on CPU."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import time
import numpy as np
from autodiff import Adam,cross_entropy
from cortical import Config,CorticalTransformer
from tasks import RoutingTask,RuleTask

VARIANTS={
    "lattice":{},
    "independent":{"gain":"independent"},
    "softmax":{"gain":"softmax"},
    "no_recode":{"recode":False},
    "no_feedback":{"feedback":False},
    "feedforward":{"topology":"feedforward","feedback":False},
    "stack":{"topology":"stack"},
    "dense":{"topology":"dense"},
}

def inspect(model,task,batch,**kwargs):
    x,read,y,meta=batch
    pred,trace=model.forward(x,read,trace=True,**kwargs)
    logits=pred.data
    guess=logits.argmax(-1)
    known=y!=task.absent
    def acc(mask):
        return float(np.mean(guess[mask]==y[mask])) if mask.any() else None
    result={"accuracy":acc(np.ones(len(y),bool)),
            "known_accuracy":acc(known),
            "absent_accuracy":acc(~known),
            "n":int(len(y)),"n_known":int(known.sum()),"n_absent":int((~known).sum()),
            "majority_baseline":float(np.bincount(y,minlength=task.classes).max()/len(y)),
            "loss":float(cross_entropy(pred,y).data),
            "max_gain_sum":max(t["max_gain_sum"] for t in trace),
            "mean_gain_sum":float(np.mean([t["mean_gain_sum"] for t in trace])),
            "mean_state_rms":float(np.mean([t["state_rms"] for t in trace])),
            "mean_null":None if trace[0]["mean_null"] is None else float(np.mean([t["mean_null"] for t in trace]))}
    if type(task) is RoutingTask:
        q=np.array([m["query"] for m in meta])%task.values
        pl=logits[:,:task.values]
        held_logit=pl[np.arange(len(y)),q]
        margin=held_logit-(pl.sum(1)-held_logit)/(task.values-1)
        on_class=known&(y==q)
        result["excluded_class_diagnostic"]={
            "n_present":int(known.sum()),"n_true_qmod":int(on_class.sum()),
            "prediction_rate_qmod":float((guess[known]==q[known]).mean()) if known.any() else None,
            "accuracy_true_qmod":acc(on_class),
            "qmod_logit_minus_other_payloads":float(margin[known].mean()) if known.any() else None,
            "qmod_gap_true_qmod":float(margin[on_class].mean()) if on_class.any() else None}
    return result

def train_one(config,variant,seed,args,out):
    config=replace(config,**VARIANTS[variant])
    task=(RoutingTask if args.task=='lookup' else RuleTask)(config)
    model=CorticalTransformer(config,task.input_dim,task.classes,seed)
    opt=Adam(model.params.values(),lr=args.lr)
    train_rng=np.random.default_rng(seed+1000)
    val=task.batch(np.random.default_rng(seed+2000),args.eval_size)
    # Evaluation RNGs are separate and fixed before optimization.
    iid=task.batch(np.random.default_rng(seed+3000),args.eval_size)
    ood=task.batch(np.random.default_rng(seed+4000),args.eval_size,ood=True)
    t0=time.perf_counter()
    history=[]
    for step in range(1,args.train_steps+1):
        x,read,y,_=task.batch(train_rng,args.batch)
        logits=model.forward(x,read,train=True)
        loss=cross_entropy(logits,y)
        loss.backward()
        grad=opt.step()
        if step==1 or step%args.log_every==0 or step==args.train_steps:
            v=inspect(model,task,val)
            history.append({"step":step,"train_loss":float(loss.data),"grad_norm":grad,
                            "val_accuracy":v["accuracy"],"val_known":v["known_accuracy"],
                            "val_absent":v["absent_accuracy"]})
            print(f"{variant:12} seed {seed} step {step:4} loss {float(loss.data):.3f} "
                  f"val {v['accuracy']:.3f} known {fmt_rate(v['known_accuracy'])} "
                  f"absent {fmt_rate(v['absent_accuracy'])}",flush=True)
    stress={}
    for scale in (.25,.5,1.,2.,4.,8.):
        x,read,y,meta=iid
        for kind,batch,kw in [
            ("cue",(task.stress(x,cue_scale=scale),read,y,meta),{}),
            ("value",(task.stress(x,value_scale=scale),read,y,meta),{}),
            ("compatibility",iid,{"probe_scale":scale})]:
            stress[f"{kind}_{scale:g}"]=inspect(model,task,batch,**kw)
    scores={"iid":inspect(model,task,iid),"ood_held_key_value_pair":inspect(model,task,ood),
            "stress":stress}
    # Select a deterministic first IID item, not the best outcome.
    x,read,y,meta=iid
    logits,diary=model.forward(x[:1],read[:1],trace=True)
    trace={"coords":model.coords.tolist(),"adj":model.adj.astype(int).tolist(),
           "variant":variant,"seed":seed,"config":asdict(config),
           "example":meta[0],"predicted":int(logits.data.argmax(-1)[0]),
           "absent_class":task.absent,"steps":diary}
    run=out/f"{variant}_seed{seed}"
    run.mkdir(parents=True,exist_ok=True)
    model.save(run/"weights.npz")
    (run/"trace.json").write_text(json.dumps(trace,indent=2))
    from viewer import write_viewer
    write_viewer(trace,run/"trace.html")
    report={"config":asdict(config),"variant":variant,"seed":seed,
            "params":model.parameter_count(),"train_steps":args.train_steps,
            "batch":args.batch,"eval_size":args.eval_size,"lr":args.lr,
            "task":{"name":args.task,"keys":task.keys,"payload_classes":task.values,
                    "absent_class":task.absent,
                    "held_pair_definition":("key k, payload k modulo payload_classes" if args.task=="lookup" else "key k, fields a,b with b=(a+k) modulo payload_classes"),
                    "train_rng":seed+1000,"validation_rng":seed+2000,
                    "iid_rng":seed+3000,"ood_rng":seed+4000},
            "history":history,"scores":scores,"elapsed_seconds":time.perf_counter()-t0}
    (run/"report.json").write_text(json.dumps(report,indent=2))
    return report

def fmt_rate(x):
    return "n/a" if x is None else f"{x:.3f}"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants",nargs="+",choices=list(VARIANTS),default=["lattice","independent","softmax","stack"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[0])
    parser.add_argument("--task",choices=["lookup","rule"],default="lookup")
    parser.add_argument("--depth",type=int,default=2)
    parser.add_argument("--rows",type=int,default=2)
    parser.add_argument("--cols",type=int,default=2)
    parser.add_argument("--width",type=int,default=24)
    parser.add_argument("--heads",type=int,default=2)
    parser.add_argument("--steps",type=int,default=4,help="synchronous recurrent settling cycles")
    parser.add_argument("--train-steps",type=int,default=400)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--eval-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=.003)
    parser.add_argument("--log-every",type=int,default=100)
    parser.add_argument("--out",type=Path,default=Path("runs")/time.strftime("%Y%m%d-%H%M%S"))
    args=parser.parse_args()
    if min(args.train_steps,args.batch,args.eval_size,args.log_every)<1:
        parser.error("training and evaluation sizes must be positive")
    c=Config(depth=args.depth,rows=args.rows,cols=args.cols,width=args.width,heads=args.heads,steps=args.steps)
    args.out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for seed in args.seeds:
        for variant in args.variants:
            report=train_one(c,variant,seed,args,args.out)
            reports.append(report)
            (args.out/"summary.json").write_text(json.dumps(reports,indent=2))
    print("\nFinal held-out results (no selection on these sets):")
    print(f"{'variant':14} {'seed':>4} {'IID':>7} {'known':>7} {'absent':>7} {'OOD':>7} {'max A':>7}")
    for r in reports:
        i=r["scores"]["iid"];o=r["scores"]["ood_held_key_value_pair"]
        print(f"{r['variant']:14} {r['seed']:4d} {i['accuracy']:7.3f} "
              f"{fmt_rate(i['known_accuracy']):>7} {fmt_rate(i['absent_accuracy']):>7} "
              f"{o['accuracy']:7.3f} {i['max_gain_sum']:7.3f}")
    print("Saved",args.out)

if __name__=="__main__":
    main()
