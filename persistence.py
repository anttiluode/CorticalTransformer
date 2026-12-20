"""Cross-trial rule memory: fresh keys, layouts, operands; intermittent rule cue.

The rule is present in the controller only at write pulses. Content never
receives it, even at writes. The next trial receives fresh sensory operands
and fresh query; only the controller's neural state may survive. No hidden
target or rule metadata is passed to the model. The explicit input latch is
a positive control, not an emergent memory result.
"""
import argparse,json,time,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
from autodiff import Adam,cross_entropy
from cortical import Config
from development import DevelopmentalTransformer
from development_tasks import BalancedTask
from slow_controller import SlowRuleTransformer

def sequence(task,rng,batch,length,ood=False,switch=None):
    """Independent query, cue position, keys and operands each frame.
    Random initial rule per sequence. A switch pulse flips that rule midway.
    """
    if switch is not None and not 0<switch<length:
        raise ValueError("switch must be interior")
    rules=rng.integers(2,size=batch)
    for t in range(length):
        pulse=t==0 or t==switch
        if t==switch:
            rules=1-rules
        x,r,_,meta=task.batch(rng,batch,ood,absent_rate=0.)
        x[:,:,task.rule_slice]=0
        y=np.empty(batch,np.int64)
        for i,m in enumerate(meta):
            source=m["source_node"]
            y[i]=task.answer(m["a"][source],m["b"][source],int(rules[i]))
        cue=x.copy()
        if pulse:
            cue[np.arange(batch),r.argmax(1),task.rule_slice.start+rules]=1
        # The rule is never in the content drive. Only this pulse changes
        # the controller input; next frame does NOT contain the active rule.
        yield x,r,y,cue,pulse

def rollout(model,task,frames,mode,train=False,initial=None):
    ctrl=initial
    latch=None
    outputs=[]
    for x,r,y,cue,pulse in frames:
        if mode=="latch":
            # Explicit, non-neural register storing only OBSERVED pulse bits.
            if pulse:
                latch=cue[:,:,task.rule_slice].sum(1)
            cc=cue.copy()
            cc[np.arange(len(y)),r.argmax(1),task.rule_slice]=latch
            prediction,ctrl=model.forward(x,r,control_drive=cc,train=train,return_control=True)
        else:
            prev=ctrl if mode=="carry" else None
            prediction,ctrl=model.forward(x,r,control_drive=cue,train=train,
                                           initial_control=prev,return_control=True)
        outputs.append((prediction,y,ctrl))
    return outputs

def evaluate(model,task,seed,mode,n=256,length=12,switch=6,ood=False):
    frames=list(sequence(task,np.random.default_rng(seed),n,length,ood,switch))
    pred=rollout(model,task,frames,mode)
    acc=[float(np.mean(z.data.argmax(1)==y)) for z,y,_ in pred]
    mem_norm=[float(np.sqrt(np.mean(c.data**2))) for _,_,c in pred]
    # Compare against previous rule on switched write with same fresh operands;
    # reconstruct the alternate target from the content drive, no label leak.
    x,r,y,_,_=frames[switch]
    g=pred[switch][0].data.argmax(1)
    old=[]
    for i in range(len(y)):
        q=x[i,r[i].argmax(),task.qslice.start:task.qslice.start+task.keys].argmax()
        source=int(np.flatnonzero(x[i,:task.sources,q])[0])
        a=x[i,source,task.keys:task.keys+task.values].argmax()
        b=x[i,source,task.keys+task.values:task.keys+2*task.values].argmax()
        old.append(b if y[i]==a else a)
    old=np.array(old);different=old!=y
    return dict(accuracy=acc,mean_silent=float(np.mean([a for t,a in enumerate(acc) if t not in (0,switch)])),
                write_accuracy=float(np.mean([acc[0],acc[switch]])),
                switch_new=float(np.mean(g[different]==y[different])) if different.any() else None,
                switch_old=float(np.mean(g[different]==old[different])) if different.any() else None,
                n_switch_distinct=int(different.sum()),state_rms=mem_norm)

def train(seed,args):
    init=args.checkpoints/f"recurrent_seed{seed}"
    old=json.loads((init/"report.json").read_text())
    c=Config(**old["config"]);task=BalancedTask(c,"switch")
    if args.memory=="slow":
        model=SlowRuleTransformer(c,task.input_dim,task.classes,task.cue_channels,task.rule_slice,seed)
        model.load_base(init/"weights.npz")
    else:
        model=DevelopmentalTransformer(c,task.input_dim,task.classes,task.cue_channels,seed,recurrent=True)
        model.load(init/"weights.npz")
    def audit():
        return {name:{mode:evaluate(model,task,seed+83000+int(ood),mode,args.eval_size,args.eval_length,args.eval_length//2,ood)
                      for mode in ("carry","reset","latch")} for name,ood in (("iid",False),("held_layout",True))}
    frozen=audit()
    print("FROZEN",seed,[(m,round(frozen["held_layout"][m]["mean_silent"],3)) for m in ("carry","reset","latch")],flush=True)
    opt=Adam(model.params.values(),lr=args.lr)
    rng=np.random.default_rng(seed+82000)
    history=[];start=time.perf_counter()
    for step in range(1,args.train_steps+1):
        # Vary write timing so the fixed sequence position is not the rule.
        switch=int(rng.integers(1,args.length)) if rng.random()<.75 else None
        frames=sequence(task,rng,args.batch,args.length,False,switch)
        outputs=rollout(model,task,frames,"carry",train=True)
        loss=sum(cross_entropy(z,y) for z,y,_ in outputs)/args.length
        loss.backward();grad=opt.step()
        if step==1 or step%args.log_every==0 or step==args.train_steps:
            ac=[float(np.mean(z.data.argmax(1)==y)) for z,y,_ in outputs]
            history.append(dict(step=step,loss=float(loss.data),train_accuracy=float(np.mean(ac)),grad=grad))
            print("TRAIN",seed,step,round(float(loss.data),3),[round(a,2) for a in ac],flush=True)
    trained=audit()
    # Long horizon, never seen in training, no additional fitting.
    long={m:evaluate(model,task,seed+84000,m,args.eval_size,32,16,True)
          for m in ("carry","reset","latch")}
    result=dict(seed=seed,memory=args.memory,params=model.parameter_count(),config=asdict(c),steps=args.train_steps,
                batch=args.batch,train_length=args.length,eval_length=args.eval_length,
                eval_size=args.eval_size,lr=args.lr,history=history,frozen=frozen,trained=trained,
                held_layout_32=long,seconds=time.perf_counter()-start)
    out=args.out/f"seed{seed}";out.mkdir(parents=True,exist_ok=True)
    model.save(out/"weights.npz");(out/"report.json").write_text(json.dumps(result,indent=2))
    print("FINAL",seed,[(m,round(trained["held_layout"][m]["mean_silent"],3),round(long[m]["mean_silent"],3)) for m in ("carry","reset","latch")],flush=True)
    return result

def main():
    sys.setrecursionlimit(10000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory",choices=["fast","slow"],default="fast")
    p.add_argument("--checkpoints",type=Path,default=Path("runs/develop_switch"))
    p.add_argument("--out",type=Path,default=Path("runs/persistence"))
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--train-steps",type=int,default=450)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--length",type=int,default=4)
    p.add_argument("--eval-length",type=int,default=12)
    p.add_argument("--eval-size",type=int,default=256)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--log-every",type=int,default=75)
    a=p.parse_args()
    if min(a.length,a.eval_length)<2 or min(a.batch,a.eval_size,a.train_steps,a.log_every)<1:
        p.error("invalid size")
    a.out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for seed in a.seeds:
        reports.append(train(seed,a))
        (a.out/"summary.json").write_text(json.dumps(reports,indent=2))
if __name__=="__main__":
    main()
