"""Phase 4A: noisy, unsignalled reversals with an outcome-trained controller.

The environment alone knows the target and hidden rule. The controller sees
its own action and a binary (possibly corrupted) outcome AFTER choosing.
A frozen Phase 2 lattice executes internally selected A/B operations. We
cache both possible executions on independent sensory draws for CPU speed;
the controller is never given the cache, correct answer, or rule identity.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from autodiff import Adam, Tensor
from cortical import Config
from development import DevelopmentalTransformer
from development_tasks import BalancedTask


def blank_trials(task, rng, n, held):
    """Condition only on distinct target operands; never exclude label/key pairs."""
    xs, rs, ys = [], [], []
    total = 0
    while total < n:
        x, read, _, meta = task.batch(rng, max(32, int((n-total)*1.5)),
                                     ood=held, absent_rate=0.)
        x[:, :, task.rule_slice] = 0
        target = np.array([[m["a"][m["source_node"]],m["b"][m["source_node"]]]
                           for m in meta])
        keep = np.flatnonzero(target[:,0] != target[:,1])[:n-total]
        xs.append(x[keep]); rs.append(read[keep]); ys.append(target[keep])
        total += len(keep)
    return np.concatenate(xs), np.concatenate(rs), np.concatenate(ys)


def execute_candidates(model, task, x, read, chunk=128):
    output = np.empty((len(x),2),dtype=np.int64)
    for start in range(0,len(x),chunk):
        drive, mask = x[start:start+chunk], read[start:start+chunk]
        for action in (0,1):
            cue = drive.copy()
            cue[np.arange(len(drive)),mask.argmax(1),task.rule_slice.start+action] = 1
            output[start:start+len(drive),action] = model.forward(
                drive,mask,control_drive=cue).data.argmax(1)
    return output


@dataclass
class Pool:
    targets: np.ndarray
    predictions: np.ndarray

    def accuracy_matrix(self):
        # Rows = chosen action, cols = latent rule, both averaged over fresh objects.
        return (self.predictions[:,:,None] == self.targets[:,None,:]).mean(0)

    def label_counts(self):
        return [np.bincount(self.targets[:,i],minlength=5).tolist() for i in (0,1)]


@dataclass
class Scenario:
    rules: np.ndarray
    noise: np.ndarray
    indices: np.ndarray


def scenario(rng, length, batch, pool_size, hazard, noise):
    if not 0 <= hazard < .5 or not 0 <= noise < .5:
        raise ValueError("hazard and noise must be in [0,.5)")
    initial = rng.integers(2,size=(1,batch))
    switches = rng.random((length-1,batch)) < hazard
    rules = (initial+np.concatenate([np.zeros((1,batch),int),
                                     np.cumsum(switches,axis=0)],axis=0))%2
    return Scenario(rules,rng.random((length,batch))<noise,
                    rng.integers(pool_size,size=(length,batch)))


def feedback(targets, predictions, rule, action, noise):
    row = np.arange(len(action))
    success = predictions[row,action] == targets[row,rule]
    return np.logical_xor(success,noise).astype(np.float32)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))


class ErrorController:
    """Scalar signed logit; learn from observed reward prediction loss, not rule labels.

    s predicts the success probability of selecting operation 1. Its negation
    predicts success of operation 0. Signed prediction error updates s.
    Adaptive gain/retention depend on current confidence and surprise;
    the fixed arm learns the same two intercepts without those dependencies.
    This symmetric binary interface is deliberately supplied, not discovered.
    """
    def __init__(self, mode):
        if mode not in ('fixed','adaptive'):
            raise ValueError(mode)
        self.mode = mode
        self.params = {k:Tensor(np.array(v),requires_grad=True) for k,v in
                       [('retain',1.),('gain',-1.)]}
        if mode == 'adaptive':
            self.params.update({k:Tensor(np.array(0.),requires_grad=True)
                                for k in ('retain_conf','retain_error','gain_conf','gain_error')})

    def initial(self,n):
        return np.zeros(n,np.float32)

    def predict(self,s,action):
        return sigmoid((2*action-1)*s)

    def _transition(self,s,action,reward,p):
        # Tensor and ndarray share this exact computation via wrappers below.
        error = reward-((2*action-1)*s).sigmoid()
        confidence = (s*s+1e-6).pow(.5)
        surprise = (error*error+1e-6).pow(.5)
        retain, gain = p['retain'],p['gain']
        if self.mode == 'adaptive':
            retain = retain+p['retain_conf']*confidence+p['retain_error']*surprise
            gain = gain+p['gain_conf']*confidence+p['gain_error']*surprise
        retention = retain.sigmoid()
        precision = 8.*gain.sigmoid()
        return retention*s+precision*(2*action-1)*error

    def update(self,s,action,reward):
        p = {k:Tensor(v.data) for k,v in self.params.items()}
        return self._transition(Tensor(s),Tensor(action),Tensor(reward),p).data

    def loss(self,actions,rewards):
        s = Tensor(self.initial(actions.shape[1]))
        total = Tensor(0.)
        for a,r in zip(actions,rewards):
            a,r = Tensor(a),Tensor(r)
            z = (2*a-1)*s
            total = total+(z.softplus()-r*z).mean()
            s = self._transition(s,a,r,self.params)
        return total/len(actions)

    def weights(self):
        return {k:float(v.data) for k,v in self.params.items()}


class BayesController:
    """Known hazard and pooled P(reward=1 | action, rule), not trial-level truth."""
    def __init__(self,hazard,likelihood):
        self.hazard = hazard
        self.likelihood = np.asarray(likelihood)

    def initial(self,n):
        return np.full(n,.5)

    def predict(self,p,action):
        l = self.likelihood[action]
        return (1-p)*l[:,0]+p*l[:,1]

    def update(self,p,action,reward):
        l = self.likelihood[action]
        l = np.where(reward[:,None]==1,l,1-l)
        numer = p*l[:,1]
        denom = numer+(1-p)*l[:,0]
        post = np.divide(numer,denom,out=p.copy(),where=denom>0)
        return self.hazard+(1-2*self.hazard)*post


class LastEvidence:
    def initial(self,n):
        return np.zeros(n)
    def predict(self,s,a):
        # Prediction confidence chosen using training noise rate; only one observation.
        return sigmoid((2*a-1)*s)
    def __init__(self,noise):
        self.logit = float(np.log((1-noise)/max(noise,1e-6)))
    def update(self,s,a,r):
        return self.logit*(2*a-1)*(2*r-1)


def train_controller(model,pool,rng,steps,batch,length,hazard,noise,lr):
    opt = Adam(model.params.values(),lr=lr)
    history = []
    for step in range(1,steps+1):
        scene = scenario(rng,length,batch,len(pool.targets),hazard,noise)
        # Exogenous balanced exploration; avoids training feedback policy confounds.
        actions = rng.integers(2,size=scene.rules.shape)
        idx = scene.indices
        correct = pool.predictions[idx,actions] == pool.targets[idx,scene.rules]
        rewards = np.logical_xor(correct,scene.noise).astype(np.float32)
        loss = model.loss(actions,rewards)  # sole training data: action, observed reward
        loss.backward(); opt.step()
        if step==1 or step%100==0 or step==steps:
            history.append({'step':step,'loss':float(loss.data)})
    return history


def summarize_trace(rule, action, reward, noise, confidence, payload_correct):
    correct = action == rule
    changed = np.zeros_like(correct)
    changed[1:] = rule[1:] != rule[:-1]
    # Compare isolated corruptions in established blocks to genuine reversals.
    # Require previous 3 trials had stable rules and clean feedback.
    isolated = []; reversal = []; curve = [[] for _ in range(9)]
    delays = []
    for t in range(3,len(rule)-8):
        past = (~changed[t-2:t]).all(0) & (~noise[t-3:t]).all(0)
        stable_future = (~changed[t+1:t+9]).all(0)
        # Count false switches only when correct immediately before the corruption.
        bad = past & stable_future & (~changed[t]) & noise[t] & correct[t] & (~noise[t+1])
        if bad.any():
            isolated.extend((~correct[t+1,bad]).tolist())
        # No privileged inputs: event masks are computed after the rollout.
        real = past & changed[t] & correct[t-1] & (~noise[t:t+9]).all(0) & stable_future
        if real.any():
            reversal.extend(correct[t+1,real].tolist())
            window = correct[t:t+9,real]
            for j in range(9):
                curve[j].extend(window[j].tolist())
            delays += np.where(window.any(0),window.argmax(0),9).tolist()
    confidence = np.clip(confidence,1e-6,1-1e-6)
    return dict(rule_accuracy=float(correct.mean()),payload_accuracy=float(payload_correct.mean()),
                observed_reward=float(reward.mean()),
                reward_log_loss=float(np.mean(-reward*np.log(confidence)-(1-reward)*np.log(1-confidence))),
                reward_brier=float(np.mean((confidence-reward)**2)),
                false_switch=float(np.mean(isolated)) if isolated else None,n_false=len(isolated),
                reversal_next=float(np.mean(reversal)) if reversal else None,n_reversal=len(reversal),
                reversal_curve=[float(np.mean(x)) if x else None for x in curve],
                recovery_delay=float(np.mean(delays)) if delays else None,
                first_prediction=float(confidence[0].mean()))


def evaluate(model,pool,scene,mode='normal',seed=0):
    rng = np.random.default_rng(seed)
    actions,rewards,probs,payload = [],[],[],[]
    state = model.initial(scene.rules.shape[1])
    for idx,rule,noise in zip(scene.indices,scene.rules,scene.noise):
        p0 = model.predict(state,np.zeros(len(idx),int))
        p1 = model.predict(state,np.ones(len(idx),int))
        # Ties use a random coin independent of the world.
        action = np.where(p1==p0,rng.integers(2,size=len(idx)),p1>p0).astype(int)
        probs.append(np.where(action==1,p1,p0))
        targets,preds = pool.targets[idx],pool.predictions[idx]
        actual = preds[np.arange(len(idx)),action] == targets[np.arange(len(idx)),rule]
        r = feedback(targets,preds,rule,action,noise)
        actions.append(action); rewards.append(r); payload.append(actual)
        # No input about hidden state, layout, or a switch event reaches update().
        if mode=='ablated':
            state = model.initial(len(idx))
        elif mode=='shuffled':
            state = model.update(state,action,rng.permutation(r))
        else:
            state = model.update(state,action,r)
    return summarize_trace(scene.rules,np.array(actions),np.array(rewards),
                           scene.noise,np.array(probs),np.array(payload))


def make_pool(model,task,seed,n,held):
    x,read,targets=blank_trials(task,np.random.default_rng(seed),n,held)
    return Pool(targets,execute_candidates(model,task,x,read))


def run_seed(seed,args):
    t0=time.perf_counter()
    ck=args.checkpoints/f'recurrent_seed{seed}'
    cfg=Config(**json.loads((ck/'report.json').read_text())['config'])
    task=BalancedTask(cfg,'switch')
    body=DevelopmentalTransformer(cfg,task.input_dim,task.classes,task.cue_channels,seed,recurrent=True)
    body.load(ck/'weights.npz')
    tr=make_pool(body,task,seed+41000,args.pool,False)
    ev=make_pool(body,task,seed+42000,args.pool,True)
    p=ev.accuracy_matrix()
    print('BODY',seed,np.round(tr.accuracy_matrix(),4),np.round(p,4),flush=True)
    models={mode:ErrorController(mode) for mode in ('fixed','adaptive')}
    hist={}
    for mode,m in models.items():
        hist[mode]=train_controller(m,tr,np.random.default_rng(seed+43000),args.steps,
                                    args.batch,args.length,args.hazard,args.noise,args.lr)
        print('TRAIN',seed,mode,hist[mode][-1],m.weights(),flush=True)
    report={'seed':seed,'config':vars(cfg),'body_checkpoint_sha256':hashlib.sha256((ck/'weights.npz').read_bytes()).hexdigest(),
            'train_pool':tr.accuracy_matrix().tolist(),'held_pool':p.tolist(),
            'train_label_counts':tr.label_counts(),'held_label_counts':ev.label_counts(),
            'history':hist,'weights':{mode:m.weights() for mode,m in models.items()},'evaluations':{}}
    # One training ecology. Second condition is a frozen clean-feedback stress
    # test, NOT independently trained personalities (reserved for Phase 4B).
    for name,h,n in [('matched',args.hazard,args.noise),('clean',args.hazard,0.)]:
        scene=scenario(np.random.default_rng(seed+44000),args.eval_length,args.eval_batch,
                       len(ev.targets),h,n)
        bayes=BayesController(h,n+(1-2*n)*p)  # privileged population statistics
        arms=[('fixed',models['fixed'],'normal'),('adaptive',models['adaptive'],'normal'),
              ('untrained',ErrorController('adaptive'),'normal'),
              ('last_evidence',LastEvidence(args.noise),'normal'),('bayes',bayes,'normal'),
              ('ablated',models['adaptive'],'ablated'),('shuffled',models['adaptive'],'shuffled')]
        report['evaluations'][name]={key:evaluate(m,ev,scene,mode,seed=seed+45000)
                                     for key,m,mode in arms}
        print('EVAL',seed,name,[(k,round(v['payload_accuracy'],4),
                              None if v['false_switch'] is None else round(v['false_switch'],3),
                              None if v['reversal_next'] is None else round(v['reversal_next'],3))
                              for k,v in report['evaluations'][name].items()],flush=True)
    report['seconds']=time.perf_counter()-t0
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,default=Path('runs/develop_switch'))
    parser.add_argument('--out',type=Path,default=Path('runs/reversal/summary.json'))
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--pool',type=int,default=4096)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--length',type=int,default=32)
    parser.add_argument('--eval-length',type=int,default=256)
    parser.add_argument('--eval-batch',type=int,default=512)
    parser.add_argument('--hazard',type=float,default=.04)
    parser.add_argument('--noise',type=float,default=.18)
    parser.add_argument('--lr',type=float,default=.015)
    args=parser.parse_args()
    if min(args.pool,args.steps,args.batch,args.eval_batch,args.length)<1 or args.eval_length<12:
        parser.error('invalid sizes')
    if not 0<=args.hazard<.5 or not 0<=args.noise<.5:
        parser.error('invalid world probabilities')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    result={'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'runs':[]}
    for seed in args.seeds:
        result['runs'].append(run_seed(seed,args))
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
