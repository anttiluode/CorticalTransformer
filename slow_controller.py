"""Experimental two-timescale control. This is a designed architectural prior.

The fast lattice receives the new query at every trial. A learned continuous
slow vector receives the raw RULE PULSE ONLY; no rule remains in the next
input. It is injected at the current cue port. Gate weights are initialized
to favor retention between pulses, and remain trainable. This is not a
simulation of thalamic or synaptic physiology or a discovered memory gate.
"""
import numpy as np
from autodiff import Tensor
from development import DevelopmentalTransformer

class SlowRuleTransformer(DevelopmentalTransformer):
    def __init__(self,config,input_dim,classes,cue_channels,rule_slice,seed=0):
        super().__init__(config,input_dim,classes,cue_channels,seed,recurrent=True)
        self.rule_slice=rule_slice
        self.nrules=rule_slice.stop-rule_slice.start
        d=config.width
        self.params["slow_candidate"]=Tensor(self.params["cue_embed"].data[rule_slice].copy(),requires_grad=True)
        # 0.88 write for a one-hot pulse, 0.047 update (0.953 retention) when
        # the observed pulse vector is zero. No test labels or time index.
        self.params["slow_gate"]=Tensor(np.full((self.nrules,1),5.,np.float32),requires_grad=True)
        self.params["slow_bias"]=Tensor(np.array([-3.],np.float32),requires_grad=True)

    def load_base(self,path):
        with np.load(path,allow_pickle=False) as z:
            expected=set(self.params)-{"slow_candidate","slow_gate","slow_bias"}
            if set(z.files)!=expected:
                raise ValueError("base checkpoint mismatch")
            for k in expected:
                if z[k].shape!=self.params[k].data.shape:raise ValueError(k)
                self.params[k].data[...]=z[k]
        self.params["slow_candidate"].data[...]=self.params["cue_embed"].data[self.rule_slice]

    def forward(self,drive,read_mask,control_drive=None,initial_control=None,
                return_control=False,train=False,**kw):
        raw=np.asarray(drive if control_drive is None else control_drive,np.float32)
        r=np.asarray(read_mask,np.float32)
        p=self.params if train else {k:Tensor(v.data) for k,v in self.params.items()}
        pulse=Tensor(raw[:,:,self.rule_slice].sum(1))
        prev=Tensor(np.zeros((len(raw),self.c.width),np.float32)) if initial_control is None else Tensor.of(initial_control)
        if prev.data.shape!=(len(raw),self.c.width):
            raise ValueError("slow state shape mismatch")
        update=(pulse@p["slow_gate"]+p["slow_bias"]).sigmoid()
        candidate=pulse@p["slow_candidate"]
        memory=(1.-update)*prev+update*candidate
        # Inject memory at the new query position. The raw rule is stripped,
        # and the fast content and control computations both reset each trial.
        no_rule=raw.copy();no_rule[:,:,self.rule_slice]=0
        anchor=memory.reshape(len(raw),1,self.c.width)*r[:,:,None]
        result=super().forward(drive,read_mask,train=train,control_drive=no_rule,
                               extra_control_anchor=anchor,**kw)
        return (result,memory) if return_control else result
