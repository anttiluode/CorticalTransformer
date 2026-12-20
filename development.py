"""L6b-inspired computational hypothesis, not a model of biological neurons.

A content lattice plus a cue-driven control lattice. The latter never receives
content-state feedback; its optional sensory connection is explicitly removed.
All controller variants share shapes, initialization, and computation.
"""
import numpy as np
from cortical import CorticalTransformer, gains
from autodiff import Tensor, rms


# Names describe the training-time exposure schedule, not biological stages.
MODES = ("exposed", "isolated", "recurrent", "develop", "abrupt")


def exposure_at(mode, step, total):
    """Fixed, preregistered schedule. No validation/test-dependent switching."""
    if mode == "exposed":
        return 1.
    if mode in ("isolated", "recurrent"):
        return 0.
    p = (step - 1) / max(1, total - 1)
    if mode == "develop":
        # 10% fully connected, 60% linear withdrawal, 30% completely isolated.
        return float(np.clip((.7-p)/.6, 0., 1.))
    if mode == "abrupt":
        # Similar total integrated exposure (~40%) without gradual withdrawal.
        return float(p < .4)
    raise ValueError(mode)


class DevelopmentalTransformer(CorticalTransformer):
    def __init__(self, config, input_dim, classes, cue_channels, seed=0,
                 recurrent=True):
        super().__init__(config, input_dim, classes, seed)
        self.cue_channels = np.asarray(cue_channels, np.float32)
        if self.cue_channels.shape != (input_dim,):
            raise ValueError("cue mask shape mismatch")
        if not np.all(np.isin(self.cue_channels, [0.,1.])):
            raise ValueError("cue mask must be binary")
        self.recurrent = recurrent
        self.diffusion = self.adj.astype(np.float32)
        self.diffusion /= self.diffusion.sum(1, keepdims=True)
        rng = np.random.default_rng(seed+100_000)
        d = config.width
        for name, src, dst, scale in (
            ("cue_embed", input_dim, d, 1.),
            ("sensory_embed", input_dim, d, 1.),
            ("control_neighbor", d, d, .7),
            ("control_self", d, d, .7),
            ("recode_select", d, 1, .7),
        ):
            self.params[name] = Tensor(rng.normal(0,scale/np.sqrt(src),(src,dst)), requires_grad=True)

    def forward(self, drive, read_mask, trace=False, train=False,
                exposure=0., probe_scale=1., details=False, control_off=False,
                control_drive=None, query_states=None, recode_states=None,
                initial_control=None, return_control=False, extra_control_anchor=None):
        if not 0 <= exposure <= 1:
            raise ValueError("exposure outside [0,1]")
        c = self.c
        drive, read_mask = np.asarray(drive,np.float32), np.asarray(read_mask,np.float32)
        if drive.ndim != 3 or drive.shape[1:] != (self.n,self.input_dim):
            raise ValueError("bad drive shape")
        if read_mask.shape != drive.shape[:2] or not np.all(read_mask.sum(-1)==1):
            raise ValueError("one output node per example required")
        # Optional acute port intervention: change only what the controller
        # receives, holding the content input and every weight fixed.
        if control_drive is None:
            control_drive=drive
        else:
            control_drive=np.asarray(control_drive,np.float32)
            if control_drive.shape!=drive.shape:
                raise ValueError("control drive shape mismatch")
        p = self.params if train else {k:Tensor(v.data) for k,v in self.params.items()}
        b, hd = drive.shape[0], c.width//c.heads
        for override in (query_states,recode_states):
            if override is not None and np.shape(override)!=(b,c.steps,self.n,c.width):
                raise ValueError("control-state replay shape mismatch")
        if train and (query_states is not None or recode_states is not None):
            raise ValueError("state replay is a frozen intervention only")
        def heads(t):
            return t.reshape(b,self.n,c.heads,hd).transpose(0,2,1,3)
        mask=self.adj[None,None,:,:]
        diffusion=Tensor(self.diffusion)
        initial=Tensor(drive)@p["embed"]
        state=initial
        # Only the cue port fields/role flag are available when exposure == 0.
        # Neither the target node nor the correct answer is passed to the controller.
        cue=Tensor(control_drive*self.cue_channels)@p["cue_embed"]
        sensory=Tensor(control_drive*(1.-self.cue_channels))@p["sensory_embed"]
        anchor=cue+exposure*sensory
        if extra_control_anchor is not None:
            extra=Tensor.of(extra_control_anchor)
            if extra.data.shape!=anchor.data.shape:
                raise ValueError("extra control anchor shape mismatch")
            anchor=anchor+extra
        field=anchor
        # Optional cross-trial state. Only the controller, not the content
        # lattice or input field, survives a trial boundary.
        if initial_control is not None:
            if not self.recurrent:
                raise ValueError("cross-trial control requires recurrent=True")
            ctrl=Tensor.of(initial_control)
            if ctrl.data.shape!=(b,self.n,c.width):
                raise ValueError("initial_control shape mismatch")
        else:
            ctrl=anchor
        if return_control and (details or trace):
            raise ValueError("return_control is exclusive with trace/details")
        diary=[]
        controls=[]
        selectors=[]
        for t in range(c.steps):
            # All arms get the same parameter-free local cue diffusion.
            field=.5*field+.5*(diffusion@field)
            prior=ctrl if self.recurrent else field
            # One learned update plus an explicit persistence connection.
            learned=(2.*(field + prior@p["control_self"]
                        +(diffusion@prior)@p["control_neighbor"]).sigmoid()-1.)
            ctrl=.5*prior+.5*learned
            active=ctrl*0. if control_off else ctrl
            # Queries originate in the control lattice. Keys and values still
            # access the actual content, so changing a stimulus can legitimately
            # change routing. Control invariance is not attention invariance.
            x=rms(state)
            u=rms(active)
            query_u=u if query_states is None else rms(Tensor(query_states[:,t]))
            recode_u=u if recode_states is None else rms(Tensor(recode_states[:,t]))
            fb=Tensor(self.topdown)@query_u
            q=heads((query_u@p["q"])+(fb@p["feedback_q"]))
            k=heads(x@p["k"])
            score=(q@k.transpose(0,1,3,2))*(probe_scale/np.sqrt(hd))
            a,null=gains(score,mask,c.gain,c.threshold,c.null_strength)
            v=heads(x@p["v"])
            routed=(a@v).transpose(0,2,1,3).reshape(b,self.n,c.width)@p["mix"]
            z=state+c.step_size*routed
            select=(recode_u@p["recode_select"]).sigmoid()
            if c.recode:
                local=rms(z)
                ff=((local@p["gate"]).silu()*(local@p["up"]))@p["down"]
                # Scalar, bounded, cue-driven gain, rather than a hard switch.
                z=z+c.step_size*select*ff
            state=(1-c.anchor)*z+c.anchor*initial
            if details:
                controls.append(active.data.copy())
                selectors.append(select.data.copy())
            if trace:
                sums=a.data.sum(-1)
                diary.append(dict(step=t+1,max_gain_sum=float(sums.max()),
                                  mean_gain_sum=float(sums.mean()),
                                  mean_null=None if null is None else float(null.data.mean()),
                                  state_rms=float(np.sqrt(np.mean(state.data**2))),
                                  control_rms=float(np.sqrt(np.mean(active.data**2))),
                                  recode_gain=float(select.data.mean())))
        out=(rms(state)*read_mask[...,None]).sum(1)
        result=out@p["readout"]+p["bias"]
        if return_control:
            # Tensor, not a detached array, permits training through boundaries.
            return result,ctrl
        if details:
            return result, np.stack(controls,axis=1), np.stack(selectors,axis=1)
        return (result,diary) if trace else result
