"""An experimental, weight-tied recurrent lattice of transformer-like columns.

Three ordered stages: compatibility, competitive gain, value mixing + local
SwiGLU recoding. It is not a biophysical model or a pretrained LLM.
"""
from dataclasses import dataclass
import itertools
import numpy as np
from autodiff import Tensor, rms


@dataclass(frozen=True)
class Config:
    depth: int = 2
    rows: int = 2
    cols: int = 2
    width: int = 24
    heads: int = 2
    steps: int = 4
    expansion: int = 2
    topology: str = "lattice"   # lattice, feedforward, stack, dense
    gain: str = "competitive"   # competitive, independent, softmax
    recode: bool = True
    feedback: bool = True
    threshold: float = 1.0
    null_strength: float = 1.0
    step_size: float = .5
    anchor: float = .15

    def __post_init__(self):
        if min(self.depth,self.rows,self.cols,self.width,self.heads,self.steps,self.expansion) < 1:
            raise ValueError("positive dimensions required")
        if self.width % self.heads:
            raise ValueError("width must divide into heads")
        if self.topology not in {"lattice","feedforward","stack","dense"}:
            raise ValueError("unknown topology")
        if self.gain not in {"competitive","independent","softmax"}:
            raise ValueError("unknown gain")
        if self.null_strength <= 0 or not 0 <= self.anchor < 1 or self.step_size <= 0:
            raise ValueError("invalid strength/step/anchor")


def graph(c):
    """adj[receiver,sender]. z=0 is the sensory surface.
    All bonds are synchronous; there are no wraparound edges.
    topdown is a distinct source for the query, not for the value projection.
    """
    coords = np.array(list(itertools.product(range(c.depth),range(c.rows),range(c.cols))))
    n = len(coords)
    adj = np.eye(n, dtype=bool)
    topdown = np.zeros((n,n), dtype=np.float32)
    for a,(z,y,x) in enumerate(coords):
        for b,(zz,yy,xx) in enumerate(coords):
            dz,dy,dx = int(zz-z),int(yy-y),int(xx-x)
            if c.topology == "dense":
                adj[a,b] = True
            elif c.topology == "stack":
                adj[a,b] |= abs(dz)==1 and dy==dx==0
            elif c.topology == "feedforward":
                adj[a,b] |= ((dz==0 and abs(dy)+abs(dx)==1) or
                             (dz==-1 and dy==dx==0))
            else:
                adj[a,b] |= abs(dz)+abs(dy)+abs(dx)==1
            if c.feedback and c.topology != "feedforward" and dz==1 and dy==dx==0:
                topdown[a,b] = 1.
    return coords, adj, topdown


def gains(scores, mask, mode="competitive", threshold=1., null_strength=1.):
    """Step 2, ONLY on compatibility, before any value is read.

    In competitive mode the null channel has strength sigma and zero payload.
    Independent mode has the SAME single-source response curve, but gives
    each source its own denominator; hence it does not inhibit its neighbors.
    Softmax is the usual attention baseline, with an explicit null logit.
    """
    mask = np.asarray(mask,dtype=np.float32)
    if mode == "softmax":
        z = scores-threshold
        # Max over permitted scores and the null logit; avoid masked overflow.
        maximum = np.maximum(np.max(np.where(mask, z.data, -np.inf), axis=-1, keepdims=True),
                             np.log(null_strength))
        z = z + (np.where(mask,0.,-1e9) - maximum)
        r = z.exp()*mask
        null = null_strength*np.exp(-maximum)
        den = r.sum(-1, True)+null
        return r/den, Tensor(null)/den
    r = (scores-threshold).softplus()*mask
    if mode == "competitive":
        den = r.sum(-1, True)+null_strength
        return r/den, Tensor(null_strength)/den
    if mode == "independent":
        return r/(r+null_strength), None
    raise ValueError(mode)


class CorticalTransformer:
    def __init__(self, config, input_dim, classes, seed=0):
        self.c = config
        self.coords,self.adj,self.topdown = graph(config)
        self.n = len(self.coords)
        self.input_dim,self.classes = input_dim,classes
        self.params = {}
        rng = np.random.default_rng(seed)
        d = config.width
        def weight(name, src, dst, scale=1.):
            self.params[name] = Tensor(rng.normal(0,scale/np.sqrt(src),(src,dst)), requires_grad=True)
        weight("embed",input_dim,d)
        for name in ("q","k","v","feedback_q"):
            weight(name,d,d)
        weight("mix",d,d,.7)
        weight("gate",d,d*config.expansion)
        weight("up",d,d*config.expansion)
        weight("down",d*config.expansion,d,.7)
        weight("readout",d,classes)
        self.params["bias"] = Tensor(np.zeros(classes),requires_grad=True)

    def forward(self, drive, read_mask, trace=False, train=False, probe_scale=1.):
        """drive: [batch,nodes,input_dim], read_mask: one output node per sample.
        probe_scale: multiply incoming Q/K compatibility scores; NOT MLP weights.
        Trace is measured from forward execution, never used to determine outputs.
        """
        c = self.c
        drive=np.asarray(drive,np.float32)
        read_mask=np.asarray(read_mask,np.float32)
        if drive.ndim!=3 or drive.shape[1:]!=(self.n,self.input_dim):
            raise ValueError("bad drive shape")
        if read_mask.shape!=drive.shape[:2] or not np.all(read_mask.sum(-1)==1):
            raise ValueError("one output node per example required")
        p = self.params if train else {k:Tensor(v.data) for k,v in self.params.items()}
        b = drive.shape[0]
        hd = c.width//c.heads
        def heads(t):
            return t.reshape(b,self.n,c.heads,hd).transpose(0,2,1,3)
        mask=self.adj[None,None,:,:]
        initial=Tensor(drive)@p["embed"]
        state=initial
        diary=[]
        for t in range(c.steps):
            x=rms(state)
            # 1. Dendritic compatibility: local state and top-down context
            # form queries, lateral/vertical states advertise keys.
            fb=Tensor(self.topdown)@x
            q=heads((x@p["q"])+(fb@p["feedback_q"]))
            k=heads(x@p["k"])
            score=(q@k.transpose(0,1,3,2))*(probe_scale/np.sqrt(hd))
            # 2. Inhibitory/competitive normalization over incoming bonds.
            a,null=gains(score,mask,c.gain,c.threshold,c.null_strength)
            # 3. Gate VALUES first, then perform a local nonlinear recoding.
            v=heads(x@p["v"])
            routed=(a@v).transpose(0,2,1,3).reshape(b,self.n,c.width)@p["mix"]
            z=state+c.step_size*routed
            if c.recode:
                local=rms(z)
                ff=((local@p["gate"]).silu()*(local@p["up"]))@p["down"]
                z=z+c.step_size*ff
            state=(1-c.anchor)*z+c.anchor*initial
            if trace:
                sums=a.data.sum(-1)
                diary.append({
                    "step":t+1,
                    "max_gain_sum":float(np.max(sums)),
                    "mean_gain_sum":float(np.mean(sums)),
                    "mean_null":None if null is None else float(null.data.mean()),
                    "node_norms":np.linalg.norm(state.data[0],axis=-1).tolist(),
                    "weights":a.data[0].mean(axis=0).tolist(),
                    "null":None if null is None else null.data[0].mean(axis=0).ravel().tolist(),
                    "state_rms":float(np.sqrt(np.mean(state.data**2))),
                })
        out=(rms(state)*read_mask[...,None]).sum(1)
        result=out@p["readout"]+p["bias"]
        return (result,diary) if trace else result

    def parameter_count(self):
        return sum(p.data.size for p in self.params.values())

    def save(self,path):
        np.savez_compressed(path,**{k:v.data for k,v in self.params.items()})

    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            if set(data.files)!=set(self.params):
                raise ValueError("checkpoint parameter mismatch")
            for k,v in self.params.items():
                if data[k].shape!=v.data.shape:
                    raise ValueError(f"checkpoint shape mismatch: {k}")
                v.data[...] = data[k]
