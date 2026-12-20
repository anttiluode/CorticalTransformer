"""Content-addressed retrieval on a 3-D lattice; no hand-coded routing.
The only use of the answer in training is the final cross-entropy loss.
"""
import numpy as np

class RoutingTask:
    def __init__(self, config, key_count=None, values=5):
        self.c=config
        self.sources=config.rows*config.cols
        self.n=config.depth*self.sources
        if config.depth<2:
            raise ValueError("task uses separate sensory and cue planes")
        self.keys=key_count or (self.sources+4)
        self.values=values
        if self.keys<=self.sources or values<2:
            raise ValueError("need absent keys and at least two payload classes")
        # Key and value input on bottom plane; query key on top plane.
        self.input_dim=2*self.keys+self.values+2
        self.classes=self.values+1
        self.absent=self.values
        self.qslice=slice(self.keys+self.values,2*self.keys+self.values)
        self.vslice=slice(self.keys,self.keys+self.values)

    def batch(self,rng,size,ood=False,absent_rate=.2,exclude=True):
        """Hold key/value pairs (k,k modulo values) out of every training
        source. OOD: enforce one such unseen pair at the queried source.
        IID and absent tests follow the training generator but use fresh draws.
        """
        d=np.zeros((size,self.n,self.input_dim),np.float32)
        read=np.zeros((size,self.n),np.float32)
        labels=np.zeros(size,np.int64)
        meta=[]
        for i in range(size):
            keys=rng.choice(self.keys,self.sources,replace=False)
            if exclude:
                values=rng.integers(0,self.values-1,self.sources)
                values+=values>=keys%self.values
            else:
                values=rng.integers(0,self.values,self.sources)
            pos=int(rng.integers(self.sources))
            absent=not ood and rng.random()<absent_rate
            if absent:
                query=int(rng.choice(np.setdiff1d(np.arange(self.keys),keys)))
                answer=self.absent
                source=-1
            else:
                source=int(rng.integers(self.sources))
                query=int(keys[source])
                if ood:
                    values[source]=query%self.values
                answer=int(values[source])
            d[i,np.arange(self.sources),keys]=1
            d[i,np.arange(self.sources),self.keys+values]=1
            d[i,:self.sources,-2]=1  # sensory-port role flag, never answer
            at=(self.c.depth-1)*self.sources+pos
            d[i,at,self.keys+self.values+query]=1
            d[i,at,-1]=1  # task cue port
            read[i,at]=1
            labels[i]=answer
            meta.append({"keys":keys.tolist(),"values":values.tolist(),"query":query,
                         "cue_node":at,"source_node":source,"answer":answer})
        return d,read,labels,meta

    def stress(self,drive,cue_scale=1.,value_scale=1.):
        x=drive.copy()
        x[:,:,self.qslice]*=cue_scale
        x[:,:,self.vslice]*=value_scale
        return x

class RuleTask(RoutingTask):
    """Same retrieval problem, but cue chooses a transformation of two fields.
    The chosen source holds (a,b). Rule 0 = (a+b) mod V, rule 1 = (a-b) mod V.
    No arithmetic or source selection is executed by the network's Python
    forward pass; these formulas only produce supervision.
    """
    def __init__(self,config,key_count=None,values=5):
        super().__init__(config,key_count,values)
        self.input_dim=2*self.keys+2*self.values+4
        self.vslice=slice(self.keys,self.keys+2*self.values)
        self.qslice=slice(self.keys+2*self.values,2*self.keys+2*self.values+2)

    def batch(self,rng,size,ood=False,absent_rate=.2):
        d=np.zeros((size,self.n,self.input_dim),np.float32)
        read=np.zeros((size,self.n),np.float32)
        labels=np.zeros(size,np.int64)
        meta=[]
        for i in range(size):
            keys=rng.choice(self.keys,self.sources,replace=False)
            a=rng.integers(0,self.values,self.sources)
            b=rng.integers(0,self.values-1,self.sources)
            blocked=(a+keys)%self.values
            b+=b>=blocked
            pos=int(rng.integers(self.sources))
            rule=int(rng.integers(2))
            absent=not ood and rng.random()<absent_rate
            if absent:
                query=int(rng.choice(np.setdiff1d(np.arange(self.keys),keys)))
                answer=self.absent
                source=-1
            else:
                source=int(rng.integers(self.sources))
                query=int(keys[source])
                if ood:
                    b[source]=blocked[source]
                answer=int((a[source]+(1 if rule==0 else -1)*b[source])%self.values)
            nodes=np.arange(self.sources)
            d[i,nodes,keys]=1
            d[i,nodes,self.keys+a]=1
            d[i,nodes,self.keys+self.values+b]=1
            d[i,:self.sources,-2]=1
            at=(self.c.depth-1)*self.sources+pos
            d[i,at,self.keys+2*self.values+query]=1
            d[i,at,2*self.keys+2*self.values+rule]=1
            d[i,at,-1]=1
            read[i,at]=1
            labels[i]=answer
            meta.append({"keys":keys.tolist(),"values":np.stack((a,b),1).tolist(),
                         "query":query,"rule":"sum" if rule==0 else "difference",
                         "cue_node":at,"source_node":source,"answer":answer})
        return d,read,labels,meta
