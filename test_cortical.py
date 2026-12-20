import unittest
from dataclasses import replace
import numpy as np
from autodiff import Tensor, cross_entropy, Adam
from cortical import Config, CorticalTransformer, graph, gains
from tasks import RoutingTask,RuleTask

class TestCortex(unittest.TestCase):
    def test_graph(self):
        c=Config(depth=3,rows=3,cols=3)
        coords,adj,fb=graph(c)
        center=np.where((coords==[1,1,1]).all(1))[0][0]
        self.assertEqual(adj[center].sum(),7) # 6 orthogonal neighbors + self
        self.assertTrue(np.all(adj==adj.T))
        parent=np.where((coords==[2,1,1]).all(1))[0][0]
        self.assertEqual(fb[center,parent],1)
        self.assertEqual(fb[parent,center],0)
        _,ff,fb=graph(replace(c,topology="feedforward"))
        self.assertFalse(ff[center,parent])
        self.assertTrue(ff[parent,center])
        self.assertFalse(fb.any())

    def test_competition_and_abstention(self):
        mask=np.array([[[[1,1,0]]]],bool)
        lo=Tensor([[[[3.,-10.,10000.]]]])
        hi=Tensor([[[[3.,15.,10000.]]]])
        for mode in ("competitive","softmax"):
            a,n=gains(lo,mask,mode)
            b,m=gains(hi,mask,mode)
            self.assertLess(float(b.data[...,0].item()),float(a.data[...,0].item()))
            self.assertEqual(float(b.data[...,2].item()),0.)
            np.testing.assert_allclose(b.data.sum(-1,keepdims=True)+m.data,1,atol=1e-6)
            a,n=gains(Tensor([[[[-100.,-100.,10000.]]]]),mask,mode)
            self.assertGreater(float(n.data.item()),.999)
        a,_=gains(lo,mask,"independent");b,_=gains(hi,mask,"independent")
        np.testing.assert_allclose(a.data[...,0],b.data[...,0])
        b,_=gains(Tensor([[[[100.,100.,10000.]]]]),mask,"independent")
        self.assertGreater(b.data.sum(),1.)

    def test_task(self):
        task=RoutingTask(Config())
        for ood in (False,True):
            x,r,y,meta=task.batch(np.random.default_rng(42),400,ood=ood)
            for i,m in enumerate(meta):
                k=np.asarray(m["keys"]);v=np.asarray(m["values"])
                self.assertEqual(r[i,m["cue_node"]],1)
                if ood:
                    self.assertEqual(m["answer"],m["query"]%task.values)
                    self.assertEqual(sum(v==k%task.values),1)
                else:
                    self.assertFalse(np.any(v==k%task.values))
                if m["source_node"]<0:
                    self.assertNotIn(m["query"],k)
                    self.assertEqual(y[i],task.absent)
                else:
                    self.assertEqual(k[m["source_node"]],m["query"])
                    self.assertEqual(v[m["source_node"]],y[i])

    def test_rule_data(self):
        task=RuleTask(Config())
        for ood in (False,True):
            _,_,labels,meta=task.batch(np.random.default_rng(42),400,ood=ood)
            for i,m in enumerate(meta):
                k=np.asarray(m["keys"]);v=np.asarray(m["values"])
                self.assertEqual(sum(v[:,1]==(v[:,0]+k)%task.values),int(ood))
                j=m["source_node"]
                if j>=0:
                    a,b=v[j]
                    self.assertEqual(labels[i],(a+(b if m["rule"]=="sum" else -b))%task.values)
                else:
                    self.assertEqual(labels[i],task.absent)

    def test_lateral_causal_isolation(self):
        # Alter a bottom node in a DIFFERENT vertical stack from the cue.
        base=Config(width=12,steps=4)
        task=RoutingTask(base)
        x,r,y,meta=task.batch(np.random.default_rng(3),1)
        remote=(meta[0]["cue_node"]%task.sources+1)%task.sources
        changed=x.copy();changed[:,remote,task.vslice]+=2
        for topology in ("stack","lattice"):
            model=CorticalTransformer(replace(base,topology=topology),task.input_dim,task.classes,seed=8)
            a=model.forward(x,r).data;b=model.forward(changed,r).data
            if topology=="stack":
                np.testing.assert_allclose(a,b,atol=1e-7)
            else:
                self.assertGreater(float(np.max(np.abs(a-b))),1e-5)

    def test_gradient_and_optimization(self):
        c=Config(width=8,heads=2,steps=2)
        task=RoutingTask(c)
        x,r,y,_=task.batch(np.random.default_rng(2),3)
        for gain in ("competitive","softmax","independent"):
            m=CorticalTransformer(replace(c,gain=gain),task.input_dim,task.classes,seed=3)
            loss=cross_entropy(m.forward(x,r,train=True),y);loss.backward()
            for name in ("q","k","v","feedback_q","gate","up","down","embed","readout"):
                p=m.params[name];idx=np.unravel_index(np.argmax(np.abs(p.grad)),p.grad.shape)
                analytic=float(p.grad[idx]);old=float(p.data[idx]);eps=.002
                p.data[idx]=old+eps;plus=float(cross_entropy(m.forward(x,r),y).data)
                p.data[idx]=old-eps;minus=float(cross_entropy(m.forward(x,r),y).data)
                p.data[idx]=old
                self.assertAlmostEqual(analytic,(plus-minus)/(2*eps),delta=.003,
                                       msg=f"{gain}/{name}")
            opt=Adam(m.params.values(),lr=.005)
            initial=float(loss.data)
            for _ in range(15):
                loss=cross_entropy(m.forward(x,r,train=True),y)
                loss.backward();opt.step()
            self.assertLess(float(cross_entropy(m.forward(x,r),y).data),initial*.8)

if __name__=="__main__":
    unittest.main()
