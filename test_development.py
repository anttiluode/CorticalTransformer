import unittest
import numpy as np
from cortical import Config
from development_tasks import BalancedTask
from development import DevelopmentalTransformer, exposure_at
from autodiff import cross_entropy


class TestDevelopment(unittest.TestCase):
    def setUp(self):
        self.c=Config(width=12,heads=2,steps=4)
        self.task=BalancedTask(self.c,"mixed")

    def test_independent_values_and_layout(self):
        for kind in ("lookup","switch","mixed"):
            t=BalancedTask(self.c,kind)
            for ood in (False,True):
                _,_,labels,meta=t.batch(np.random.default_rng(42),4000,ood,absent_rate=0.)
                counts=np.zeros((t.keys,t.values),int)
                for m,y in zip(meta,labels):
                    j=m["source_node"]
                    self.assertEqual(j==t.held_source(m["cue_node"]%t.sources),ood)
                    self.assertEqual(m["keys"][j],m["query"])
                    self.assertEqual(t.answer(m["a"][j],m["b"][j],m["rule"]),y)
                    counts[m["query"],y]+=1
                self.assertTrue((counts>0).all())
                self.assertLess(float(np.max(np.abs(counts/counts.sum(1,keepdims=True)-1/t.values))),.1)

    def test_counterfactual(self):
        t=self.task
        batch=t.batch(np.random.default_rng(3),32,absent_rate=0.)
        x,r,y,m=batch
        a,ar,ay,_=t.counterfactual(batch,"payload")
        np.testing.assert_array_equal(ar,r)
        self.assertTrue(np.all(ay==(y+1)%t.values))
        self.assertFalse(np.any((x!=a)[:,:,t.qslice]))
        b,br,by,_=t.counterfactual(batch,"rule")
        np.testing.assert_array_equal(br,r)
        self.assertFalse(np.any((x!=b)[:,:,t.vslice]))
        for i,k in enumerate(m):
            j=k["source_node"]
            self.assertEqual(by[i],t.answer(k["a"][j],k["b"][j],(k["rule"]+1)%3))

    def test_control_isolation_and_sensitivity(self):
        t=self.task;m=DevelopmentalTransformer(self.c,t.input_dim,t.classes,t.cue_channels,seed=1)
        batch=t.batch(np.random.default_rng(8),10,absent_rate=0.)
        x,r,y,_=batch
        a,_,_,_=t.counterfactual(batch,"payload")
        b,_,_,_=t.counterfactual(batch,"rule")
        def state(d,e):
            _,c,g=m.forward(d,r,details=True,exposure=e)
            return c,g
        base,ga=state(x,0.)
        changed,gb=state(a,0.)
        np.testing.assert_array_equal(base,changed)
        np.testing.assert_array_equal(ga,gb)
        switched,_=state(b,0.)
        self.assertGreater(float(np.max(np.abs(base-switched))),.01)
        # Crossed-cue intervention changes only the controller input.
        _,crossed,_=m.forward(x,r,control_drive=b,details=True)
        np.testing.assert_array_equal(crossed,switched)
        _,same,_=m.forward(a,r,control_drive=x,details=True)
        np.testing.assert_array_equal(same,base)
        replay=m.forward(x,r,query_states=base,recode_states=base)
        np.testing.assert_allclose(replay.data,m.forward(x,r).data,atol=1e-7)
        exposed,_=state(x,1.)
        exposed2,_=state(a,1.)
        self.assertGreater(float(np.max(np.abs(exposed-exposed2))),.01)
        _,trace=m.forward(x,r,trace=True)
        self.assertTrue(all(i["max_gain_sum"]<=1.000001 for i in trace))

    def test_controller_gradients(self):
        t=self.task
        m=DevelopmentalTransformer(self.c,t.input_dim,t.classes,t.cue_channels,seed=4)
        x,r,y,_=t.batch(np.random.default_rng(6),4)
        loss=cross_entropy(m.forward(x,r,train=True,exposure=.6),y)
        loss.backward()
        for name in ("cue_embed","sensory_embed","control_neighbor","control_self","recode_select","q","k","v"):
            p=m.params[name];idx=np.unravel_index(np.argmax(np.abs(p.grad)),p.data.shape)
            old=float(p.data[idx]);eps=.002
            derivative=float(p.grad[idx])
            p.data[idx]=old+eps
            plus=float(cross_entropy(m.forward(x,r,exposure=.6),y).data)
            p.data[idx]=old-eps
            minus=float(cross_entropy(m.forward(x,r,exposure=.6),y).data)
            p.data[idx]=old
            self.assertGreater(abs(derivative),1e-6,name)
            self.assertAlmostEqual(derivative,(plus-minus)/(2*eps),delta=.003,msg=name)
        # Re-evaluate the exact same checkpoint without sensory connection.
        isolated=cross_entropy(m.forward(x,r,train=True,exposure=0.),y)
        isolated.backward()
        np.testing.assert_array_equal(m.params["sensory_embed"].grad,0.)

    def test_schedule(self):
        n=1001
        e=np.array([exposure_at("develop",i,n) for i in range(1,n+1)])
        abrupt=np.array([exposure_at("abrupt",i,n) for i in range(1,n+1)])
        self.assertEqual(e[0],1.)
        self.assertEqual(e[-1],0.)
        self.assertTrue(np.all(np.diff(e)<=0))
        self.assertAlmostEqual(e.mean(),abrupt.mean(),delta=.002)

if __name__=="__main__":
    unittest.main()
