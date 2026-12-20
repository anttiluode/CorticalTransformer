import unittest
import numpy as np
from cortical import Config
from development import DevelopmentalTransformer
from development_tasks import BalancedTask
from phase3_audit import cue_intervention,moved_layout
from persistence import sequence,rollout
from slow_controller import SlowRuleTransformer
from autodiff import cross_entropy

class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.c=Config(width=12,heads=2,steps=2)
        self.t=BalancedTask(self.c,"switch")
    def test_pulse_no_leakage_and_fresh_inputs(self):
        t=self.t
        frames=list(sequence(t,np.random.default_rng(42),16,5,True,3))
        for i,(x,r,y,cue,pulse) in enumerate(frames):
            self.assertFalse(x[:,:,t.rule_slice].any())
            self.assertEqual(pulse,i in (0,3))
            self.assertEqual(float(cue[:,:,t.rule_slice].sum()),16. if pulse else 0.)
            mask=~t.cue_channels.astype(bool)
            np.testing.assert_array_equal(x[:,:,mask],cue[:,:,mask])
        self.assertFalse(np.array_equal(frames[0][0],frames[1][0]))
    def test_gradient_across_trial_boundary(self):
        t=self.t;m=DevelopmentalTransformer(self.c,t.input_dim,t.classes,t.cue_channels,0,True)
        frames=list(sequence(t,np.random.default_rng(12),4,2,True,None))
        pred=rollout(m,t,frames,"carry",train=True)
        cross_entropy(pred[1][0],pred[1][1]).backward()
        # The second trial has no rule; only carried state can transmit
        # gradient to the first trial's rule embedding.
        self.assertGreater(float(np.abs(m.params["cue_embed"].grad[t.rule_slice]).sum()),0.)
    def test_slow_state_and_gradient(self):
        t=self.t;m=SlowRuleTransformer(self.c,t.input_dim,t.classes,t.cue_channels,t.rule_slice,0)
        frames=list(sequence(t,np.random.default_rng(18),4,2,True,None))
        pred=rollout(m,t,frames,"carry",train=True)
        cross_entropy(pred[1][0],pred[1][1]).backward()
        self.assertGreater(float(np.linalg.norm(m.params["slow_candidate"].grad)),0.)
        self.assertGreater(float(np.linalg.norm(m.params["slow_gate"].grad)),0.)
        p0=pred[0][2].data;p1=pred[1][2].data
        self.assertTrue(np.allclose(p1,p0*(1.-1/(1+np.exp(3.))),atol=1e-6))
    def test_amplitude_direction_and_layout(self):
        t=self.t;batch=t.batch(np.random.default_rng(17),32,True)
        x,r,y,meta=batch
        u=cue_intervention(t,x,.25,"uniform")
        a=cue_intervention(t,x,.25,"direction_only")
        mask=t.cue_channels.astype(bool)
        np.testing.assert_allclose(u[:,:,mask],.25*x[:,:,mask])
        np.testing.assert_allclose(np.linalg.norm(a[:,:,mask],axis=-1),np.linalg.norm(x[:,:,mask],axis=-1),atol=1e-6)
        np.testing.assert_array_equal(a[:,:,~mask],x[:,:,~mask])
        b,_,yy=moved_layout(t,batch)
        np.testing.assert_array_equal(y,yy)
        for i,v in enumerate(meta):
            held=v["source_node"];allowed=(held+1)%t.sources
            np.testing.assert_array_equal(x[i,held],b[i,allowed])
            np.testing.assert_array_equal(x[i,allowed],b[i,held])
if __name__=="__main__":
    unittest.main()
