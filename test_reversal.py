"""Phase 4A contract tests: no rule cue, causal feedback, learned update."""
import unittest
import numpy as np
from cortical import Config
from development_tasks import BalancedTask
from development import DevelopmentalTransformer
import reversal as r


class ReversalTests(unittest.TestCase):
    def test_pool_balanced_and_matches_internal_action(self):
        c = Config(width=12, heads=2, steps=2)
        task = BalancedTask(c, 'switch')
        model = DevelopmentalTransformer(c, task.input_dim, task.classes,
                                         task.cue_channels, seed=2)
        x, read, targets = r.blank_trials(task, np.random.default_rng(1), 300, True)
        self.assertTrue(np.all(x[:, :, task.rule_slice] == 0))
        self.assertTrue(np.all(targets[:, 0] != targets[:, 1]))
        self.assertEqual(set(map(tuple, targets)), {(a,b) for a in range(5) for b in range(5) if a != b})
        predictions = r.execute_candidates(model, task, x, read)
        for act in (0,1):
            cue = x.copy()
            cue[np.arange(len(x)), read.argmax(1), task.rule_slice.start+act] = 1
            np.testing.assert_array_equal(predictions[:, act],
                model.forward(x, read, control_drive=cue).data.argmax(1))
        self.assertTrue(np.all(x[:, :, task.rule_slice] == 0))

    def test_world_feedback_is_only_outcome_and_noise(self):
        # Both candidate actions produce the selected operand; row 1 is reversed.
        targets = np.array([[0,1],[4,2]])
        predictions = np.array([[0,1],[2,4]])
        rule = np.array([0,1])
        np.testing.assert_array_equal(r.feedback(targets, predictions, rule,
            np.array([0,0]), np.array([False,True])), [1.,0.])
        np.testing.assert_array_equal(r.feedback(targets,predictions,rule,
            np.array([1,1]),np.array([False,True])), [0.,1.])

    def test_hidden_world_randomizes_initial_and_reversal(self):
        s = r.scenario(np.random.default_rng(2), 128, 100, 8, .08, .2)
        self.assertEqual(s.rules.shape,(128,100))
        self.assertTrue(.35 < s.rules.mean() < .65)
        self.assertTrue(.06 < (s.rules[1:] != s.rules[:-1]).mean() < .10)
        self.assertTrue(.16 < s.noise.mean() < .24)
        self.assertTrue(np.all(s.indices < 8))

    def test_fixed_and_adaptive_are_causal_and_trainable(self):
        for mode in ('fixed','adaptive'):
            m = r.ErrorController(mode)
            initial = m.initial(2)
            np.testing.assert_allclose(m.predict(initial, np.array([0,1])), .5)
            after = m.update(initial,np.array([0,1]),np.array([1.,0.]))
            # Two observations provide evidence for rule zero, not opposite directions.
            self.assertTrue((after < 0).all())
            actions = np.tile([[0,1]],(12,1))
            rewards = np.tile([[1.,0.]],(12,1))
            before = m.loss(actions,rewards)
            from autodiff import Adam
            opt = Adam(m.params.values(),lr=.025)
            for _ in range(20):
                loss = m.loss(actions,rewards)
                loss.backward(); opt.step()
            self.assertLess(float(m.loss(actions,rewards).data), float(before.data))

    def test_bayes_known_likelihood(self):
        # Perfect body, eta=.2, hazard=.1. After success choosing A:
        # posterior rule B=.2, next prior B=.1+.8*.2=.26.
        b = r.BayesController(.1,np.array([[.8,.2],[.2,.8]]))
        state = b.update(b.initial(1),np.array([0]),np.array([1.]))
        np.testing.assert_allclose(state,[.26],atol=1e-6)
        np.testing.assert_allclose(b.predict(state,np.array([1])),[.356],atol=1e-6)

    def test_feedback_ablation_is_chance_and_prediction_precedes_outcome(self):
        pool = r.Pool(np.array([[0,1],[3,4]]), np.array([[0,1],[3,4]]))
        env = r.scenario(np.random.default_rng(0),100,512,2,.04,.18)
        m = r.ErrorController('adaptive')
        run = r.evaluate(m,pool,env,'ablated',seed=42)
        self.assertTrue(.47 < run['rule_accuracy'] < .53)
        self.assertEqual(run['first_prediction'],.5)


if __name__ == '__main__':
    unittest.main()
