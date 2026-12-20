"""Balanced successor to the original excluded-key/value benchmark.

All values are sampled independently of keys, layout and rule. Only a
source/receiver spatial relation is withheld; no answer class is excluded.
Counterfactual panels use *identical* surroundings and enumerate answers.
"""
import numpy as np


class BalancedTask:
    def __init__(self, config, kind="lookup", values=5):
        if kind not in ("lookup", "switch", "mixed"):
            raise ValueError(kind)
        self.c, self.kind, self.values = config, kind, values
        self.sources = config.rows * config.cols
        if config.depth < 2 or self.sources < 2:
            raise ValueError("need distinct sensory/cue planes, two or more columns")
        self.n = config.depth * self.sources
        self.keys = self.sources + 4
        self.fields = 1 if kind == "lookup" else 2
        self.rules = {"lookup": 0, "switch": 2, "mixed": 3}[kind]
        self.vslice = slice(self.keys, self.keys + self.fields * values)
        self.qslice = slice(self.vslice.stop, self.vslice.stop + self.keys + self.rules)
        self.rule_slice = slice(self.qslice.stop - self.rules, self.qslice.stop)
        self.input_dim = self.qslice.stop + 2
        self.absent = values
        self.classes = values + 1
        self.cue_channels = np.zeros(self.input_dim, dtype=np.float32)
        self.cue_channels[self.qslice] = 1
        self.cue_channels[-1] = 1

    def held_source(self, pos):
        # A balanced one-to-one pairing: for every cue position, exactly one
        # source position is withheld. This is a layout generalization test.
        return (pos + self.sources // 2) % self.sources

    def answer(self, a, b, rule):
        if self.kind == "lookup" or rule == 0:
            return int(a)
        if self.kind == "switch":
            return int(b)
        return int((a + (b if rule == 1 else -b)) % self.values)

    def batch(self, rng, size, ood=False, absent_rate=.2):
        d = np.zeros((size, self.n, self.input_dim), np.float32)
        r = np.zeros((size, self.n), np.float32)
        y = np.zeros(size, np.int64)
        meta = []
        nodes = np.arange(self.sources)
        for i in range(size):
            keys = rng.choice(self.keys, self.sources, replace=False)
            a = rng.integers(self.values, size=self.sources)
            b = rng.integers(self.values, size=self.sources) if self.fields==2 else np.zeros(self.sources, int)
            pos = int(rng.integers(self.sources))
            held = self.held_source(pos)
            rule = int(rng.integers(self.rules)) if self.rules else 0
            absent = not ood and rng.random() < absent_rate
            if absent:
                query = int(rng.choice(np.setdiff1d(np.arange(self.keys), keys)))
                source = -1
                y[i] = self.absent
            else:
                source = held if ood else int(rng.choice(nodes[nodes != held]))
                query = int(keys[source])
                y[i] = self.answer(a[source], b[source], rule)
            d[i, nodes, keys] = 1
            d[i, nodes, self.keys+a] = 1
            if self.fields == 2:
                d[i, nodes, self.keys+self.values+b] = 1
            d[i, nodes, -2] = 1
            at = (self.c.depth-1)*self.sources + pos
            d[i, at, self.qslice.start+query] = 1
            if self.rules:
                d[i, at, self.rule_slice.start+rule] = 1
            d[i, at, -1] = 1
            r[i, at] = 1
            meta.append(dict(keys=keys.tolist(), a=a.tolist(), b=b.tolist(),
                             query=query, rule=rule, source_node=source,
                             cue_node=at, answer=int(y[i])))
        return d, r, y, meta

    def stress(self, drive, cue_scale=1., value_scale=1.,
               cue_mode="query_rule_only"):
        """Legacy cue stress changes a ratio, not pure amplitude.

        uniform: all cue channels including role; direction_only: relative
        query/rule scaling at constant cue-vector norm; flag_only: role only.
        """
        x = drive.copy()
        mask=self.cue_channels.astype(bool)
        if cue_mode=="uniform":
            x[:,:,mask]*=cue_scale
        elif cue_mode=="flag_only":
            x[:,:,-1]*=cue_scale
        elif cue_mode in ("query_rule_only","direction_only"):
            x[:,:,self.qslice]*=cue_scale
            if cue_mode=="direction_only":
                old=np.linalg.norm(drive[:,:,mask],axis=-1,keepdims=True)
                new=np.linalg.norm(x[:,:,mask],axis=-1,keepdims=True)
                x[:,:,mask]*=np.divide(old,new,out=np.ones_like(old),where=new>0)
        else:
            raise ValueError(cue_mode)
        x[:, :, self.vslice] *= value_scale
        return x

    def counterfactual(self, batch, kind, shift=1):
        """Same layout, keys, distractors, etc. Change only target A or rule.

        Present queries only. The caller must filter unchanged-answer rule
        pairs when computing switch success; the same answer is legitimate
        for distinct operations when b == 0.
        """
        x, read, y, metas = batch
        x, y = x.copy(), y.copy()
        for i, m in enumerate(metas):
            j = m["source_node"]
            if j < 0:
                raise ValueError("counterfactual requires present queries")
            a, b, rule = m["a"][j], m["b"][j], m["rule"]
            if kind == "payload":
                if self.kind == "switch" and rule == 1:
                    b = (b + shift) % self.values
                    start = self.keys+self.values
                    x[i, j, start:start+self.values] = 0
                    x[i, j, start+b] = 1
                else:
                    a = (a + shift) % self.values
                    x[i, j, self.keys:self.keys+self.values] = 0
                    x[i, j, self.keys+a] = 1
            elif kind == "rule" and self.rules:
                rule = (rule + shift) % self.rules
                x[i, m["cue_node"], self.rule_slice] = 0
                x[i, m["cue_node"], self.rule_slice.start+rule] = 1
            else:
                raise ValueError(kind)
            y[i] = self.answer(a, b, rule)
        return x, read, y, metas
