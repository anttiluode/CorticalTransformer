"""Small reverse-mode NumPy engine used by the CPU experiment.
All training gradients flow through the actual recurrent lattice.
Arrays are float32; no optional ML framework is needed.
"""
import numpy as np


def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, size in enumerate(shape):
        if size == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    def __init__(self, value, parents=(), requires_grad=False):
        self.data = np.asarray(value, dtype=np.float32)
        self.parents = tuple((p, f) for p, f in parents if p.requires_grad)
        self.requires_grad = requires_grad or bool(self.parents)
        self.grad = None

    @staticmethod
    def of(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def backward(self):
        if self.data.size != 1:
            raise ValueError("backward requires a scalar")
        nodes, seen = [], set()
        def visit(t):
            if id(t) not in seen:
                seen.add(id(t))
                for p, _ in t.parents:
                    visit(p)
                nodes.append(t)
        visit(self)
        for t in nodes:
            t.grad = np.zeros_like(t.data)
        self.grad[...] = 1
        for t in reversed(nodes):
            for p, fn in t.parents:
                p.grad += fn(t.grad)

    def __add__(self, other):
        b = self.of(other)
        return Tensor(self.data + b.data, (
            (self, lambda g: unbroadcast(g, self.data.shape)),
            (b, lambda g: unbroadcast(g, b.data.shape))))
    __radd__ = __add__

    def __neg__(self):
        return Tensor(-self.data, ((self, lambda g: -g),))

    def __sub__(self, other):
        return self + (-self.of(other))

    def __rsub__(self, other):
        return self.of(other) + (-self)

    def __mul__(self, other):
        b = self.of(other)
        return Tensor(self.data * b.data, (
            (self, lambda g: unbroadcast(g*b.data, self.data.shape)),
            (b, lambda g: unbroadcast(g*self.data, b.data.shape))))
    __rmul__ = __mul__

    def __truediv__(self, other):
        b = self.of(other)
        return self * b.pow(-1)

    def pow(self, p):
        return Tensor(self.data**p, ((self, lambda g: g*p*self.data**(p-1)),))

    def __matmul__(self, other):
        b = self.of(other)
        return Tensor(self.data @ b.data, (
            (self, lambda g: unbroadcast(g @ b.data.swapaxes(-1,-2), self.data.shape)),
            (b, lambda g: unbroadcast(self.data.swapaxes(-1,-2) @ g, b.data.shape))))

    def reshape(self, *shape):
        return Tensor(self.data.reshape(*shape), ((self, lambda g: g.reshape(self.data.shape)),))

    def transpose(self, *axes):
        inv = tuple(np.argsort(axes))
        return Tensor(self.data.transpose(axes), ((self, lambda g: g.transpose(inv)),))

    def sum(self, axis=None, keepdims=False):
        out = self.data.sum(axis=axis, keepdims=keepdims)
        def backward(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, self.data.shape)
        return Tensor(out, ((self, backward),))

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis, keepdims) / n

    def exp(self):
        y = np.exp(self.data)
        return Tensor(y, ((self, lambda g: g*y),))

    def log(self):
        return Tensor(np.log(self.data), ((self, lambda g: g/self.data),))

    def sigmoid(self):
        y = np.exp(-np.logaddexp(0., -self.data))
        return Tensor(y, ((self, lambda g: g*y*(1-y)),))

    def softplus(self):
        y = np.logaddexp(0., self.data)
        p = np.exp(-np.logaddexp(0., -self.data))
        return Tensor(y, ((self, lambda g: g*p),))

    def silu(self):
        return self * self.sigmoid()


def rms(x, eps=1e-5):
    return x / ((x*x).mean(-1, True) + eps).pow(.5)


def cross_entropy(logits, labels):
    # Subtracting a detached max is valid: softmax is shift invariant.
    z = logits - logits.data.max(axis=-1, keepdims=True)
    onehot = np.eye(z.data.shape[-1], dtype=np.float32)[labels]
    loss = z.exp().sum(-1).log() - (z*onehot).sum(-1)
    return loss.mean()


class Adam:
    def __init__(self, params, lr=.003, clip=1.):
        self.params = list(params)
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.lr, self.clip, self.t = lr, clip, 0

    def step(self):
        self.t += 1
        grads = [np.zeros_like(p.data) if p.grad is None else p.grad for p in self.params]
        norm = float(np.sqrt(sum(float(np.sum(g.astype(np.float64)**2)) for g in grads)))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite gradients")
        scale = min(1., self.clip/max(norm, 1e-12))
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            g = g*scale
            m *= .9; m += .1*g
            v *= .999; v += .001*g*g
            p.data -= self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
        return norm
