"""Frontend: lets you write model code in normal Python; every operation records a graph node.
(This is what torch.fx / jax.make_jaxpr / tf.function tracing do, in miniature.)"""
import numpy as np
from .ir import Graph


class Tensor:
    def __init__(self, g, name):
        self.g, self.name = g, name

    @property
    def shape(self):
        return self.g.nodes[self.name].shape

    def _bin(self, op, other, reverse=False):
        o = other if isinstance(other, Tensor) else Tensor(self.g, self.g.const(other))
        a, b = (o, self) if reverse else (self, o)
        return Tensor(self.g, self.g.add(op, [a.name, b.name]))

    def __add__(self, o):  return self._bin("add", o)
    def __radd__(self, o): return self._bin("add", o, True)
    def __sub__(self, o):  return self._bin("sub", o)
    def __rsub__(self, o): return self._bin("sub", o, True)
    def __mul__(self, o):  return self._bin("mul", o)
    def __rmul__(self, o): return self._bin("mul", o, True)
    def __truediv__(self, o):  return self._bin("div", o)
    def __rtruediv__(self, o): return self._bin("div", o, True)
    def __neg__(self):     return _unary("neg", self)
    def __matmul__(self, o): return Tensor(self.g, self.g.add("matmul", [self.name, o.name]))


def _unary(op, x):
    return Tensor(x.g, x.g.add(op, [x.name]))


def relu(x):    return _unary("relu", x)
def sigmoid(x): return _unary("sigmoid", x)
def tanh(x):    return _unary("tanh", x)
def exp(x):     return _unary("exp", x)
def gelu(x):    return _unary("gelu", x)
def softmax(x): return _unary("softmax", x)


class Builder:
    """Usage:  b = Builder(); x = b.input("x",(4,8)); y = relu(x @ w); b.output(y); g = b.graph"""
    def __init__(self):
        self.graph = Graph()

    def input(self, name, shape):
        return Tensor(self.graph, self.graph.input(name, shape))

    def constant(self, value):
        return Tensor(self.graph, self.graph.const(value))

    def output(self, *tensors):
        self.graph.outputs.extend(t.name for t in tensors)