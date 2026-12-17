"""Graph IR: a tiny SSA-style dataflow graph (the same idea as TVM Relay / MLIR / torch.fx)."""
import copy
from dataclasses import dataclass
import numpy as np
from .ops import EW


@dataclass
class Node:
    name: str        # unique SSA name, e.g. "v3"
    op: str          # "input" | "const" | "add" | "matmul" | "fused_ew" ...
    inputs: list     # names of producer nodes
    attrs: dict      # op specific data (const value, fused body ...)
    shape: tuple


class Graph:
    def __init__(self):
        self.nodes = {}      # name -> Node, insertion order == topological order
        self.outputs = []    # names of output nodes
        self._n = 0

    # ---------- construction ----------
    def _fresh(self, prefix="v"):
        while True:
            name = f"{prefix}{self._n}"
            self._n += 1
            if name not in self.nodes:
                return name

    def input(self, name, shape):
        assert name not in self.nodes, f"duplicate name {name}"
        self.nodes[name] = Node(name, "input", [], {}, tuple(shape))
        return name

    def const(self, value):
        arr = np.asarray(value, dtype=np.float32)
        return self.add("const", [], {"value": arr})

    def add(self, op, inputs, attrs=None, name=None, shape=None):
        attrs = attrs or {}
        if shape is None:
            shape = self._infer_shape(op, inputs, attrs)
        name = name or self._fresh()
        assert name not in self.nodes, f"duplicate name {name}"
        self.nodes[name] = Node(name, op, list(inputs), attrs, tuple(shape))
        return name

    def _infer_shape(self, op, inputs, attrs):
        shapes = [self.nodes[i].shape for i in inputs]
        if op == "const":
            return attrs["value"].shape
        if op in EW:
            return np.broadcast_shapes(*shapes)
        if op == "matmul":
            (m, k1), (k2, n) = shapes
            assert k1 == k2, f"matmul shape mismatch {shapes}"
            return (m, n)
        if op == "softmax":
            return shapes[0]
        raise NotImplementedError(op)

    # ---------- analysis / mutation helpers used by passes ----------
    def consumers(self):
        c = {n: set() for n in self.nodes}
        for n, node in self.nodes.items():
            for i in node.inputs:
                c[i].add(n)
        return c

    def replace_uses(self, old, new):
        for node in self.nodes.values():
            node.inputs = [new if i == old else i for i in node.inputs]
        self.outputs = [new if o == old else o for o in self.outputs]

    def copy(self):
        return copy.deepcopy(self)

    # ---------- pretty printing ----------
    def dump(self):
        lines = []
        for name, node in self.nodes.items():
            if node.op == "input":
                rhs = f"input{list(node.shape)}"
            elif node.op == "const":
                v = node.attrs["value"]
                rhs = f"const({v.item():g})" if v.size == 1 else f"const{list(v.shape)}"
            elif node.op == "fused_ew":
                chain = " -> ".join(b["op"] for b in node.attrs["body"])
                rhs = f"fused_ew[{chain}]({', '.join(node.inputs)})"
            else:
                rhs = f"{node.op}({', '.join(node.inputs)})"
            mark = "   <- OUTPUT" if name in self.outputs else ""
            lines.append(f"  {name:<8} = {rhs:<55} : {list(node.shape)}{mark}")
        return "\n".join(lines)

    def to_dot(self):
        """Graphviz source. Render with:  dot -Tpng graph.dot -o graph.png"""
        out = ["digraph G {", "  rankdir=TB; node [shape=box, fontname=Helvetica];"]
        for name, node in self.nodes.items():
            label = node.op if node.op != "fused_ew" else "fused\\n" + "→".join(b["op"] for b in node.attrs["body"])
            out.append(f'  "{name}" [label="{name}\\n{label}\\n{list(node.shape)}"];')
            for i in node.inputs:
                out.append(f'  "{i}" -> "{name}";')
        out.append("}")
        return "\n".join(out)