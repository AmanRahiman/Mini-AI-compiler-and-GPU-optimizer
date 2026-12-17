"""Operator table: the single source of truth for what each op means.

Every elementwise (EW) op carries
  * a NumPy implementation  -> used by the reference interpreter + constant folding
  * a C / CUDA expression   -> used by the code generators
so the interpreter and the generated code can never silently disagree.
"""
from collections import namedtuple
import numpy as np

EwOp = namedtuple("EwOp", "arity c_expr np_fn")


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


EW = {
    "add":     EwOp(2, "({0} + {1})", lambda a, b: a + b),
    "sub":     EwOp(2, "({0} - {1})", lambda a, b: a - b),
    "mul":     EwOp(2, "({0} * {1})", lambda a, b: a * b),
    "div":     EwOp(2, "({0} / {1})", lambda a, b: a / b),
    "neg":     EwOp(1, "(-{0})", lambda a: -a),
    "relu":    EwOp(1, "fmaxf({0}, 0.0f)", lambda a: np.maximum(a, 0)),
    "sigmoid": EwOp(1, "(1.0f / (1.0f + expf(-{0})))", lambda a: 1.0 / (1.0 + np.exp(-a))),
    "tanh":    EwOp(1, "tanhf({0})", np.tanh),
    "exp":     EwOp(1, "expf({0})", np.exp),
    "gelu":    EwOp(1, "(0.5f * {0} * (1.0f + tanhf(0.7978845608f * ({0} + 0.044715f * {0} * {0} * {0}))))", _gelu),
}

# Non-elementwise ops: "input", "const", "matmul", "softmax", and the compiler-made "fused_ew".


def eval_node(node, args):
    """Reference (NumPy) semantics of one node."""
    op = node.op
    if op in EW:
        out = EW[op].np_fn(*args)
    elif op == "fused_ew":
        env = dict(zip(node.inputs, args))
        for b in node.attrs["body"]:
            env[b["name"]] = EW[b["op"]].np_fn(*[env[i] for i in b["inputs"]])
        out = env[node.name]
    elif op == "matmul":
        out = args[0] @ args[1]
    elif op == "softmax":
        x = args[0]
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        out = e / e.sum(axis=-1, keepdims=True)
    else:
        raise NotImplementedError(f"eval_node: {op}")
    return np.ascontiguousarray(np.broadcast_to(out, node.shape), dtype=np.float32)