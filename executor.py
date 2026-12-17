"""Reference interpreter: runs a graph op-by-op with NumPy. Slow but obviously correct.
Used as the 'ground truth' to test every optimization pass and every code generator."""
import numpy as np
from .ops import eval_node


def run_graph(g, feeds):
    env = {}
    for name, node in g.nodes.items():
        if node.op == "input":
            arr = np.ascontiguousarray(feeds[name], dtype=np.float32)
            assert arr.shape == node.shape, f"input {name}: expected {node.shape}, got {arr.shape}"
            env[name] = arr
        elif node.op == "const":
            env[name] = node.attrs["value"]
        else:
            env[name] = eval_node(node, [env[i] for i in node.inputs])
    return [env[o] for o in g.outputs]