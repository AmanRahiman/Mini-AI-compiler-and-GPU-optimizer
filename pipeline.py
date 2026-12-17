"""Pass manager: runs the passes in order, repeating the cheap clean-ups until nothing changes (fixpoint)."""
from .passes import constant_folding, cse, dce, fusion

COMPUTE_OPS = {"matmul", "softmax", "fused_ew"}


def _is_kernel(node):
    from .ops import EW
    return node.op in COMPUTE_OPS or node.op in EW


def num_kernels(g):
    return sum(_is_kernel(n) for n in g.nodes.values())


def memory_traffic_bytes(g):
    """Bytes each kernel reads + writes from main memory (4 bytes/float). Fusion lowers this number."""
    import numpy as np
    size = lambda n: int(np.prod(g.nodes[n].shape)) if g.nodes[n].shape else 1
    total = 0
    for name, node in g.nodes.items():
        if _is_kernel(node):
            total += 4 * (sum(size(i) for i in set(node.inputs)) + size(name))
    return total


def optimize(graph, fuse=True, verbose=False):
    g = graph.copy()
    stats = {"kernels_before": num_kernels(g), "bytes_before": memory_traffic_bytes(g),
             "nodes_before": len(g.nodes), "removed": {}}
    for it in range(20):
        c1 = constant_folding.run(g)
        c2 = cse.run(g)
        d = dce.run(g)
        stats["removed"] = {k: stats["removed"].get(k, 0) + v
                            for k, v in {"folded/simplified": c1, "cse": c2, "dce": d}.items()}
        if verbose:
            print(f"  iteration {it}: folded={c1} cse={c2} dce={d}")
        if c1 + c2 + d == 0:
            break
    stats["fused_merges"] = fusion.fuse(g) if fuse else (fusion.lower(g) or 0)
    dce.run(g)
    stats.update(kernels_after=num_kernels(g), bytes_after=memory_traffic_bytes(g), nodes_after=len(g.nodes))
    return g, stats