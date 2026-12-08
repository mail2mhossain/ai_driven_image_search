"""Replace every com.microsoft MultiHeadAttention node of an image encoder with plain ONNX
operators that work through the queries in chunks, to cut the peak memory on the graphics card.

rewrite_mha.py <in.onnx> <out.onnx> <chunks>

Gemma 3's image encoder attends over 4096 patches with 16 heads. As one operator that is a
16 x 4096 x 4096 table of scores (0.54 GB in float16) and a second one of the same size after
the softmax. Here the queries are split into <chunks> equal pieces along the sequence; each
piece makes its own, smaller table, and the pieces are joined again. The result is the same
numbers. <chunks> must divide the sequence length; 1 keeps one table.

Only the form used by that encoder is handled: inputs q, k, v already projected, no mask, no
bias, no cache. The output must be saved beside the input's external weight files."""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, dst, C = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src, load_external_data=False)
g = m.graph
init = {i.name: i for i in g.initializer}
new_inits, done = [], set()


def const(name, arr):
    if name not in done:
        new_inits.append(numpy_helper.from_array(arr, name))
        done.add(name)
    return name


def i64(vals):
    return const("/mha/i64/" + "_".join(map(str, vals)), np.array(vals, dtype=np.int64))


# Width of the attention, from the bias of the first query projection.
out_nodes, count = [], 0


def N(op, ins, name, outs=None, **kw):
    outs = outs or [name]
    out_nodes.append(helper.make_node(op, ins, outs, name=name, **kw))
    return outs[0] if len(outs) == 1 else outs


prod = {o: n for n in g.node for o in n.output}
for n in g.node:
    if n.op_type != "MultiHeadAttention":
        out_nodes.append(n)
        continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    q, k, v = n.input[0], n.input[1], n.input[2]
    assert not any(n.input[3:]), "mask, bias or cache inputs are not handled"
    assert len(n.output) == 1 or not any(n.output[1:]), "cache outputs are not handled"
    H = a["num_heads"]
    bias = init[prod[q].input[1]]  # q = MatMul + bias
    W = bias.dims[0]
    D = W // H
    ftype = np.float16 if bias.data_type == TensorProto.FLOAT16 else np.float32
    scale = a.get("scale", 0.0) or 1.0 / np.sqrt(D)
    p = f"/mha/{count}/"
    count += 1

    def heads(x, tag, perm):
        r = N("Reshape", [x, i64([0, 0, H, D])], p + tag + "/split_heads")
        return N("Transpose", [r], p + tag + "/heads", perm=perm)

    qh = heads(q, "q", [0, 2, 1, 3])  # [B,H,S,D]
    qh = N("Mul", [qh, const(f"/mha/scale{scale}", np.array(scale, dtype=ftype))], p + "q/scaled")
    kt = heads(k, "k", [0, 2, 3, 1])  # [B,H,D,S]
    vh = heads(v, "v", [0, 2, 1, 3])  # [B,H,S,D]
    pieces = [qh] if C == 1 else N("Split", [qh], p + "q/pieces", outs=[f"{p}q/piece{c}" for c in range(C)], axis=2, num_outputs=C)
    outs = []
    for c, qc in enumerate(pieces):
        sc = N("MatMul", [qc, kt], f"{p}{c}/qk")  # [B,H,S/C,S]
        pr = N("Softmax", [sc], f"{p}{c}/probs", axis=-1)
        outs.append(N("MatMul", [pr, vh], f"{p}{c}/pv"))  # [B,H,S/C,D]
    o = outs[0] if C == 1 else N("Concat", outs, p + "joined", axis=2)
    o = N("Transpose", [o], p + "merge", perm=[0, 2, 1, 3])  # [B,S,H,D]
    N("Reshape", [o, i64([0, 0, W])], p + "out", outs=[n.output[0]])

del g.node[:]
g.node.extend(out_nodes)
g.initializer.extend(new_inits)
del g.value_info[:]
onnx.save(m, dst)
print(f"rewrote {count} MultiHeadAttention nodes in {C} chunk(s); {len(out_nodes)} nodes; saved {dst}")
