"""Replace every com.microsoft GroupQueryAttention node of a decoder with plain ONNX operators
(Reshape, Transpose, Gather, Split, Mul, Concat or ScatterElements, MatMul, Where, Softmax). DirectML computes
GroupQueryAttention wrongly for Gemma 3 (ONNX Runtime 1.24.4) and the plain operators rightly.

rewrite_gqa.py <in.onnx> <out.onnx> [--f16] [--static]

The output must be saved beside the input's external weight files; they are not loaded or
copied. --f16: the attention runs in float16 (the q4f16 variant).

--static: the cache keeps one fixed length L instead of growing by one token a step, so the
shapes of a decoding step never change (DirectML recompiles when they do). The caller passes
past_key_values of length L (zeros at first) and an attention_mask of length L with ones for
the tokens so far, the new ones included. The new keys and values are written into their
slots; "present" comes back with the same length L and is fed in again as it is.

What the operator does, as reproduced here:
  positions of the new tokens = past length .. total length - 1
  q, k are rotated by the cos/sin caches (halves layout, not interleaved)
  present key/value = past key/value followed by the new rotated key / new value
  each of the kv heads serves num_heads / kv_num_heads query heads
  a query at position p sees keys p - local_window_size .. p (all keys up to p if no window)
  scores = q.k * scale + attention bias; softmax; times values."""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
ftype = np.float16 if "--f16" in sys.argv else np.float32
NEG = float(np.finfo(ftype).min)
STATIC = "--static" in sys.argv

m = onnx.load(src, load_external_data=False)
g = m.graph
init = {i.name: i for i in g.initializer}
new_inits, shared = [], {}


def const(name, arr):
    if name not in shared:
        new_inits.append(numpy_helper.from_array(arr, name))
        shared[name] = name
    return name


def i64(vals):
    return const("/gqa/i64/" + "_".join(map(str, vals)), np.array(vals, dtype=np.int64))


# Sequence length and total length are already scalars in the graph (the builder's shared dims).
S = "/model/shared_dims/root_input/Gather_1/output_0"
T = "/model/shared_dims/attention_mask/Gather_1/output_0"
produced = {o for n in g.node for o in n.output}
assert S in produced and T in produced, "expected the builder's shared dimension nodes"

out_nodes = []


def N(op, ins, name, outs=None, **kw):
    outs = outs or [name]
    out_nodes.append(helper.make_node(op, ins, outs, name=name, **kw))
    return outs[0] if len(outs) == 1 else outs


def common():
    """Positions of the new tokens and of all keys; made once, before the first attention."""
    if "pos" in shared:
        return
    zero, one = const("/gqa/zero", np.array(0, dtype=np.int64)), const("/gqa/one", np.array(1, dtype=np.int64))
    # Tokens so far: the mask's length, or in static mode the number of ones in it.
    seen = N("ReduceSum", ["attention_mask"], "/gqa/seen", keepdims=0) if STATIC else T
    past = N("Sub", [seen, S], "/gqa/past_len")
    shared["pos"] = N("Range", [past, seen, one], "/gqa/pos")  # [S]
    keys = N("Range", [zero, T, one], "/gqa/keys")  # [T]
    shared["pos_col"] = N("Unsqueeze", [shared["pos"], i64([1])], "/gqa/pos_col")  # [S,1]
    shared["key_row"] = N("Unsqueeze", [keys, i64([0])], "/gqa/key_row")  # [1,T]
    shared["future"] = N("Greater", [shared["key_row"], shared["pos_col"]], "/gqa/future")  # [S,T]


def hidden(window):
    """[S,T] bool: true where a query must not look."""
    key = f"hidden{window}"
    if key not in shared:
        if window > 0:
            first = N("Sub", [shared["pos_col"], const(f"/gqa/w{window}", np.array(window, dtype=np.int64))], f"/gqa/first{window}")
            old = N("Less", [shared["key_row"], first], f"/gqa/old{window}")
            shared[key] = N("Or", [shared["future"], old], f"/gqa/hidden{window}")
        else:
            shared[key] = shared["future"]
    return shared[key]


def cache_rows(cache):
    key = "rows:" + cache
    if key not in shared:
        shared[key] = N("Gather", [cache, shared["pos"]], f"/gqa/rows/{cache}", axis=0)  # [S, D/2]
    return shared[key]


count = 0
for n in g.node:
    if n.op_type != "GroupQueryAttention":
        out_nodes.append(n)
        continue
    common()
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    assert a.get("do_rotary", 0) == 1 and a.get("rotary_interleaved", 0) == 0 and a.get("softcap", 0.0) == 0.0, a
    ins = list(n.input) + [""] * (11 - len(n.input))
    q, k, v, past_k, past_v, cos, sin, pos_ids, bias = ins[0], ins[1], ins[2], ins[3], ins[4], ins[7], ins[8], ins[9], ins[10]
    assert not pos_ids, "position_ids input is not handled"
    out, present_k, present_v = n.output
    H, KH = a["num_heads"], a["kv_num_heads"]
    D = init[cos].dims[1] * 2
    scale = a.get("scale", 0.0) or 1.0 / np.sqrt(D)
    p = f"/gqa/{count}/"
    count += 1

    def heads(x, nh, tag):
        r = N("Reshape", [x, i64([0, 0, nh, D])], p + tag + "/split_heads")
        return N("Transpose", [r, ], p + tag + "/heads", perm=[0, 2, 1, 3])  # [B,nh,S,D]

    def rotate(x, tag):
        c, s = cache_rows(cos), cache_rows(sin)
        x1, x2 = N("Split", [x], p + tag + "/halves", outs=[p + tag + "/x1", p + tag + "/x2"], axis=-1, num_outputs=2)
        lo = N("Sub", [N("Mul", [x1, c], p + tag + "/x1c"), N("Mul", [x2, s], p + tag + "/x2s")], p + tag + "/lo")
        hi = N("Add", [N("Mul", [x2, c], p + tag + "/x2c"), N("Mul", [x1, s], p + tag + "/x1s")], p + tag + "/hi")
        return N("Concat", [lo, hi], p + tag + "/rot", axis=-1)

    qr = rotate(heads(q, H, "q"), "q")
    kr = rotate(heads(k, KH, "k"), "k")
    vh = heads(v, KH, "v")
    def store(old, new, tag, name):
        if not STATIC:
            return N("Concat", [old, new], p + tag, outs=[name], axis=2)  # [B,KH,T,D]
        # Write the new rows into their slots: one copy of the cache, no transposes.
        if "slots" not in shared:
            at = N("Reshape", [shared["pos"], i64([1, 1, -1, 1])], "/gqa/slot_at")
            shared["slots"] = N("Expand", [at, N("Shape", [new], "/gqa/new_shape")], "/gqa/slots")  # [B,KH,S,D]
        return N("ScatterElements", [old, shared["slots"], new], p + tag, outs=[name], axis=2)

    store(past_k, kr, "present_k", present_k)
    store(past_v, vh, "present_v", present_v)

    # Each kv head serves G query heads in a row. The G heads of a group are laid side by side
    # as G*S query rows of their kv head, so every product is a plain 4-D MatMul against the
    # cache as it is: nothing of the cache's size is copied. (A 5-D broadcast MatMul would be
    # shorter, but DirectML rejects it.)
    G = H // KH
    qg = N("Reshape", [qr, i64([0, KH, -1, D])], p + "qg")  # [B,KH,G*S,D]
    kt = N("Transpose", [present_k], p + "kt", perm=[0, 1, 3, 2])  # [B,KH,D,T]; fused into the MatMul
    sc = N("MatMul", [qg, kt], p + "qk")  # [B,KH,G*S,T]
    sc = N("Mul", [sc, const(f"/gqa/scale{scale}", np.array(scale, dtype=ftype))], p + "scaled")
    if bias:
        key = f"bias{G}:" + bias
        if key not in shared:
            shared[key] = N("Tile", [bias, i64([1, 1, G, 1])], f"/gqa/bias_x{G}/" + bias.strip("/").replace("/", "_"))  # [B,1,G*S,T]
        sc = N("Add", [sc, shared[key]], p + "biased")
    w = a.get("local_window_size", -1)
    key = f"hidden{w}x{G}"
    if key not in shared:
        shared[key] = N("Tile", [hidden(w), i64([G, 1])], f"/gqa/{key}")  # [G*S,T]
    sc = N("Where", [shared[key], const("/gqa/neg", np.array(NEG, dtype=ftype)), sc], p + "masked")
    pr = N("Softmax", [sc], p + "probs", axis=-1)
    o = N("MatMul", [pr, present_v], p + "pv")  # [B,KH,G*S,D]
    o = N("Reshape", [o, i64([0, KH, G, -1, D])], p + "split")  # [B,KH,G,S,D]
    o = N("Transpose", [o], p + "merge", perm=[0, 3, 1, 2, 4])  # [B,S,KH,G,D]
    N("Reshape", [o, i64([0, 0, H * D])], p + "out", outs=[out])

del g.node[:]
g.node.extend(out_nodes)
g.initializer.extend(new_inits)
onnx.save(m, dst)
print(f"rewrote {count} GroupQueryAttention nodes; {len(out_nodes)} nodes; saved {dst}")
