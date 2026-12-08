"""Make a copy of a model whose only output is one inner tensor, to find the first operator
that a GPU provider computes differently from the CPU. The copy must sit beside the original's
external weight files, which are not loaded.

cut_at.py <model.onnx> list [N]            first N nodes: operator, output name
cut_at.py <model.onnx> <out.onnx> <tensor>[,<also>...] [FLOAT|FLOAT16]

The first tensor is the output that gets compared; the others are kept as outputs too (some
operators fail on DirectML when an output of theirs is left unused)."""
import sys
import onnx
from onnx import helper, TensorProto

m = onnx.load(sys.argv[1], load_external_data=False)
g = m.graph
if sys.argv[2] == "list":
    for n in list(g.node)[: int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
        print(f"{n.op_type:32} {n.output[0]}   <- {', '.join(n.input[:3])}")
    sys.exit()

dst, tensors = sys.argv[2], sys.argv[3].split(",")
kind = getattr(TensorProto, sys.argv[4] if len(sys.argv) > 4 else "FLOAT")
# Keep only the nodes the tensor depends on.
by_out = {o: n for n in g.node for o in n.output}
keep, stack = set(), list(tensors)
while stack:
    t = stack.pop()
    n = by_out.get(t)
    if n is None or id(n) in keep:
        continue
    keep.add(id(n))
    stack.extend(i for i in n.input if i)
nodes = [n for n in g.node if id(n) in keep]
used = {i for n in nodes for i in n.input}
inits = [i for i in g.initializer if i.name in used]
inputs = [i for i in g.input if i.name in used]
out = helper.make_graph(nodes, g.name, inputs, [helper.make_tensor_value_info(t, kind, None) for t in tensors], inits)
onnx.save(helper.make_model(out, opset_imports=list(m.opset_import), ir_version=m.ir_version), dst)
print(f"{len(nodes)} nodes, {len(inputs)} inputs, saved {dst}")
