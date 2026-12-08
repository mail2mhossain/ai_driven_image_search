"""Print a model's inputs, outputs and operator counts (top level and inside subgraphs),
without loading its external weight files.
onnx_ops.py <model.onnx>"""
import sys
from collections import Counter
import onnx

m = onnx.load(sys.argv[1], load_external_data=False)
T = onnx.TensorProto.DataType.Name


def shape(v):
    t = v.type.tensor_type
    return f"{T(t.elem_type)} [{', '.join(str(d.dim_value or d.dim_param) for d in t.shape.dim)}]"


def count(graph, acc, depth, where):
    for n in graph.node:
        acc[(n.domain or "ai.onnx") + ":" + n.op_type] += 1
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                where.append((depth + 1, n.op_type, a.name, len(a.g.node)))
                count(a.g, acc, depth + 1, where)
    return acc


print("opsets:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
ins = list(m.graph.input)
print("inputs:", len(ins))
for v in ins[:6]:
    print("  ", v.name, shape(v))
print("outputs:", len(m.graph.output))
for v in list(m.graph.output)[:3]:
    print("  ", v.name, shape(v))
where = []
acc = count(m.graph, Counter(), 0, where)
print("top-level nodes:", len(m.graph.node), "subgraphs:", where[:8])
for k, v in acc.most_common():
    print(f"{v:6}  {k}")
