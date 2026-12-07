"""Repair the Florence-2 merged FP16 decoder. The FP16 conversion renamed what each If-branch
produces (graph_output_cast_N) but left the branch's declared outputs under the old names, so
ONNX Runtime rejects the file. Point the declared outputs at what the branch produces.
fix_merged.py <in.onnx> <out.onnx>"""
import sys, onnx
m = onnx.load(sys.argv[1])
for node in m.graph.node:
    if node.op_type != "If": continue
    for attr in node.attribute:
        g = attr.g
        made = {o for n in g.node for o in n.output}
        fixed = missing = 0
        for k, out in enumerate(g.output):
            want = node.output[k]
            if want in made:
                out.name = want
                out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
                fixed += 1
            else:
                missing += 1; print("  not produced in", attr.name, ":", want, "for", out.name)
        print(attr.name, "fixed", fixed, "missing", missing)
onnx.save(m, sys.argv[2])
