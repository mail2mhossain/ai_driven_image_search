"""Keep the residual stream of a float16 decoder in float32.

residual_f32.py <in.onnx> <out.onnx>

In the q4f16 Gemma 3 decoder the running sum that passes from layer to layer (the residual
stream) is float16. Its values climb past 65504, the largest float16 number, in the later
layers, so on DirectML it overflows and the output is all NaN. (On the CPU, ONNX Runtime has
no float16 kernels for these operators and quietly runs them in float32, which is why the
same file works there.)

Each layer already casts the stream to float32 for its layer norm and casts the result back.
This script makes the two additions of every layer take the float32 values from before those
casts, so the stream itself stays float32 while the weights, the attention and the MLP stay
float16. The output must be saved beside the input's external weight files."""
import sys
import re
import onnx
from onnx import TensorProto, helper

m = onnx.load(sys.argv[1], load_external_data=False)
g = m.graph
prod = {o: n for n in g.node for o in n.output}
graph_in = {i.name: i.type.tensor_type.elem_type for i in g.input}


def to(n):
    return next(helper.get_attribute_value(a) for a in n.attribute if a.name == "to")


stream, count = set(), 0
for n in g.node:
    if n.op_type != "Add" or not re.fullmatch(r"/model/layers\.\d+/Add_[12]", n.name):
        continue
    for i, x in enumerate(n.input):
        if x in stream:
            continue  # the previous addition, already float32
        p = prod[x]
        assert p.op_type == "Cast" and to(p) == TensorProto.FLOAT16, (n.name, x, p.op_type)
        src = p.input[0]
        assert src in graph_in and graph_in[src] == TensorProto.FLOAT or prod[src].op_type == "SimplifiedLayerNormalization", (n.name, src)
        n.input[i] = src
    stream.add(n.output[0])
    count += 1

# Everything that reads the stream must be a cast to float32 (now a no-op) or the next addition.
for n in g.node:
    if any(x in stream for x in n.input):
        assert n.output[0] in stream or (n.op_type == "Cast" and to(n) == TensorProto.FLOAT), (n.op_type, n.name)

del g.value_info[:]  # the recorded types of the stream are no longer true
onnx.save(m, sys.argv[2])
print(f"{count} additions moved to float32; saved {sys.argv[2]}")
