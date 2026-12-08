"""Split a decoder into two graph files at a layer boundary, so that a small last part can be
closed and loaded again without touching the rest.

split_decoder.py <in.onnx> <first_out.onnx> <last_out.onnx> <K>

first: layers 0 .. K-1. Inputs as the original (those it needs); outputs "hidden_states"
       (the residual stream after layer K-1) and present.0 .. present.K-1.
last:  layers K .. end, the final norm and the output head. Inputs "hidden_states", the
       original inputs it still needs (attention_mask, num_logits_to_keep, inputs_embeds for
       its length only) and past_key_values.K ..; outputs logits and present.K ..

Meant for a decoder made by rewrite_gqa.py --static (and residual_f32.py for q4f16), where
the residual stream is float32. Weights are not loaded or copied: both outputs must be saved
beside the input's external weight files."""
import re
import sys
import onnx
from onnx import TensorProto, helper

src, first_out, last_out, K = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
m = onnx.load(src, load_external_data=False)
g = m.graph
CUT = f"/model/layers.{K - 1}/Add_2/output_0"
HID = "hidden_states"
prod = {o: n for n in g.node for o in n.output}
init = {i.name: i for i in g.initializer}
g_in = {i.name: i for i in g.input}
g_out = {o.name: o for o in g.output}
assert CUT in prod, f"no tensor {CUT}"
width = next(d.dim_value for d in g_in["inputs_embeds"].type.tensor_type.shape.dim if d.dim_value)
hid_info = helper.make_tensor_value_info(HID, TensorProto.FLOAT, ["batch_size", "sequence_length", width])


def layer(name):
    return int(re.match(r"\w+\.(\d+)\.", name).group(1))


def part(outputs, stop, path, extra_out=None, extra_in=None):
    """The nodes needed for `outputs`, walking back and not going past the tensor `stop`."""
    need, seen, stack = set(), set(), list(outputs)
    while stack:
        t = stack.pop()
        if t in seen or t == stop or t == "":
            continue
        seen.add(t)
        if t in prod:
            n = prod[t]
            if id(n) not in need:
                need.add(id(n))
                stack.extend(n.input)
    nodes = [n for n in g.node if id(n) in need]
    used = {x for n in nodes for x in n.input}
    new = onnx.ModelProto()
    new.CopyFrom(m)
    ng = new.graph
    del ng.node[:], ng.initializer[:], ng.input[:], ng.output[:], ng.value_info[:]
    ng.node.extend(nodes)
    ng.initializer.extend(i for i in g.initializer if i.name in used)
    ng.input.extend(i for i in g.input if i.name in used and i.name not in init)
    ng.output.extend(g_out[o] for o in outputs if o in g_out)
    if extra_in is not None:  # the last part reads the stream under its new name
        ng.input.insert(0, extra_in)
        for n in ng.node:
            for i, x in enumerate(n.input):
                if x == stop:
                    n.input[i] = HID
    if extra_out is not None:  # the first part gives the stream out under its new name
        ng.node.append(helper.make_node("Identity", [CUT], [HID], name="/split/hidden_states"))
        ng.output.insert(0, extra_out)
    onnx.save(new, path)
    print(f"{path}: {len(ng.node)} nodes, {len(ng.input)} inputs, {len(ng.output)} outputs, "
          f"weights {sum(int(e.value) for i in ng.initializer for e in i.external_data if e.key == 'length') / 1e9:.2f} GB")


presents = [o.name for o in g.output if o.name.startswith("present.")]
part([CUT] + [p for p in presents if layer(p) < K], None, first_out, extra_out=hid_info)
part(["logits"] + [p for p in presents if layer(p) >= K], CUT, last_out, extra_in=hid_info)
