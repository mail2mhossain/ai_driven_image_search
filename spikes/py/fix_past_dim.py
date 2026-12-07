"""Florence-2's decoder_with_past_model*.onnx declares inputs_embeds as [batch, 16, 768]; the
16 is an export artefact (decoding feeds one token per step). Make that dimension symbolic.
fix_past_dim.py <in.onnx> <out.onnx>"""
import sys
import onnx

m = onnx.load(sys.argv[1])
for i in m.graph.input:
    if i.name == "inputs_embeds":
        d = i.type.tensor_type.shape.dim[1]
        print("was", d.dim_value or d.dim_param)
        d.ClearField("dim_value")
        d.dim_param = "decoder_sequence_length"
# Shapes inferred from the fixed 16 are stale; drop them so the runtime infers its own.
del m.graph.value_info[:]
onnx.save(m, sys.argv[2])
print("saved", sys.argv[2])
