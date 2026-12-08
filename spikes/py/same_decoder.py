"""Run spikes/target/release/same on a decoder with a key/value cache, at a given new-token
count and past length, so the GPU result can be compared with the CPU's for the first step
(past 0) and for later steps separately.
same_decoder.py <onnxruntime.dll> <dml|cuda> <decoder.onnx> <seq> <past>"""
import os, subprocess, sys
import onnx

dll, ep, path, seq, past = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
m = onnx.load(path, load_external_data=False)
init = {i.name for i in m.graph.initializer}
sym = {"batch_size": 1, "sequence_length": seq, "past_sequence_length": past, "total_sequence_length": seq + past}
args = []
for v in m.graph.input:
    if v.name in init:
        continue
    dims = [d.dim_value if d.dim_param == "" else sym.get(d.dim_param, 1) for d in v.type.tensor_type.shape.dim]
    args += ["--in", f"{v.name}=" + ",".join(map(str, dims))]
r = subprocess.run([os.path.abspath("spikes/target/release/same.exe"), dll, path, ep, *args, "--iters", "2"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
out = (r.stdout + r.stderr).splitlines()
print(f"seq {seq} past {past}:", *[l[-260:] for l in out[-3:]], sep="\n  ")
