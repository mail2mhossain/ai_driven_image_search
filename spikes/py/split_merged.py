"""Cut one branch out of a merged decoder (optimum's "decoder_model_merged": a top-level If
node on use_cache_branch) into a standalone model. DirectML runs the merged file's cached
branch wrongly; the same branch as its own file has no If node.

split_merged.py <merged.onnx> <out.onnx> <cache|first> [--inspect]

cache: the branch taken when use_cache_branch is true (steps after the first).
first: the branch taken when it is false (the first step)."""
import sys
import onnx
from onnx import helper

src, dst, which = sys.argv[1], sys.argv[2], sys.argv[3]
m = onnx.load(src)
g = m.graph
ifs = [n for n in g.node if n.op_type == "If"]
print("top-level nodes:", len(g.node), "If nodes:", len(ifs), "initializers:", len(g.initializer))
assert len(ifs) == 1, "expected exactly one If node"
node = ifs[0]
branches = {a.name: a.g for a in node.attribute}
branch = branches["then_branch" if which == "cache" else "else_branch"]
print("branch nodes:", len(branch.node), "branch initializers:", len(branch.initializer), "branch outputs:", len(branch.output))
if "--inspect" in sys.argv:
    sys.exit()

# Names the branch reads: every node input, recursively through nested subgraphs.
def reads(graph, acc):
    for n in graph.node:
        acc.update(i for i in n.input if i)
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                reads(a.g, acc)
    acc.update(o.name for o in graph.output)
    return acc

need = reads(branch, set())
others = [n for n in g.node if n is not node]
# Top-level nodes other than the If (usually none) are kept: the branch may read their outputs.
nodes = list(others) + list(branch.node)
need |= reads(helper.make_graph(others, "tmp", [], []), set()) if others else set()

inits = [i for i in g.initializer if i.name in need] + list(branch.initializer)
init_names = {i.name for i in inits}
inputs = [i for i in g.input if i.name in need and i.name not in init_names and i.name != node.input[0]]

# The branch's outputs take the names (and declared types) of the If node's outputs.
rename = {b.name: o for b, o in zip(branch.output, node.output)}
for n in nodes:
    for k, o in enumerate(n.output):
        if o in rename:
            n.output[k] = rename[o]
    for k, i in enumerate(n.input):
        if i in rename:
            n.input[k] = rename[i]
outputs = [o for o in g.output if o.name in set(node.output)]
# Outputs that are passed straight through from an input need an Identity node.
produced = {o for n in nodes for o in n.output}
for b, o in rename.items():
    if o not in produced:
        nodes.append(helper.make_node("Identity", [b], [o]))

out = helper.make_graph(nodes, g.name + "_" + which, inputs, outputs, inits)
model = helper.make_model(out, opset_imports=list(m.opset_import), ir_version=m.ir_version)
onnx.save(model, dst)
print("inputs:", len(inputs), "outputs:", len(outputs), "saved", dst)
