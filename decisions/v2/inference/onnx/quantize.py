"""V1-style per-token U8 activations and per-output-channel S8 weights for the 1.8B CPU bundle."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def quantize_layer(src, dest, keep_down):
    model = onnx.load(src)
    graph = model.graph
    initial = {t.name: t for t in graph.initializer}
    quantized, nodes, params = set(), [], []

    def constant(name, value):
        params.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    axis = constant("q_axis", np.array([-1], dtype=np.int64))
    denominator = constant("q_divisor", np.float32(127))
    floor = constant("q_floor", np.float32(1e-8))
    shift = constant("q_shift", np.float32(128))
    zero = constant("q_zero", np.uint8(128))
    for node in graph.node:
        w = initial.get(node.input[1]) if node.op_type == "MatMul" else None
        if w is None or min(w.dims) < 64 or (keep_down and "/down_proj/" in node.name):
            nodes.append(node)
            continue
        prefix = f"q{len(quantized)}_"
        weight = numpy_helper.to_array(w)
        scale = np.maximum(np.abs(weight).max(axis=0), np.float32(1e-8)) / np.float32(127)
        wq = constant(prefix + "weights", np.rint(weight / scale).clip(-127, 127).astype(np.int8))
        ws = constant(prefix + "wscale", scale)

        def op(name, suffix, *inputs, prefix=prefix, **attributes):
            output = prefix + suffix
            nodes.append(helper.make_node(name, list(inputs), [output], **attributes))
            return output

        x = node.input[0]
        amax = op("ReduceMax", "amax", op("Abs", "abs", x), axis, keepdims=1)
        xs = op("Max", "xscale", op("Div", "scale", amax, denominator), floor)
        rounded = op("Round", "rounded", op("Div", "scaled", x, xs))
        xq = op("Cast", "xq", op("Add", "shifted", rounded, shift), to=TensorProto.UINT8)
        out = op("MatMulInteger", "int", xq, wq, zero)
        scaled = op("Mul", "rescaled", op("Cast", "float", out, to=TensorProto.FLOAT), xs)
        nodes.append(helper.make_node("Mul", [scaled, ws], list(node.output)))
        quantized.add(w.name)
    retained = {i for n in nodes for i in n.input}
    del graph.node[:]
    graph.node.extend(nodes)
    weights = [w for w in graph.initializer if w.name not in quantized or w.name in retained]
    del graph.initializer[:]
    graph.initializer.extend(weights + params)
    onnx.save(model, dest)
    return len(quantized)


def build(source, target, keep_down):
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "bundle"
        out.mkdir()
        count = 0
        for src in sorted(source.iterdir()):
            if not src.is_file():
                continue
            if src.name.startswith("layer-") and src.suffix == ".onnx":
                count += quantize_layer(src, out / src.name, keep_down)
            elif src.name != "bundle.json":
                shutil.copyfile(src, out / src.name)
        metadata = json.loads((source / "bundle.json").read_text())
        metadata.update(dtype="int8_mixed", down_proj_fp32=keep_down, quantized_matmuls=count)
        (out / "bundle.json").write_text(json.dumps(metadata, indent=2))
        os.rename(out, target)
        print(f"Quantized {count} MatMuls", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--keep-down", action="store_true")
    args = p.parse_args()
    build(args.source, args.target, args.keep_down)
