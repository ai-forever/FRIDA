"""Materialize the Qwen3.5 vision graph with every parameter from the FRIDA release."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
from safetensors import safe_open


SCHEMA_SHA = "4cc538a51fe4eb3484c7dd998c7ce973a138f3a7a70901c3b183a6788240f4f3"


def release_name(name):
    name = name.removeprefix("model.")
    name = name.replace("embeddings.patch_embed.", "patch_embed.proj.")
    name = name.replace("layers.merger.merger_norm_layernorm.", "merger.norm.")
    name = name.replace("merger.linear1.", "merger.linear_fc1.")
    name = name.replace("merger.linear2.", "merger.linear_fc2.")
    name = name.replace("layers.", "blocks.").replace("_layernorm.", ".")
    return "visual." + name.replace(".MatMul.", ".").replace(".Add.", ".")


def build(checkpoint, schema, out):
    if hashlib.sha256(schema.read_bytes()).hexdigest() != SCHEMA_SHA:
        raise ValueError("Unexpected reference graph revision")
    model = onnx.load(schema, load_external_data=False)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    out.mkdir(parents=True, exist_ok=False)
    used = set()
    with ExitStack() as stack, (out / "vision_encoder.onnx_data").open("xb") as data:
        paths = {path for name, path in index.items() if name.startswith("visual.")}
        shards = {s: stack.enter_context(safe_open(checkpoint / s, framework="pt")) for s in paths}
        for t in model.graph.initializer:
            if not t.external_data:
                if t.name == "model.vision.inv_freq":
                    for key in ("visual.rotary_pos_emb.inv_freq", "visual.rotary_pos_emb.original_inv_freq"):
                        freq = shards[index[key]].get_tensor(key).float().numpy()
                        np.testing.assert_array_equal(freq.ravel(), onnx.numpy_helper.to_array(t).ravel())
                        used.add(key)
                continue
            key = release_name(t.name)
            shard = index[key]
            weight = shards[shard].get_tensor(key).float()
            if key == "visual.patch_embed.proj.weight":
                weight = weight.flatten(1).T
            elif ".MatMul." in t.name:
                weight = weight.T
            ext = {v.key: v.value for v in t.external_data}
            if (ext["location"] != "vision_encoder.onnx_data" or int(ext["offset"]) != data.tell()
                    or list(weight.shape) != list(t.dims) or weight.numel() * 4 != int(ext["length"])
                    or t.data_type != onnx.TensorProto.FLOAT):
                raise ValueError(f"Unexpected graph layout for {key}")
            data.write(weight.contiguous().numpy().tobytes())
            used.add(key)
    if used != {k for k in index if k.startswith("visual.")}:
        raise ValueError("Incomplete vision weight mapping")
    onnx.save_model(model, out / "vision_encoder.onnx")
    print(f"Mapped {len(used)} tensors and buffers; {data.name}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "schema", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
