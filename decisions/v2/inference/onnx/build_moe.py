"""Build a 28B BF16 package from the release shards and a pinned vision graph template."""

import argparse
import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import numpy_helper
from torch import nn
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeRMSNorm,
)

from build import CachedLayer, Checkpoint, Readout
from triton_export import export
from vision import SCHEMA_SHA


class Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, router):
        return torch.zeros_like(hidden)

    @staticmethod
    def symbolic(g, hidden, router):
        # Insert the two trained expert tensors after tracing. They stay in BF16.
        return g.op(
            "com.microsoft::MoE",
            hidden,
            router,
            activation_type_s="swiglu",
            swiglu_fusion_i=2,
            k_i=8,
            normalize_routing_weights_i=1,
            activation_alpha_f=1.0,
            activation_beta_f=0.0,
        ).setType(hidden.type())


class RoutedMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.gate = mlp.gate
        self.shared_expert = mlp.shared_expert
        self.shared_expert_gate = mlp.shared_expert_gate

    def forward(self, hidden):
        flat = hidden.reshape(-1, hidden.shape[-1])
        logits = torch.nn.functional.linear(flat, self.gate.weight)
        routed = Experts.apply(flat.bfloat16(), logits.bfloat16()).float()
        shared = self.shared_expert(flat) * self.shared_expert_gate(flat).sigmoid()
        return (routed + shared).reshape_as(hidden)


def decoder_layer(cp, config, i, bundle):
    prefix = f"backbone.layers.{i}."
    with torch.device("meta"):
        layer = Qwen3_5MoeDecoderLayer(config, i)
        layer.mlp = RoutedMLP(layer.mlp)
    state = {key: cp.get(prefix + key).float() for key in layer.state_dict()}
    layer.load_state_dict(state, assign=True, strict=True)
    h = torch.zeros(1, 3, config.hidden_size)
    trig = torch.ones(
        1, 3, int(config.head_dim * config.rope_parameters["partial_rotary_factor"])
    )
    axes = {"hidden": {1: "seq"}, "output": {1: "seq"}}
    if layer.block_type == "linear_attention":
        m = layer.linear_attn
        a = torch.zeros(1, m.conv_dim, m.conv_kernel_size - 1)
        b = torch.zeros(1, m.num_v_heads, m.head_k_dim, m.head_v_dim)
    else:
        a = b = torch.zeros(1, config.num_key_value_heads, 2, config.head_dim)
        axes.update(
            a={2: "past"},
            b={2: "past"},
            new_a={2: "total"},
            new_b={2: "total"},
            cos={1: "seq"},
            sin={1: "seq"},
            mask={2: "seq", 3: "total"},
        )
    path = bundle / f"layer-{i:02}.onnx"
    torch.onnx.export(
        CachedLayer(layer).eval(),
        (h, a, b, trig, trig, torch.zeros(1, 1, 3, 5)),
        str(path),
        input_names=["hidden", "a", "b", "cos", "sin", "mask"],
        output_names=["output", "new_a", "new_b"],
        dynamic_axes=axes,
        opset_version=20,
        dynamo=False,
    )
    model = onnx.load(path)
    (moe,) = (n for n in model.graph.node if n.op_type == "MoE")
    for key in ("gate_up_proj", "down_proj"):
        tensor = cp.get(prefix + "mlp.experts." + key)
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected expert precision for {key}")
        file = f"layer-{i:02}-{key}.bin"
        tensor.view(torch.uint16).numpy().tofile(bundle / file)
        t = T(
            name=key,
            data_type=T.BFLOAT16,
            dims=list(tensor.shape),
            data_location=T.EXTERNAL,
        )
        for field, value in (
            ("location", file),
            ("offset", "0"),
            ("length", str(tensor.numel() * 2)),
        ):
            t.external_data.add(key=field, value=value)
        model.graph.initializer.append(t)
    moe.input.extend(["gate_up_proj", "", "down_proj"])
    path.write_bytes(model.SerializeToString())


def vision(cp, template, bundle, config):
    # The qualified single-image template has a repeated encoder block and a fixed patch layout.
    digest = hashlib.sha256(template.read_bytes()).hexdigest()
    if digest != SCHEMA_SHA:
        raise ValueError("Unexpected vision graph template checksum")
    model = onnx.load(template, load_external_data=False)
    graph = model.graph
    if config["num_heads"] != 16 or config["num_position_embeddings"] != 2304:
        raise ValueError("Unexpected vision architecture")
    width = config["hidden_size"]
    head_dim = width // config["num_heads"]
    depth = config["depth"]
    if depth < 24 or config.get("deepstack_visual_indexes"):
        raise ValueError("Unsupported vision block layout")
    del graph.value_info[:]
    blocks = [n for n in graph.node if "/layers.23/" in n.name]
    if not blocks or not blocks[-1].name.endswith("/Add_MLP"):
        raise ValueError("Unexpected vision graph template")
    nodes = []
    for node in graph.node:
        if "/layers.merger/" in node.name:
            node.input[0] = node.input[0].replace("layers.23/", f"layers.{depth - 1}/")
        for attr in node.attribute:
            if attr.name == "rotary_embedding_dim":
                attr.i = head_dim
            elif node.op_type == "MultiHeadAttention" and attr.name == "scale":
                attr.f = head_dim**-0.5
        nodes.append(node)
        if node.name == blocks[-1].name:
            for layer in range(24, depth):
                for src in blocks:
                    clone = copy.deepcopy(src)

                    # Replace original tokens independently to avoid changing a freshly inserted index.
                    def translated(name, layer=layer):
                        return name.replace("layers.23", f"layers.{layer}").replace(
                            "layers.22/", f"layers.{layer - 1}/"
                        )

                    clone.name = translated(clone.name)
                    clone.input[:] = [translated(k) for k in clone.input]
                    clone.output[:] = [translated(k) for k in clone.output]
                    nodes.append(clone)
    del graph.node[:]
    graph.node.extend(nodes)
    tensors = list(graph.initializer)
    for layer in range(24, depth):
        for t in graph.initializer:
            if "model.layers.23." in t.name:
                clone = copy.deepcopy(t)
                clone.name = t.name.replace("layers.23.", f"layers.{layer}.")
                tensors.append(clone)
    del graph.initializer[:]
    used = set()
    with (bundle / "vision_encoder.onnx_data").open("xb") as data:
        for t in tensors:
            if t.external_data or t.name == "model.vision.inv_freq":
                name = t.name.removeprefix("model.").replace(
                    "embeddings.patch_embed.", "patch_embed.proj."
                )
                name = name.replace(
                    "layers.merger.merger_norm_layernorm.", "merger.norm."
                )
                name = name.replace("merger.linear1.", "merger.linear_fc1.").replace(
                    "merger.linear2.", "merger.linear_fc2."
                )
                name = (
                    name.replace("layers.", "blocks.")
                    .replace("_layernorm.", ".")
                    .replace(".MatMul.", ".")
                    .replace(".Add.", ".")
                )
                key = "visual." + name
                if t.name == "model.vision.inv_freq":
                    key = "visual.rotary_pos_emb.inv_freq"
                w = cp.get(key).float()
                if key == "visual.patch_embed.proj.weight":
                    w = w.flatten(1).T
                elif ".MatMul." in t.name:
                    w = w.T
                if t.name == "model.vision.inv_freq":
                    w = w.reshape(1, -1)
                arr = w.contiguous().numpy()
                t = T(
                    name=t.name,
                    data_type=T.FLOAT,
                    dims=list(arr.shape),
                    data_location=T.EXTERNAL,
                )
                for field, val in (
                    ("location", "vision_encoder.onnx_data"),
                    ("offset", str(data.tell())),
                    ("length", str(arr.nbytes)),
                ):
                    t.external_data.add(key=field, value=val)
                arr.tofile(data)
                used.add(key)
            elif t.data_type == T.INT64:
                arr = numpy_helper.to_array(t).copy()
                for old, new in ((1024, width), (4096, 4 * width), (64, head_dim)):
                    arr[arr == old] = new
                t = numpy_helper.from_array(arr, t.name)
            graph.initializer.append(t)
    required = {
        key
        for key in cp.index
        if key.startswith("visual.") and not key.endswith(".original_inv_freq")
    }
    if used != required:
        raise ValueError(f"Vision weights mismatch: {used ^ required}")
    (bundle / "vision_encoder.onnx").write_bytes(model.SerializeToString())


def build(checkpoint, template, output, bundle, moe_reduction="stable"):
    if output.exists():
        raise FileExistsError(output)
    cp = Checkpoint(checkpoint)
    cfg = json.loads((checkpoint / "config.json").read_text())["backbone_config"]
    c = Qwen3_5MoeTextConfig(**cfg["text_config"])
    if (c.num_experts, c.num_experts_per_tok, c.num_hidden_layers) != (256, 8, 32):
        raise ValueError("Expected the folded 28B checkpoint")
    bundle.mkdir()
    for key in ("config.json", "tokenizer.json", "preprocessor_config.json", "LICENSE"):
        shutil.copyfile(checkpoint / key, bundle / key)
    vision(cp, template, bundle, cfg["vision_config"])
    np.save(
        bundle / "embedding.npy",
        cp.get("backbone.embed_tokens.weight").view(torch.uint16).numpy(),
    )
    np.save(
        bundle / "frequencies.npy",
        cp.get("backbone.rotary_emb.inv_freq").float().numpy(),
    )
    with torch.inference_mode():
        for i in range(c.num_hidden_layers):
            decoder_layer(cp, c, i, bundle)
            print(f"Layer {i + 1}/{c.num_hidden_layers}", flush=True)
        norm = Qwen3_5MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        norm.weight.copy_(cp.get("backbone.norm.weight"))
        head = nn.Linear(c.hidden_size, 1)
        for name, value in head.named_parameters():
            value.copy_(cp.get("head." + name))
        readout = Readout(
            SimpleNamespace(backbone=SimpleNamespace(norm=norm), head=head)
        )
        torch.onnx.export(
            readout,
            (torch.zeros(1, 3, c.hidden_size),),
            str(bundle / "head.onnx"),
            input_names=["hidden"],
            output_names=["logit"],
            dynamic_axes={"hidden": {1: "seq"}},
            opset_version=20,
            dynamo=False,
        )
    (bundle / "bundle.json").write_text(
        json.dumps({"format": 1, "dtype": "bf16-experts", "layers": c.layer_types})
    )
    export(bundle, output, "bf16", moe_reduction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "vision_template", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--moe-reduction", choices=("stable", "fused"), default="stable",
                        help="Select an explicit top-8 sum or the fused ORT reduction.")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        build(args.checkpoint, args.vision_template, args.output, Path(tmp) / "source",
              args.moe_reduction)
