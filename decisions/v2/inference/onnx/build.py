"""Build a relocatable 1.8B CPU bundle from the folded HF release and its vision graph."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer, Qwen3_5RMSNorm, apply_rotary_pos_emb,
)


class Checkpoint:
    """Read the released shards without importing model repository code."""

    def __init__(self, path):
        self.root = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        for shard in set(self.index.values()):
            if Path(shard).is_absolute() or ".." in Path(shard).parts or not shard.endswith(".safetensors"):
                raise ValueError(f"Invalid checkpoint shard: {shard}")

    def get(self, name):
        with safe_open(self.root / self.index[name], framework="pt") as f:
            return f.get_tensor(name)


class Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, state, decay, beta):
        if not torch.onnx.is_in_onnx_export():
            raise RuntimeError("Export-only CPU operator")
        return torch.empty_like(v), torch.empty_like(state)

    @staticmethod
    def symbolic(g, q, k, v, state, decay, beta):
        out, next_state = g.op(
            "com.microsoft::LinearAttention",
            q,
            k,
            v,
            state,
            decay,
            beta,
            q_num_heads_i=state.type().sizes()[1],
            kv_num_heads_i=state.type().sizes()[1],
            update_rule_s="gated_delta",
            outputs=2,
        )
        return out.setType(v.type()), next_state.setType(state.type())


class CachedLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, past_a, past_b, cos, sin, mask):
        x = self.layer.input_layernorm(hidden)
        if self.layer.block_type == "linear_attention":
            m = self.layer.linear_attn
            conv = torch.cat((past_a, m.in_proj_qkv(x).transpose(1, 2)), dim=2)
            a = conv[:, :, -(m.conv_kernel_size - 1) :]
            mixed = F.silu(F.conv1d(conv, m.conv1d.weight, groups=m.conv_dim)).transpose(1, 2)
            q, k, v = mixed.split((m.key_dim, m.key_dim, m.value_dim), dim=-1)

            def normalize(t):
                t = t.reshape(1, -1, m.num_k_heads, m.head_k_dim)
                t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
                if m.num_v_heads != m.num_k_heads:
                    t = t.repeat_interleave(m.num_v_heads // m.num_k_heads, dim=2)
                return t.flatten(2)

            decay = -m.A_log.exp() * F.softplus(m.in_proj_a(x) + m.dt_bias)
            out, b = Delta.apply(
                normalize(q), normalize(k), v, past_b, decay, m.in_proj_b(x).sigmoid()
            )
            out = m.norm(out.reshape(-1, m.head_v_dim), m.in_proj_z(x).reshape(-1, m.head_v_dim))
            mixed = m.out_proj(out.reshape(1, -1, m.value_dim))
        else:
            m = self.layer.self_attn
            q, gate = (
                m.q_proj(x)
                .reshape(1, -1, m.config.num_attention_heads, m.head_dim * 2)
                .chunk(2, dim=-1)
            )
            q = m.q_norm(q).transpose(1, 2)
            k = m.k_norm(
                m.k_proj(x).reshape(1, -1, m.config.num_key_value_heads, m.head_dim)
            ).transpose(1, 2)
            v = m.v_proj(x).reshape(1, -1, m.config.num_key_value_heads, m.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            a, b = torch.cat((past_a, k), dim=2), torch.cat((past_b, v), dim=2)
            out = F.scaled_dot_product_attention(
                q,
                a.repeat_interleave(m.num_key_value_groups, 1),
                b.repeat_interleave(m.num_key_value_groups, 1),
                mask,
            )
            mixed = m.o_proj(
                out.transpose(1, 2).reshape_as(gate.flatten(2)) * gate.flatten(2).sigmoid()
            )
        x = hidden + mixed
        return x + self.layer.mlp(self.layer.post_attention_layernorm(x)), a, b


class Readout(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm, self.head = model.backbone.norm, model.head

    def forward(self, hidden):
        return self.head(self.norm(hidden[:, -1]))


def build(root, vision, target):
    if target.exists():
        raise FileExistsError(target)
    cp = Checkpoint(root)
    c = Qwen3_5TextConfig(**json.loads((root / "config.json").read_text())["backbone_config"]["text_config"])
    if (
        c.num_hidden_layers,
        c.hidden_size,
        c.linear_num_key_heads,
        c.linear_num_value_heads,
    ) != (16, 2048, 16, 16):
        raise ValueError("Expected the folded 1.8B checkpoint")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, torch.inference_mode():
        p = Path(tmp) / "bundle"
        p.mkdir()
        for name in (
            "config.json",
            "decision.json",
            "decision_template.jinja",
            "tokenizer.json",
            "LICENSE",
        ):
            shutil.copyfile(root / name, p / name)
        shutil.copyfile(root / "base/preprocessor_config.json", p / "preprocessor_config.json")
        for name in ("vision_encoder.onnx", "vision_encoder.onnx_data"):
            shutil.copyfile(vision / name, p / name)
        shutil.copyfile(Path(__file__).with_name("runner.py"), p / "runner.py")
        shutil.copyfile(Path(__file__).with_name("requirements.txt"), p / "requirements.txt")
        shutil.copyfile(Path(__file__).with_name("README.md"), p / "README.md")
        np.save(
            p / "embedding.npy",
            cp.get("backbone.embed_tokens.weight").view(torch.uint16).numpy(),
        )
        np.save(p / "frequencies.npy", cp.get("backbone.rotary_emb.inv_freq").float().numpy())
        h = torch.zeros(1, 3, c.hidden_size)
        cos = sin = torch.ones(1, 3, int(c.head_dim * c.rope_parameters["partial_rotary_factor"]))
        for i in range(c.num_hidden_layers):
            with torch.device("meta"):
                layer = Qwen3_5DecoderLayer(c, i)
            state = {k: cp.get(f"backbone.layers.{i}.{k}").float() for k in layer.state_dict()}
            layer.load_state_dict(state, strict=True, assign=True)
            dynamic = {"hidden": {1: "seq"}, "output": {1: "seq"}}
            mask = torch.zeros(1, 1, 3, 5)
            if layer.block_type == "linear_attention":
                a, b = torch.zeros(1, 6144, 3), torch.zeros(1, 16, 128, 128)
            else:
                a = b = torch.zeros(1, c.num_key_value_heads, 2, c.head_dim)
                dynamic.update(
                    {
                        "a": {2: "past"},
                        "b": {2: "past"},
                        "new_a": {2: "total"},
                        "new_b": {2: "total"},
                        "cos": {1: "seq"},
                        "sin": {1: "seq"},
                        "mask": {2: "seq", 3: "total"},
                    }
                )
            torch.onnx.export(
                CachedLayer(layer).eval(),
                (h, a, b, cos, sin, mask),
                str(p / f"layer-{i:02}.onnx"),
                input_names=["hidden", "a", "b", "cos", "sin", "mask"],
                output_names=["output", "new_a", "new_b"],
                dynamic_axes=dynamic,
                opset_version=20,
                dynamo=False,
            )
            print(f"Layer {i + 1}/16", flush=True)
            del layer, state
        norm = Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        norm.weight.copy_(cp.get("backbone.norm.weight"))
        head = nn.Linear(c.hidden_size, 1)
        for name, value in head.named_parameters():
            value.copy_(cp.get("head." + name))
        readout = Readout(SimpleNamespace(backbone=SimpleNamespace(norm=norm), head=head))
        torch.onnx.export(
            readout.eval(),
            (h,),
            str(p / "head.onnx"),
            input_names=["hidden"],
            output_names=["logit"],
            dynamic_axes={"hidden": {1: "seq"}},
            opset_version=20,
            dynamo=False,
        )
        (p / "bundle.json").write_text(
            json.dumps({"format": 1, "dtype": "fp32", "layers": c.layer_types}, indent=2)
        )
        os.rename(p, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "vision", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    torch.set_num_threads(4)
    build(a.checkpoint, a.vision, a.output)
