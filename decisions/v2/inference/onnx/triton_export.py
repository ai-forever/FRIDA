"""Compose a standalone bundle into a single ONNX model and Triton repository."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import compose, external_data_helper, helper, numpy_helper

from optimize_gpu import DEFAULT_BLOCK_SIZE, resolve_block_size

INPUTS = [
    ("input_ids", T.INT64, ["tokens"]),
    ("position_ids", T.INT64, ["tokens", 3]),
    ("chunks", T.INT64, ["steps", 4]),
    ("readout_steps", T.INT64, ["candidates"]),
    ("image_layout", T.INT64, ["images", 5]),
    ("pixel_values", T.FLOAT, ["patches", 1536]),
]
OUTPUT = ("candidate_logits", T.FLOAT, ["candidates"])


def info(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


class Graph:
    def __init__(self):
        self.nodes = []

    def op(self, kind, inputs, output, **attrs):
        outputs = [output] if isinstance(output, str) else output
        self.nodes.append(helper.make_node(kind, inputs, outputs, **attrs))
        return output

    def make(self, name, inputs, outputs):
        return helper.make_graph(self.nodes, name, inputs, outputs)


class Weights:
    def __init__(self, stream, precision=None):
        self.stream = stream
        self.tensors = []
        self.precision = precision

    def add(self, tensor):
        if len(tensor.raw_data) >= 4096:
            offset = self.stream.tell()
            padding = -offset % 64
            self.stream.write(bytes(padding))
            self.stream.write(tensor.raw_data)
            external_data_helper.set_external_data(
                tensor,
                "model.onnx_data",
                offset=offset + padding,
                length=len(tensor.raw_data),
            )
            tensor.ClearField("raw_data")
        self.tensors.append(tensor)
        return tensor.name

    def array(self, name, values, dtype=np.int64):
        return self.add(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))

    def inline(self, graph, file, prefix, feeds):
        model = onnx.load(file)
        source = model.graph
        if set(feeds) != {item.name for item in source.input}:
            raise ValueError(f"Unexpected inputs in {file}")
        compose.add_prefix_graph(source, prefix, inplace=True)
        if self.precision:
            convert_projections(source, self.precision)
        for tensor in source.initializer:
            self.add(tensor)
        for name, value in feeds.items():
            graph.op("Identity", [value], prefix + name)
        graph.nodes.extend(source.node)
        return [v.name for v in source.output]


def convert_projections(graph, precision):
    """Convert learned projections and pack expert weights before composing the GPU decoder."""
    import ml_dtypes

    for node in graph.node:
        if node.op_type == "MoE" and node.domain == "com.microsoft":
            layout = next(a for a in node.attribute if a.name == "swiglu_fusion")
            if layout.i == 2:
                # ORT 1.31.1's H100 GEMM tactics disagree on the order of
                # contiguous SwiGLU halves. Both consume alternating gate/up rows.
                tensor = next(t for t in graph.initializer if t.name == node.input[2])
                if tensor.data_type != T.BFLOAT16 or len(tensor.dims) != 3:
                    raise ValueError("Expected three-dimensional BF16 gate/up weights")
                raw = np.frombuffer(tensor.raw_data, dtype="<u2").reshape(tensor.dims)
                gate, up = np.split(raw, 2, axis=1)
                tensor.raw_data = np.stack((gate, up), axis=2).tobytes()
                layout.i = 1
    dtype, onnx_type = {
        "bf16": (ml_dtypes.bfloat16, T.BFLOAT16),
        "fp16": (np.float16, T.FLOAT16),
    }[precision]
    weights = {
        t.name: t
        for t in graph.initializer
        if t.data_type == T.FLOAT and len(t.dims) == 2 and min(t.dims) > 1
    }
    projections = {
        n.input[1]
        for n in graph.node
        if n.op_type == "MatMul" and n.input[1] in weights
    }
    casts = {}
    nodes = []
    for node in graph.node:
        if not projections.intersection(node.input):
            nodes.append(node)
            continue
        if node.op_type != "MatMul" or node.input[1] not in projections:
            raise ValueError(f"Projection has another consumer: {node.name}")
        source, _weight = node.input
        if source not in casts:
            casts[source] = source + "/" + precision
            nodes.append(
                helper.make_node("Cast", [source], [casts[source]], to=onnx_type)
            )
        (dest,) = node.output
        node.input[0] = casts[source]
        node.output[0] = dest + "/" + precision
        nodes.extend(
            (node, helper.make_node("Cast", [node.output[0]], [dest], to=T.FLOAT))
        )
    for name in projections:
        tensor = weights[name]
        tensor.raw_data = numpy_helper.to_array(tensor).astype(dtype).tobytes()
        tensor.data_type = onnx_type
    del graph.node[:]
    graph.node.extend(nodes)


def axis_length(graph, tensor, axis, name):
    shape = graph.op("Shape", [tensor], name + "_shape")
    return graph.op("Gather", [shape, axis], name, axis=0)


def vision(root, w, bundle):
    count = axis_length(root, "image_layout", "zero", "image_count")
    text = root.op(
        "Gather", ["embedding_table", "input_ids"], "bf16_embeddings", axis=0
    )
    root.op("Cast", [text], "text_embeddings", to=T.FLOAT)
    body = Graph()
    row = body.op("Gather", ["image_layout", "image_index"], "image_row", axis=0)
    grid = body.op("Slice", [row, "v2", "v5"], "grid")
    grid_thw = body.op("Unsqueeze", [grid, "v0"], "grid_thw")
    size = body.op("ReduceProd", [grid], "patch_count", keepdims=0)
    start = body.op("Gather", [row, "zero"], "patch_begin", axis=0)
    stop = body.op("Add", [start, size], "patch_end")
    for scalar in (start, stop):
        body.op("Unsqueeze", [scalar, "v0"], scalar + "_vec")
    pixels = body.op(
        "Slice", ["pixel_values", start + "_vec", stop + "_vec"], "image_pixels"
    )
    (features,) = w.inline(
        body,
        bundle / "vision_encoder.onnx",
        "vision/",
        {
            "pixel_values": pixels,
            "image_grid_thw": grid_thw,
        },
    )
    first = body.op("Gather", [row, "one"], "image_first", axis=0)
    length = axis_length(body, features, "zero", "feature_count")
    last = body.op("Add", [first, length], "image_end")
    indices = body.op("Range", [first, last, "one"], "feature_indices")
    indices = body.op("Unsqueeze", [indices, "v1"], "feature_indices_nd")
    body.op("ScatterND", ["prior_embeddings", indices, features], "updated_embeddings")
    body.op("Identity", ["image_cond"], "image_continue")
    emb_shape = ["tokens", 2048]
    subgraph = body.make(
        "encode_one_image",
        [
            info("image_index", T.INT64, []),
            info("image_cond", T.BOOL, []),
            info("prior_embeddings", T.FLOAT, emb_shape),
        ],
        [
            info("image_continue", T.BOOL, []),
            info("updated_embeddings", T.FLOAT, emb_shape),
        ],
    )
    return root.op(
        "Loop", [count, "true", "text_embeddings"], "embeddings", body=subgraph
    )


def select_cache(graph, condition, tag, left, right, shapes):
    branches = {}
    for name, values in (("then_branch", left), ("else_branch", right)):
        branch = Graph()
        outputs = []
        for i, (value, shape) in enumerate(zip(values, shapes)):
            out = branch.op("Identity", [value], f"{tag}_{name}_{i}")
            outputs.append(info(out, T.FLOAT, shape))
        branches[name] = branch.make(tag + "_" + name, [], outputs)
    return graph.op(
        "If", [condition], [f"{tag}_{i}" for i in range(len(shapes))], **branches
    )


def decoder(root, w, bundle, kinds, config):
    # Loop state contains the last chunk and checkpoints for the root and question.
    # Each full-attention cache can have a different past length across iterations.
    shapes, empty = [], []
    key_width = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    heads = config["linear_num_value_heads"]
    conv = [
        1,
        2 * key_width + heads * config["linear_value_head_dim"],
        config["linear_conv_kernel_dim"] - 1,
    ]
    recurrent = [
        1,
        heads,
        config["linear_key_head_dim"],
        config["linear_value_head_dim"],
    ]
    kv = [1, config["num_key_value_heads"], None, config["head_dim"]]
    for kind in kinds:
        if kind == "linear_attention":
            shapes.extend([conv, recurrent])
            empty.extend(["empty_conv", "empty_recurrent"])
        elif kind == "full_attention":
            shapes.extend([kv] * 2)
            empty.extend(["empty_kv"] * 2)
        else:
            raise ValueError(kind)
    for name, shape in (
        ("empty_conv", conv),
        ("empty_recurrent", recurrent),
        ("empty_kv", (1, kv[1], 0, kv[3])),
    ):
        w.array(name, np.zeros(shape, np.float32), np.float32)
    banks = [
        [f"{bank}_{i}" for i in range(len(shapes))]
        for bank in ("last", "root", "question")
    ]
    body = Graph()
    row = body.op("Gather", ["chunks", "step"], "chunk", axis=0)
    for col, name in (
        ("zero", "begin"),
        ("one", "end"),
        ("two", "parent"),
        ("three", "save"),
    ):
        body.op("Gather", [row, col], name, axis=0)
    for name in ("begin", "end"):
        body.op("Unsqueeze", [name, "v0"], name + "_vec")
    for flag, src, value in (
        ("use_root", "parent", "one"),
        ("use_question", "parent", "two"),
        ("save_root", "save", "one"),
        ("save_question", "save", "two"),
    ):
        body.op("Equal", [src, value], flag)
    cache = select_cache(body, "use_root", "root_or_last", banks[1], banks[0], shapes)
    cache = select_cache(body, "use_question", "selected", banks[2], cache, shapes)
    state = body.op("Slice", ["embeddings", "begin_vec", "end_vec"], "chunk_embeddings")
    hidden = body.op("Unsqueeze", [state, "v0"], "hidden")
    for trig in ("cos", "sin"):
        sliced = body.op(
            "Slice", [trig + "_all", "begin_vec", "end_vec"], trig + "_chunk"
        )
        body.op("Unsqueeze", [sliced, "v0"], trig)
    past = axis_length(body, cache[2 * kinds.index("full_attention")], "two", "past")
    length = body.op("Sub", ["end", "begin"], "length")
    total = body.op("Add", [past, length], "total_length")
    keys = body.op("Range", ["zero", total, "one"], "key_positions")
    queries = body.op("Range", [past, total, "one"], "query_positions")
    queries = body.op("Unsqueeze", [queries, "v1"], "query_column")
    future = body.op("Greater", [keys, queries], "future")
    mask = body.op("Where", [future, "neg_inf", "zero_float"], "mask_matrix")
    body.op("Unsqueeze", [mask, "v01"], "mask")
    updated = []
    for i, kind in enumerate(kinds):
        feeds = {"hidden": hidden, "a": cache[2 * i], "b": cache[2 * i + 1]}
        if kind == "full_attention":
            feeds.update(cos="cos", sin="sin", mask="mask")
        hidden, a, b = w.inline(
            body, bundle / f"layer-{i:02}.onnx", f"layer{i}/", feeds
        )
        updated.extend([a, b])
    (logit,) = w.inline(body, bundle / "head.onnx", "head/", {"hidden": hidden})
    body.op("Squeeze", [logit, "v01"], "step_logit")
    roots = select_cache(body, "save_root", "root_next", updated, banks[1], shapes)
    questions = select_cache(
        body, "save_question", "question_next", updated, banks[2], shapes
    )
    body.op("Identity", ["cond"], "next_cond")

    def values(groups):
        return [info(n, T.FLOAT, s) for group in groups for n, s in zip(group, shapes)]

    subgraph = body.make(
        "decode_one_chunk",
        [info("step", T.INT64, []), info("cond", T.BOOL, [])] + values(banks),
        [info("next_cond", T.BOOL, [])]
        + values([updated, roots, questions])
        + [info("step_logit", T.FLOAT, [])],
    )
    count = axis_length(root, "chunks", "zero", "step_count")
    root.op(
        "Loop",
        [count, "true"] + empty * 3,
        [f"final_cache_{i}" for i in range(3 * len(shapes))] + ["step_logits"],
        body=subgraph,
    )
    root.op("Gather", ["step_logits", "readout_steps"], "candidate_logits", axis=0)


def build(bundle, directory, precision=None, moe_reduction="stable", *, low_memory=False, block_size=None):
    block_size = resolve_block_size(low_memory, block_size)
    metadata = json.loads((bundle / "bundle.json").read_text())
    config = json.loads((bundle / "config.json").read_text())["backbone_config"][
        "text_config"
    ]
    if metadata["format"] != 1 or metadata["layers"] != config["layer_types"]:
        raise ValueError("Decoder layers do not match the checkpoint")
    if low_memory and (precision != "bf16" or metadata["dtype"] != "fp32"):
        raise ValueError("--low-memory requires the 1.8B FP32 source bundle and --precision bf16")
    if metadata["dtype"] == "bf16-experts" and precision != "bf16":
        raise ValueError("The MoE bundle requires BF16 projections")
    if moe_reduction not in ("stable", "fused"):
        raise ValueError(f"Unknown MoE reduction {moe_reduction!r}")
    if precision and metadata["dtype"] not in ("fp32", "bf16-experts"):
        raise ValueError("GPU projection conversion requires the FP32 source bundle")
    with (directory / "model.onnx_data").open("xb") as file:
        w = Weights(file, precision)
        for i, name in enumerate(("zero", "one", "two", "three")):
            w.array(name, i)
        for i in (0, 1, 2, 5):
            w.array(f"v{i}", [i])
        w.array("v01", [0, 1])
        w.array("true", True, np.bool_)
        w.array("neg_inf", -np.inf, np.float32)
        w.array("zero_float", 0, np.float32)
        table = numpy_helper.from_array(
            np.load(bundle / "embedding.npy", mmap_mode="r"), "embedding_table"
        )
        table.data_type = T.BFLOAT16  # the bundle stores raw BF16 bits as uint16
        w.add(table)
        root = Graph()
        vision(root, w, bundle)
        freq = np.load(bundle / "frequencies.npy").astype(np.float64)
        axes = np.zeros(len(freq), np.int64)
        axes[1:33:3], axes[2:30:3] = 1, 2
        w.array("mrope_axes", axes)
        # Use the same FP32 trigonometric values as the standalone renderer.
        # Small libm differences can cross activation rounding thresholds in INT8.
        w.array("rotary_width", len(freq))
        w.array("rotary_columns", np.arange(len(freq)))
        angles = (np.arange(32768)[:, None] * freq[None, :]).astype(np.float32)
        root.op("Gather", ["position_ids", "mrope_axes"], "coordinates", axis=1)
        root.op("Mul", ["coordinates", "rotary_width"], "rotary_rows")
        root.op("Add", ["rotary_rows", "rotary_columns"], "rotary_indices")
        for trig, function in (("cos", np.cos), ("sin", np.sin)):
            w.array(trig + "_table", function(angles).flatten(), np.float32)
            half = root.op(
                "Gather", [trig + "_table", "rotary_indices"], trig + "_half", axis=0
            )
            root.op("Concat", [half, half], trig + "_all", axis=1)
        decoder(root, w, bundle, metadata["layers"], config)
        graph = root.make(
            "frida_decisions_v2", [info(*v) for v in INPUTS], [info(*OUTPUT)]
        )
        graph.initializer.extend(w.tensors)
        model = helper.make_model(
            graph,
            ir_version=10,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        if precision:
            from optimize_gpu import rewrite

            model = rewrite(model, config, low_memory=low_memory, block_size=block_size)
            if metadata["dtype"] == "bf16-experts" and moe_reduction == "stable":
                from moe_reduction import stabilize_expert_sum

                stabilize_expert_sum(model)
        path = directory / "model.onnx"
        path.write_bytes(model.SerializeToString())
    onnx.checker.check_model(str(path))


def config(gpu=False, *, low_memory=False):
    types = {T.INT64: "TYPE_INT64", T.FLOAT: "TYPE_FP32"}

    def field(name, dtype, dims):
        dims = [d if isinstance(d, int) else -1 for d in dims]
        return f'  {{ name: "{name}" data_type: {types[dtype]} dims: {dims} }}'

    return (
        'name: "frida_decisions_v2"\nbackend: "onnxruntime"\nmax_batch_size: 0\n'
        + "input [\n"
        + ",\n".join(field(*v) for v in INPUTS)
        + "\n]\n"
        + "output [\n"
        + field(*OUTPUT)
        + "\n]\n"
        + (
            "instance_group [{ kind: KIND_GPU count: 1 }]\n"
            if gpu
            else "instance_group [{ kind: KIND_CPU count: 1 }]\n"
        )
        + (
            'parameters { key: "arena_extend_strategy" value { string_value: "1" } }\n'
            if gpu
            else ""
        )
        + 'parameters { key: "intra_op_thread_count" value { string_value: "4" } }\n'
        + (
            'parameters { key: "memory.enable_memory_arena_shrinkage" value { string_value: "gpu:0" } }\n'
            'parameters { key: "gpu_mem_limit" value { string_value: "8053063680" } }\n'
            'parameters { key: "enable_mem_pattern" value { string_value: "0" } }\n'
            if low_memory
            else ""
        )
    )


def export(bundle, target, precision=None, moe_reduction="stable", *, low_memory=False, block_size=None):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        result = Path(tmp) / "package"
        model = result / "models/frida_decisions_v2"
        version = model / "1"
        version.mkdir(parents=True)
        build(bundle, version, precision, moe_reduction, low_memory=low_memory, block_size=block_size)
        (model / "config.pbtxt").write_text(config(gpu=bool(precision), low_memory=low_memory))
        assets = result / "client"
        assets.mkdir()
        for name in ("config.json", "preprocessor_config.json", "tokenizer.json"):
            shutil.copyfile(bundle / name, assets / name)
        for name in ("runner.py", "triton_client.py"):
            shutil.copyfile(Path(__file__).with_name(name), assets / name)
        if low_memory:
            shutil.copyfile(Path(__file__).with_name("smoke_32k.py"), assets / "smoke_32k.py")
        shutil.copyfile(Path(__file__).with_name("TRITON.md"), result / "README.md")
        if low_memory:
            with (result / "README.md").open("a", encoding="utf-8") as readme:
                readme.write(f"\nThis package uses a streamed block size of {block_size or DEFAULT_BLOCK_SIZE} tokens.\n")
        shutil.copyfile(bundle / "LICENSE", result / "LICENSE")
        os.rename(result, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16"),
        help="GPU projection precision. By default preserve the CPU bundle.",
    )
    parser.add_argument("--moe-reduction", choices=("stable", "fused"), default="stable",
                        help="28B only. Select an explicit top-8 sum or the fused ORT reduction.")
    parser.add_argument("--low-memory", action="store_true",
                        help="Stream dense 1.8B BF16 blocks and release idle CUDA arena allocations.")
    parser.add_argument("--block-size", type=int, metavar="TOKENS",
                        help=f"Streamed block limit with --low-memory (multiple of 256, default {DEFAULT_BLOCK_SIZE}).")
    args = parser.parse_args()
    try:
        size = resolve_block_size(args.low_memory, args.block_size)
    except ValueError as exc:
        parser.error(str(exc))
    export(args.bundle, args.output, args.precision, args.moe_reduction,
           low_memory=args.low_memory, block_size=size)
