"""Bound GPU activations by streaming the packed request through one layer at a time."""

from optimize_gpu import CHUNK_SIZE, DEFAULT_BLOCK_SIZE, Builder, Decoder, T, info, shared_root_eligible


def parallel_eligible(g, steps, parents, widths, ends, total, share_long_root=True):
    """Bound unique projections and the actual padded batch, allowing cached roots."""
    nc = g.length("readout_steps")
    width = g.op("ReduceMax", g.op("Gather", widths, "readout_steps"), keepdims=0)
    if share_long_root:
        shared = shared_root_eligible(g, steps, parents, ends, total, nc)
        saves = g.op("Gather", "chunks", 3, axis=1)
        roots = g.cast(g.op("Equal", saves, 1), T.INT64)
        prefix = g.op("Gather", ends, g.op("ArgMax", roots, keepdims=0))
        width = g.op("Where", shared, g.op("Sub", width, prefix), width)
    bounded = g.op("And", g.op("LessOrEqual", total, 16384), g.op("LessOrEqual", nc, 64))
    return g.op("And", bounded, g.op("LessOrEqual", g.op("Mul", nc, width), 16384))


def block_plan(g, steps, starts, ends, block_size=DEFAULT_BLOCK_SIZE):
    """Combine adjacent chunks without crossing a restore, save or block boundary."""
    chunks_per_block = block_size // CHUNK_SIZE
    parent = g.op("Gather", "chunks", 2, axis=1)
    save = g.op("Gather", "chunks", 3, axis=1)
    following = g.op("Concat", g.op("Slice", parent, [1], [9223372036854775807]), [1], axis=0)
    boundary = g.op("Greater", g.op("Add", following, save), 0)
    position = g.op("Mod", g.op("Range", 0, steps, 1), chunks_per_block)
    periodic = g.op("Equal", position, chunks_per_block - 1)
    last = g.reshape(g.op("NonZero", g.op("Or", boundary, periodic)), [-1])
    first = g.op("Concat", [0], g.op("Add", g.op("Slice", last, [0], [-1]), 1), axis=0)
    return [g.op("Gather", data, indices) for data, indices in
            ((starts, first), (ends, last), (parent, first), (save, last))]


def select_pair(b, flag, left, right, types, shapes):
    branches = {}
    for key, pair in (("then_branch", left), ("else_branch", right)):
        branch = Builder(f"{b.scope}/select_{len(b.nodes)}/{key}", b.constants)
        outputs = [info(branch.op("Identity", value), dtype, shape)
                   for value, dtype, shape in zip(pair, types, shapes)]
        branches[key] = branch.graph([], outputs)
    return b.op("If", flag, count=2, **branches)


def stream_layer(g, src, dtype, config, layer, hidden, rotary, plan, empty, types, shapes):
    """Keep the live, root and question caches only for the current layer."""
    name = f"stream_{layer}"
    b = Builder(name, g.constants)
    step, condition, buffer = (name + suffix for suffix in ("_step", "_cond", "_buffer"))
    begin, end, parent, save = [b.op("Gather", column, step) for column in plan]
    rows = b.op("Range", begin, end, 1)
    banks = [[f"{name}_{bank}_{i}" for i in range(2)] for bank in ("live", "root", "question")]
    live, root, question = banks
    past = select_pair(b, b.op("Equal", parent, 1), root, live, types, shapes)
    past = select_pair(b, b.op("Equal", parent, 2), question, past, types, shapes)
    decoder = Decoder(b, src, dtype, config, None, None)
    decoder.prefix = f"layer{layer}//"
    block = b.op("Gather", hidden, rows)
    x = decoder.norm(block, "input_layernorm")
    if config["layer_types"][layer] == "linear_attention":
        paths = b.op("Unsqueeze", b.op("Range", 0, b.length(x), 1), [0])
        output, conv, state = decoder.recurrence(b, paths, *decoder.linear_inputs(x), *past)
        mixed = decoder.linear_output(x, output)
        updated = [conv, state]
    else:
        cos, sin = [b.op("Gather", table, rows) for table in rotary]
        q, k, v, gate = decoder.attention_inputs(x, cos, sin)
        values = [b.op("Unsqueeze", value, [0]) for value in (q, k, v)]
        output, key, value = b.op("Attention", *values, "", *past, count=3,
                                  q_num_heads=config["num_attention_heads"],
                                  kv_num_heads=config["num_key_value_heads"], is_causal=1)
        mixed = decoder.attention_output(b.op("Squeeze", output, [0]), gate)
        updated = [key, value]

    block = b.op("Add", block, mixed)
    block = b.op("Add", block, decoder.mlp(decoder.norm(block, "post_attention_layernorm")))
    result = b.op("ScatterND", buffer, b.col(rows), block)
    saved_root = select_pair(b, b.op("Equal", save, 1), updated, root, types, shapes)
    saved_question = select_pair(b, b.op("Equal", save, 2), updated, question, types, shapes)
    width = config["hidden_size"]
    inputs = [info(step, T.INT64, []), info(condition, T.BOOL, []), info(buffer, dtype, [None, width])]
    outputs = [info(b.op("Identity", condition), T.BOOL, []), info(result, dtype, [None, width])]
    for before, after in zip(banks, (updated, saved_root, saved_question)):
        inputs.extend(info(value, t, s) for value, t, s in zip(before, types, shapes))
        outputs.extend(info(value, t, s) for value, t, s in zip(after, types, shapes))
    return g.op("Loop", g.length(plan[0]), "true", hidden, *(empty * 3),
                body=b.graph(inputs, outputs), count=7)[0]


def stream_layers(g, src, dtype, config, steps, packed, starts, ends, block_size):
    if "num_experts" in config:
        raise ValueError("The low-memory profile requires the dense 1.8B checkpoint")
    plan = block_plan(g, steps, starts, ends, block_size)
    hidden = g.cast(g.op("Gather", "embeddings", packed), dtype)
    rotary = [g.cast(g.col(g.op("Gather", name, packed)), dtype) for name in ("cos_all", "sin_all")]
    conv = g.cast("empty_conv", dtype)
    kv = g.cast("empty_kv", dtype)
    kv_shape = [1, config["num_key_value_heads"], None, config["head_dim"]]
    heads = config["linear_num_value_heads"]
    key_dim, value_dim = config["linear_key_head_dim"], config["linear_value_head_dim"]
    channels = 2 * config["linear_num_key_heads"] * key_dim + heads * value_dim
    conv_shape = [1, channels, config["linear_conv_kernel_dim"] - 1]
    state_shape = [1, heads, key_dim, value_dim]
    for layer, kind in enumerate(config["layer_types"]):
        if kind == "linear_attention":
            cache = ([conv, "empty_recurrent"], [dtype, T.FLOAT], [conv_shape, state_shape])
        else:
            cache = ([kv, kv], [dtype, dtype], [kv_shape, kv_shape])
        hidden = stream_layer(g, src, dtype, config, layer, hidden, rotary, plan, *cache)
    last = g.op("Sub", g.op("Gather", ends, "readout_steps"), 1)
    decoder = Decoder(g, src, dtype, config, None, None)
    decoder.prefix = "head//"
    h = g.cast(decoder.norm(g.op("Gather", hidden, last), "norm"), T.FLOAT)
    head = decoder.orig["head//head/Gemm"]
    return g.reshape(g.op("Gemm", h, *head.input[1:], transB=1), [-1])
