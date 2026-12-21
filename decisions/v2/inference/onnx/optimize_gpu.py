"""Repack a 16-bit Triton graph to evaluate the request tree layer by layer on CUDA."""

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper

from onnx.helper import make_tensor_value_info as info


DEFAULT_BLOCK_SIZE = 8192
CHUNK_SIZE = 256


def resolve_block_size(low_memory, block_size):
    if block_size is None:
        return DEFAULT_BLOCK_SIZE if low_memory else None
    if not low_memory:
        raise ValueError("--block-size requires --low-memory")
    if (not isinstance(block_size, int) or not CHUNK_SIZE <= block_size <= 32768
            or block_size % CHUNK_SIZE):
        raise ValueError("--block-size must be a multiple of 256 from 256 to 32768 tokens")
    return block_size


class Builder:
    def __init__(self, scope, constants):
        self.scope = scope
        self.constants = constants
        self.nodes = []

    def constant(self, value):
        array = np.asarray(value, dtype=np.int64)
        name = "gpu_i_" + ("v" if array.ndim else "s") + "_".join(map(str, array.ravel()))
        if name not in self.constants:
            self.constants[name] = numpy_helper.from_array(array, name)
        return name

    def op(self, kind, *args, count=1, **attrs):
        name = f"{self.scope}/{len(self.nodes)}_{kind}"
        outputs = [name] + [f"{name}_{i}" for i in range(1, count)]
        inputs = [x if isinstance(x, str) else self.constant(x) for x in args]
        self.nodes.append(helper.make_node(kind, inputs, outputs, name=name, **attrs))
        return outputs[0] if count == 1 else outputs

    def graph(self, inputs, outputs):
        return helper.make_graph(self.nodes, self.scope, inputs, outputs)

    def length(self, value):
        return self.op("Gather", self.op("Shape", value), 0)

    def reshape(self, x, shape):
        return self.op("Reshape", x, shape)

    def col(self, x):
        return self.op("Unsqueeze", x, [1])

    def cast(self, x, dtype):
        return self.op("Cast", x, to=dtype)


def parent_steps(g, *, track_lengths=False):
    """Resolve the three cache banks to a single predecessor index per chunk."""
    b = Builder("parents", g.constants)
    row = b.op("Gather", "chunks", "step")
    parent = b.op("Gather", row, 2)
    save = b.op("Gather", row, 3)
    src = b.op("Where", b.op("Equal", parent, 1), "root_id", b.op("Sub", "step", 1))
    src = b.op("Where", b.op("Equal", parent, 2), "question_id", src)
    root = b.op("Where", b.op("Equal", save, 1), "step", "root_id")
    question = b.op("Where", b.op("Equal", save, 2), "step", "question_id")
    cond = b.op("Identity", "parent_cond")
    args = [info("step", T.INT64, []), info("parent_cond", T.BOOL, [])]
    args += [info(n, T.INT64, []) for n in ("root_id", "question_id")]
    outs = [info(cond, T.BOOL, [])] + [info(n, T.INT64, []) for n in (root, question, src)]
    steps = g.length("chunks")
    if track_lengths:
        # Track each branch's actual causal length, including saved ancestors.
        prior = b.op("Where", b.op("Equal", parent, 1), "root_len", "live_len")
        prior = b.op("Where", b.op("Equal", parent, 2), "question_len", prior)
        length = b.op("Add", prior, b.op("Sub", b.op("Gather", row, 1), b.op("Gather", row, 0)))
        root_len = b.op("Where", b.op("Equal", save, 1), length, "root_len")
        question_len = b.op("Where", b.op("Equal", save, 2), length, "question_len")
        args += [info(n, T.INT64, []) for n in ("live_len", "root_len", "question_len")]
        outs = outs[:-1] + [info(n, T.INT64, []) for n in
                           (length, root_len, question_len, src, b.op("Identity", length))]
        *_, parents, widths = g.op("Loop", steps, "true", -1, -1, 0, 0, 0, count=7,
                                   body=b.graph(args, outs))
        return steps, parents, widths
    _, _, parents = g.op("Loop", steps, "true", -1, -1, count=3, body=b.graph(args, outs))
    return steps, parents


def expand_paths(b, steps, parents, leaves, lengths, starts, ends):
    """Map a tile's independent causal paths to unique packed chunk occurrences."""
    a = Builder("ancestors", b.constants)
    step = a.op("Sub", a.op("Sub", steps, 1), "reverse_step")
    active = a.op("Equal", step, "cursor")
    cursor = a.op("Where", active, a.op("Gather", parents, step), "cursor")
    cond = a.op("Identity", "ancestor_cond")
    args = [info("reverse_step", T.INT64, []), info("ancestor_cond", T.BOOL, []),
            info("cursor", T.INT64, [None])]
    outs = [info(cond, T.BOOL, []), info(cursor, T.INT64, [None]), info(active, T.BOOL, [None])]
    _, reverse = b.op("Loop", steps, "true", leaves, count=2, body=a.graph(args, outs))
    order = b.op("Sub", b.op("Sub", steps, 1), b.op("Range", 0, steps, 1))
    forward = b.op("Gather", reverse, order)
    active = b.op("Transpose", forward, perm=[1, 0])
    sizes = b.op("Where", active, lengths, 0)
    offsets = b.op("CumSum", sizes, 1, exclusive=1)
    totals = b.op("ReduceSum", sizes, [1], keepdims=0)
    width = b.op("ReduceMax", totals, keepdims=0)
    positions = b.op("Range", 0, width, 1)
    indices = b.op("Transpose", b.op("NonZero", active), perm=[1, 0])
    batch = b.op("Gather", indices, 0, axis=1)
    chunk = b.op("Gather", indices, 1, axis=1)
    at = b.op("Concat", b.col(batch), b.col(b.op("GatherND", offsets, indices)), axis=1)
    prev_end = b.op("Gather", b.op("Concat", [0], ends, axis=0), b.op("Add", parents, 1))
    jumps = b.op("Gather", b.op("Sub", starts, prev_end), chunk)
    shape = b.op("Concat", b.op("Shape", leaves), b.op("Unsqueeze", width, [0]), axis=0)
    zeros = b.op("Expand", 0, shape)
    ptr = b.op("Add", positions, b.op("CumSum", b.op("ScatterND", zeros, at, jumps), 1))
    ptr = b.op("Where", b.op("Less", positions, b.col(totals)), ptr, b.col(b.op("Gather", starts, leaves)))
    unique, first, inverse, _ = b.op("Unique", b.reshape(ptr, [-1]), count=4, sorted=1)
    paths = b.reshape(inverse, shape)
    batch_ids = b.op("Range", 0, b.length(leaves), 1)
    last = b.op("Concat", b.col(batch_ids), b.col(b.op("Sub", totals, 1)), axis=1)
    return unique, first, paths, b.op("GatherND", paths, last)


class Decoder:
    def __init__(self, b, src, dtype, c, paths, first, shared_root=None):
        self.b, self.dtype, self.c = b, dtype, c
        self.paths, self.first = paths, first
        self.orig = {n.name: n for n in src.node}
        self.shared_root = shared_root
        self.shared = self.common_prefix() if shared_root is not None or "num_experts" in c else None

    def common_prefix(self):
        """Locate the sequence shared by all leaves in this tile."""
        b, paths = self.b, self.paths
        first_path = b.op("Gather", paths, [0])
        equal = b.cast(b.op("Equal", paths, first_path), T.INT64)
        common = b.op("ReduceMin", equal, [0], keepdims=0)
        width = b.length(common)
        stop = b.op("ArgMin", b.op("Concat", common, [0], axis=0), keepdims=0)
        stop = b.op("Min", stop, b.op("Sub", width, 1))
        use_cache = b.op("And", b.op("Greater", b.length(paths), 1), b.op("Greater", stop, 255))
        if self.shared_root is not None and "num_experts" not in self.c:
            use_cache = b.op("And", use_cache, self.shared_root)
        end = b.op("Unsqueeze", stop, [0])
        prefix = b.op("Slice", first_path, [0], end, [1])
        tails = b.op("Slice", paths, end, b.op("Shape", common), [1])
        col = b.op("Mod", self.first, width)
        row = b.op("Div", self.first, width)
        index = b.op("Where", b.op("Less", col, stop), col,
                     b.op("Add", col, b.op("Mul", row, b.op("Sub", width, stop))))
        return use_cache, prefix, tails, index

    def half(self, x):
        return self.b.cast(x, self.dtype)

    def weight(self, name):
        return self.orig[self.prefix + name].input[1]

    def proj(self, x, name):
        return self.b.op("MatMul", x, self.weight(name + "/MatMul"))

    def norm(self, x, name):
        b = self.b
        # Qwen applies the learned scale in FP32 before the final cast.
        f = b.cast(x, T.FLOAT)
        return self.half(b.op("Mul", self.unit_rms(f), self.weight(name + "/Mul_1")))

    def unit_rms(self, x):
        b = self.b
        var = b.op("ReduceMean", b.op("Mul", x, x), [-1], keepdims=1)
        return b.op("Div", x, b.op("Sqrt", b.op("Add",var,"gpu_eps")))

    def silu(self, x):
        b = self.b
        f = b.cast(x, T.FLOAT)
        return self.half(b.op("Mul", f, b.op("Sigmoid", f)))

    def sigmoid(self, x):
        # CUDA's BF16 Sigmoid loses precision for the trained negative gates.
        return self.half(self.b.op("Sigmoid", self.b.cast(x, T.FLOAT)))

    def gather_paths(self, x):
        return self.b.op("Gather", x, self.paths)

    def unique_outputs(self, x, width):
        return self.b.op("Gather", self.b.reshape(x, [-1, width]), self.first)

    def recurrence(self, b, paths, qkv, w, decay, beta, conv_state="", state=""):
        c = self.c
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        hd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        qkv = b.op("Gather", qkv, paths)
        conv, next_conv = b.op("CausalConvWithState", b.op("Transpose", qkv, perm=[0,2,1]), w,
                       "", conv_state, count=2, domain="com.microsoft")
        # The reference rounds the convolution to the model dtype before SiLU.
        conv = b.cast(conv, T.FLOAT)
        conv = b.cast(b.op("Mul", conv, b.op("Sigmoid",conv)), self.dtype)
        # L2 normalization and delta-state accumulation use FP32 in the release.
        mixed = b.cast(b.op("Transpose", conv, perm=[0,2,1]), T.FLOAT)
        q, k, v = b.op("Split", mixed, [kh*hd, kh*hd, vh*vd], axis=-1, count=3)
        def normalized(value):
            t = b.reshape(value, [0,0,kh,hd])
            ss = b.op("ReduceSum", b.op("Mul", t, t), [-1], keepdims=1)
            t = b.op("Div", t, b.op("Sqrt", b.op("Add", ss, "gpu_eps")))
            if vh != kh:
                indices = np.repeat(np.arange(kh), vh//kh).tolist()
                t = b.op("Gather", t, indices, axis=2)
            return b.reshape(t, [0,0,vh*hd])
        out, next_state = b.op("LinearAttention", normalized(q), normalized(k), v, state,
                      b.op("Gather", decay, paths), b.op("Gather", beta, paths), count=2,
                      kv_num_heads=vh, q_num_heads=vh, update_rule="gated_delta", domain="com.microsoft")
        return b.reshape(out, [-1, vh * vd]), next_conv, next_state

    def linear_inputs(self, x):
        b = self.b
        qkv = self.proj(x, "in_proj_qkv")
        w = self.half(self.weight("Conv"))
        a = b.cast(self.proj(x, "in_proj_a"), T.FLOAT)
        p = self.prefix.rstrip("/") + "/layer.linear_attn."
        decay = b.op("Mul", b.op("Neg", b.op("Exp", p+"A_log")),
                     b.op("Softplus", b.op("Add", a, p+"dt_bias")))
        beta = b.cast(self.sigmoid(self.proj(x, "in_proj_b")), T.FLOAT)
        return qkv, w, decay, beta

    def linear(self, x):
        b, c = self.b, self.c
        vh, vd = c["linear_num_value_heads"], c["linear_value_head_dim"]
        args = self.linear_inputs(x)
        direct = Builder(self.prefix + "independent", b.constants) if self.shared else b
        out, _, _ = self.recurrence(direct, self.paths, *args)
        out = direct.op("Gather", out, self.first)
        if self.shared:
            use_cache, prefix, tails, index = self.shared
            branch = Builder(self.prefix + "shared", b.constants)
            shared, conv, state = self.recurrence(branch, prefix, *args)
            # Each option receives its own copy of the root's convolution and delta states.
            rows = branch.op("Expand", 0, branch.op("Shape", branch.op("Gather", tails, 0, axis=1)))
            suffix, _, _ = self.recurrence(branch, tails, *args,
                    branch.op("Gather", conv, rows), branch.op("Gather", state, rows))
            merged = branch.op("Gather", branch.op("Concat", shared, suffix, axis=0), index)
            shape = [None, vh * vd]
            out = b.op("If", use_cache, then_branch=branch.graph([], [info(merged, T.FLOAT, shape)]),
                       else_branch=direct.graph([], [info(out, T.FLOAT, shape)]))
        return self.linear_output(x, out)

    def linear_output(self, x, out):
        b, c = self.b, self.c
        vh, vd = c["linear_num_value_heads"], c["linear_value_head_dim"]
        p = self.prefix.rstrip("/") + "/layer.linear_attn."
        out = self.half(b.reshape(out, [-1,vd]))
        unit = self.unit_rms(b.cast(out,T.FLOAT))
        scaled = b.op("Mul", self.half(unit), self.half(p+"norm.weight"))
        gate = b.cast(b.reshape(self.proj(x,"in_proj_z"), [-1,vd]),T.FLOAT)
        gated = self.half(b.op("Mul", b.cast(scaled,T.FLOAT), b.op("Mul",gate,b.op("Sigmoid",gate))))
        return self.proj(b.reshape(gated,[-1,vh*vd]), "out_proj")

    def attention_inputs(self, x, cos, sin):
        b, c = self.b, self.c
        nh, nk, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q, gate = b.op("Split", b.reshape(self.proj(x,"q_proj"),[-1,nh,2*hd]), [hd,hd], count=2, axis=-1)
        k = b.reshape(self.proj(x,"k_proj"),[-1,nk,hd])
        rot = int(hd*c["rope_parameters"]["partial_rotary_factor"])
        def rotate(x, norm, heads):
            x = self.norm(x,norm)
            lo,hi,rest = b.op("Split", x, [rot//2,rot//2,hd-rot], count=3,axis=-1)
            r = b.op("Concat",lo,hi,axis=-1)
            swap = b.op("Concat",b.op("Neg",hi),lo,axis=-1)
            r = b.op("Add",b.op("Mul",r,cos),b.op("Mul",swap,sin))
            return b.reshape(b.op("Concat",r,rest,axis=-1),[-1,heads*hd])
        q = rotate(q,"q_norm",nh)
        k = rotate(k,"k_norm",nk)
        v = self.proj(x,"v_proj")
        return q, k, v, gate

    def attention(self, x, cos, sin):
        b, c = self.b, self.c
        nh, nk, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q, k, v, gate = self.attention_inputs(x, cos, sin)
        dims = dict(q_num_heads=nh, kv_num_heads=nk, is_causal=1)
        direct = Builder(self.prefix + "attention_paths", b.constants) if self.shared_root is not None else b
        paths = [direct.op("Gather", value, self.paths) for value in (q, k, v)]
        out = direct.op("Attention", *paths, **dims)
        out = direct.op("Gather", direct.reshape(out, [-1, nh * hd]), self.first)
        if self.shared_root is not None:
            use_cache, prefix, tails, index = self.shared
            branch = Builder(self.prefix + "attention_prefix", b.constants)
            pre, key, value = branch.op("Attention", *[branch.op("Gather", z, prefix) for z in (q,k,v)],
                                        count=3, **dims)
            # Bound the number of copies of the prefix KV; only suffix queries
            # enter the loop. The scan pads the last group to a fixed row count.
            rows = branch.length(tails)
            width = branch.op("Gather", branch.op("Shape", self.paths), 1)
            tile = branch.op("Min", rows, branch.op("Max", 1, branch.op("Div", 32768, width)))
            count = branch.op("Div", branch.op("Add", rows, branch.op("Sub", tile, 1)), tile)
            loop = Builder(self.prefix + "attention_suffix", b.constants)
            start = loop.op("Mul", "suffix_group", tile)
            ids = loop.op("Min", loop.op("Range", start, loop.op("Add", start, tile), 1),
                          loop.op("Sub", rows, 1))
            tail = loop.op("Gather", tails, ids)
            copies = loop.op("Expand", 0, loop.op("Shape", ids))
            suffix, _, _ = loop.op("Attention", *[loop.op("Gather", z, tail) for z in (q,k,v)], "",
                                   loop.op("Gather", key, copies), loop.op("Gather", value, copies),
                                   count=3, **dims)
            keep = loop.op("Identity", "suffix_condition")
            body = loop.graph([info("suffix_group", T.INT64, []), info("suffix_condition", T.BOOL, [])],
                              [info(keep, T.BOOL, []), info(suffix, self.dtype, [None,None,nh*hd])])
            scan = branch.op("Loop", count, "true", body=body)
            both = branch.op("Concat", branch.reshape(pre, [-1,nh*hd]),
                             branch.reshape(scan, [-1,nh*hd]), axis=0)
            merged = branch.op("Gather", both, index)
            shape = [None,nh*hd]
            use = b.op("And", self.shared_root, use_cache)
            out = b.op("If", use, then_branch=branch.graph([], [info(merged, self.dtype, shape)]),
                       else_branch=direct.graph([], [info(out, self.dtype, shape)]))
        return self.attention_output(out, gate)

    def attention_output(self, out, gate):
        b = self.b
        width = self.c["num_attention_heads"] * self.c["head_dim"]
        return self.proj(b.op("Mul", out, self.sigmoid(b.reshape(gate, [-1, width]))), "o_proj")

    def mlp(self, x):
        b = self.b
        moe = "num_experts" in self.c
        base = "mlp/shared_expert/" if moe else "mlp/"
        gate = self.silu(self.proj(x,base+"gate_proj"))
        shared = self.proj(b.op("Mul",gate,self.proj(x,base+"up_proj")),base+"down_proj")
        if not moe:
            return shared
        router = b.op("MatMul",x,self.weight("mlp/MatMul"))
        op = self.orig[self.prefix+"mlp/MoE"]
        args = {a.name:helper.get_attribute_value(a) for a in op.attribute}
        routed = b.op("MoE",x,router,*op.input[2:],domain="com.microsoft",**args)
        gate = self.sigmoid(b.op("MatMul",x,self.half(self.weight("mlp/shared_expert_gate/MatMul"))))
        return b.op("Add",routed,b.op("Mul",shared,gate))

    def score(self, hidden, cos, sin, last):
        b = self.b
        for i, kind in enumerate(self.c["layer_types"]):
            self.prefix = f"layer{i}//"
            x = self.norm(hidden,"input_layernorm")
            mixed = self.linear(x) if kind=="linear_attention" else self.attention(x,cos,sin)
            hidden = b.op("Add",hidden,mixed)
            hidden = b.op("Add",hidden,self.mlp(self.norm(hidden,"post_attention_layernorm")))
        self.prefix="head//"
        h = b.cast(self.norm(b.op("Gather",hidden,last),"norm"),T.FLOAT)
        head = self.orig["head//head/Gemm"]
        return b.reshape(b.op("Gemm",h,*head.input[1:],transB=1),[-1])


def vision_attention(body, dtype):
    """The enclosing Loop encodes a single image, so its same-image mask is all zero."""
    nodes = []
    for node in body.node:
        if node.op_type != "MultiHeadAttention":
            nodes.append(node)
            continue
        args = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        name = node.name
        qkv = [name + "/" + key for key in ("q","k","v")]
        nodes.extend(helper.make_node("Cast",[x],[y],to=dtype) for x,y in zip(node.input[:3],qkv))
        nodes.append(helper.make_node("Attention",qkv,[name+"/attended"],q_num_heads=args["num_heads"],
                                     kv_num_heads=args["num_heads"],scale=args["scale"]))
        nodes.append(helper.make_node("Cast",[name+"/attended"],node.output,to=T.FLOAT))
    live = {v.name for v in body.output}
    keep = []
    for n in reversed(nodes):
        if live.intersection(n.output):
            keep.append(n)
            live.update(n.input)
    del body.node[:]
    body.node.extend(reversed(keep))


def shared_root_eligible(g, steps, parents, ends, total, nc):
    """Check that the saved prefix dominates every leaf and dense path buffers fit."""
    saves = g.op("Gather", "chunks", 3, axis=1)
    root_mask = g.cast(g.op("Equal", saves, 1), T.INT64)
    root_count = g.op("ReduceSum", root_mask, [0], keepdims=0)
    root_end = g.op("Gather", ends, g.op("ArgMax", root_mask, keepdims=0))
    eligible = g.op("And", g.op("Equal", root_count, 1), g.op("Greater", root_end, 511))
    ids = g.op("Range", 0, steps, 1)
    root_step = g.op("ArgMax", root_mask, keepdims=0)
    # All chunks up to the saved root must form one chain.
    invalid = g.op("And", g.op("LessOrEqual", ids, root_step),
                   g.op("Not", g.op("Equal", parents, g.op("Sub", ids, 1))))
    safe = g.op("Equal", g.op("ReduceMax", g.cast(invalid, T.INT64), keepdims=0), 0)
    safe = g.op("And", safe, g.op("Greater", g.op("ReduceMin", "readout_steps", keepdims=0), root_step))
    # Custom plans can restore a question that was saved before the root.
    late = g.op("And", g.op("Greater", ids, root_step), g.op("Less", parents, root_step))
    safe = g.op("And", safe, g.op("Equal", g.op("ReduceMax", g.cast(late, T.INT64), keepdims=0), 0))
    bounded = g.op("LessOrEqual", g.op("Mul", nc, g.op("Sub", total, root_end)), 131072)
    bounded = g.op("And", bounded, g.op("LessOrEqual", g.op("Mul", nc, total), 4194304))
    return g.op("And", eligible, g.op("And", safe, bounded))


def rewrite(model, c, budget=32768, share_long_root=True, low_memory=False, *, block_size=None):
    block_size = resolve_block_size(low_memory, block_size)
    graph = model.graph
    loop, = (n for n in graph.node if n.op_type=="Loop" and n.attribute[0].g.name=="decode_one_chunk")
    src = loop.attribute[0].g
    init = {t.name:t for t in graph.initializer}
    proj = next(n.input[1] for n in src.node if n.name=="layer0//in_proj_qkv/MatMul")
    dtype = init[proj].data_type
    if dtype not in (T.BFLOAT16,T.FLOAT16):
        raise ValueError("Expected a GPU BF16 or FP16 package")
    vis = next(a.g for n in graph.node for a in n.attribute if a.type==5 and a.g.name=="encode_one_image")
    vision_attention(vis,dtype)
    constants = {"gpu_eps": numpy_helper.from_array(np.array(1e-6, np.float32), "gpu_eps")}
    g = Builder("gpu",constants)
    if low_memory:
        steps, parents, widths = parent_steps(g, track_lengths=True)
    else:
        steps, parents = parent_steps(g)
    begin,end = [g.op("Gather","chunks",i,axis=1) for i in (0,1)]
    lengths = g.op("Sub",end,begin)
    ends = g.op("CumSum",lengths,0)
    starts = g.op("Sub",ends,lengths)
    total = g.op("ReduceSum",lengths,keepdims=0)
    # Original offsets may be noncontiguous. Give each chunk occurrence a unique position.
    jump = g.op("Sub",begin,g.op("Concat",[0],g.op("Slice",end,[0],[-1]),axis=0))
    offsets = g.op("ScatterElements",g.op("Expand",0,g.op("Unsqueeze",total,[0])),starts,jump)
    packed = g.op("Add",g.op("Range",0,total,1),g.op("CumSum",offsets,0))
    if low_memory:
        from streaming_gpu import parallel_eligible, stream_layers

        small = parallel_eligible(g, steps, parents, widths, ends, total, share_long_root)
        streamed = Builder("streamed", constants)
        long_scores = stream_layers(streamed, src, dtype, c, steps, packed, starts, ends, block_size)
        fast = Builder("short", constants)
        short_scores = score_paths(fast, src, dtype, c, steps, parents, packed, lengths, starts, ends, total,
                                   None, share_long_root)
        result = g.op("If", small, then_branch=fast.graph([], [info(short_scores, T.FLOAT, [None])]),
                      else_branch=streamed.graph([], [info(long_scores, T.FLOAT, [None])]))
    else:
        result = score_paths(g, src, dtype, c, steps, parents, packed, lengths, starts, ends, total,
                             budget, share_long_root)
    return replace_decoder(model, loop, g, result)


def score_paths(g, src, dtype, c, steps, parents, packed, lengths, starts, ends, total,
                budget, share_long_root):
    tile = g.op("Max",1,g.op("Div",budget,total)) if budget is not None else None
    nc = g.length("readout_steps")
    if tile is None:
        tile = nc  # The low-memory selector already checked the complete batch.
    shared_root = None
    if share_long_root:
        shared_root = shared_root_eligible(g, steps, parents, ends, total, nc)
        tile = g.op("Where", shared_root, nc, tile)
    nt = g.op("Div",g.op("Sub",g.op("Add",nc,tile),1),tile)
    b = Builder("batch",g.constants)
    first = b.op("Mul","batch_id",tile)
    ids = b.op("Range",first,b.op("Min",nc,b.op("Add",first,tile)),1)
    leaves = b.op("Gather","readout_steps",ids)
    unique,rep,paths,last = expand_paths(b,steps,parents,leaves,lengths,starts,ends)
    tokens = b.op("Gather",packed,unique)
    h = b.cast(b.op("Gather","embeddings",tokens),dtype)
    cos,sin = [b.cast(b.op("Unsqueeze",b.op("Gather",n+"_all",tokens),[1]),dtype) for n in ("cos","sin")]
    scores = Decoder(b,src,dtype,c,paths,rep,shared_root).score(h,cos,sin,last)
    update = b.op("ScatterElements","prior_scores",ids,scores)
    cond = b.op("Identity","batch_cond")
    body = b.graph([info("batch_id",T.INT64,[]),info("batch_cond",T.BOOL,[]),info("prior_scores",T.FLOAT,[None])],
                   [info(cond,T.BOOL,[]),info(update,T.FLOAT,[None])])
    result = g.op("Loop",nt,"true",g.op("Expand","zero_float",g.op("Shape","readout_steps")),body=body)
    return result


def replace_decoder(model, loop, g, result):
    graph = model.graph
    # Retain embedding, vision and RoPE operations before the old chunk decoder.
    before = list(graph.node)[:list(graph.node).index(loop)]
    del graph.node[:]
    graph.node.extend(before + g.nodes + [helper.make_node("Identity",[result],["candidate_logits"])])
    graph.initializer.extend(g.constants.values())
    next(opset for opset in model.opset_import if not opset.domain).version = 23
    return model
