"""Use the native ORT expert kernels with an explicit, repeatable top-k sum."""

from optimize_gpu import Builder, T, helper, info


def _expert_nodes(node, weight, constants):
    hidden, router, up, _, down = node.input
    experts, _, width = weight.dims
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    k = attrs["k"]
    if weight.data_type != T.BFLOAT16 or k != 8 or attrs["swiglu_fusion"] != 1:
        raise ValueError("Expected the interleaved BF16 top-8 MoE export")
    attrs.update(k=1, normalize_routing_weights=1)
    graph = Builder(node.name + "/select", constants)
    length = graph.length(hidden)
    tile = graph.op("Min", length, 1024)
    count = graph.op("Div", graph.op("Add", length, graph.op("Sub", tile, 1)), tile)

    # Pad the last scan iteration with the final token. Discard its extra outputs.
    loop = Builder(node.name + "/expert_sum", constants)
    start = loop.op("Mul", "expert_step", tile)
    rows = loop.op("Min", loop.op("Range", start, loop.op("Add", start, tile), 1),
                   loop.op("Sub", length, 1))
    states = loop.op("Gather", hidden, rows)
    logits = loop.cast(loop.op("Gather", router, rows), T.FLOAT)
    values, ids = loop.op("TopK", loop.op("Softmax", logits, axis=-1), [k], count=2)
    weights = loop.cast(loop.op("Div", values, loop.op("ReduceSum", values, [-1], keepdims=1)), T.BFLOAT16)

    # One row per (token, expert). Each native kernel writes a separate result.
    mask = loop.op("Equal", loop.col(loop.reshape(ids, [-1])), loop.op("Range", 0, experts, 1))
    mask = loop.cast(mask, T.BFLOAT16)
    states = loop.op("Expand", loop.op("Unsqueeze", states, [1]),
                     loop.op("Concat", loop.op("Unsqueeze", tile, [0]), [k, width], axis=0))
    parts = loop.op("MoE", loop.reshape(states, [-1, width]), mask, up, "", down,
                    domain="com.microsoft", **attrs)
    weighted = loop.op("Mul", loop.reshape(parts, [-1, k, width]), loop.op("Unsqueeze", weights, [2]))
    result = loop.cast(loop.op("ReduceSum", loop.cast(weighted, T.FLOAT), [1], keepdims=0), T.BFLOAT16)
    condition = loop.op("Identity", "expert_cond")
    body = loop.graph([info("expert_step", T.INT64, []), info("expert_cond", T.BOOL, [])],
                      [info(condition, T.BOOL, []), info(result, T.BFLOAT16, [None, width])])
    combined = graph.reshape(graph.op("Loop", count, "true", body=body), [-1, width])
    output = graph.op("Slice", combined, [0], graph.op("Unsqueeze", length, [0]), [0])
    return [*graph.nodes, helper.make_node("Identity", [output], list(node.output))]


def stabilize_expert_sum(model):
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    constants = {}

    def replace(graph):
        nodes = []
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == attr.GRAPH:
                    replace(attr.g)
            if node.domain == "com.microsoft" and node.op_type == "MoE":
                nodes.extend(_expert_nodes(node, tensors[node.input[2]], constants))
            else:
                nodes.append(node)
        del graph.node[:]
        graph.node.extend(nodes)

    replace(model.graph)
    model.graph.initializer.extend(value for name, value in constants.items() if name not in tensors)
