"""Check GPU expert weight packing and exercise the branch plan with CPU ONNX Runtime."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper

from optimize_gpu import Builder, expand_paths, info, parent_steps, resolve_block_size, shared_root_eligible
from streaming_gpu import block_plan, parallel_eligible
from triton_export import convert_projections


def test_expert_packing():
    # Distinct BF16 bit patterns identify each expert, projection, row and column.
    raw = np.arange(2 * 6 * 4, dtype="<u2").reshape(2, 6, 4)
    weights = numpy_helper.from_array(raw, "gate_up")
    weights.data_type = T.BFLOAT16
    moe = helper.make_node("MoE", ["hidden", "router", "gate_up", "", "down"], ["y"],
                           domain="com.microsoft", swiglu_fusion=2)
    graph = helper.make_graph([moe], "expert_packing", [], [], [weights])
    convert_projections(graph, "bf16")
    packed = np.frombuffer(graph.initializer[0].raw_data, dtype="<u2").reshape(raw.shape)
    np.testing.assert_array_equal(packed[:, ::2], raw[:, :3])
    np.testing.assert_array_equal(packed[:, 1::2], raw[:, 3:])
    assert next(a.i for a in graph.node[0].attribute if a.name == "swiglu_fusion") == 1


def test_gpu_paths():
    constants = {"true": numpy_helper.from_array(np.array(True), "true")}
    graph = Builder("test", constants)
    steps, parents = parent_steps(graph)
    lengths = graph.op("Sub", graph.op("Gather", "chunks", 1, axis=1),
                       graph.op("Gather", "chunks", 0, axis=1))
    ends = graph.op("CumSum", lengths, 0)
    unique, first, paths, last = expand_paths(
        graph, steps, parents, "leaves", lengths, graph.op("Sub", ends, lengths), ends
    )
    inputs = [info("chunks", T.INT64, [None, 4]), info("leaves", T.INT64, [None])]
    outputs = [info(v, T.INT64, shape) for v, shape in
               [(unique, [None]), (first, [None]), (paths, [None, None]), (last, [None])]]
    body = graph.graph(inputs, outputs)
    body.initializer.extend(constants.values())
    model = helper.make_model(body, ir_version=10, opset_imports=[helper.make_opsetid("", 23)])
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    # Two questions, a split option, repeated source spans and a replacement root.
    chunks = [[2, 4, 0, 0], [8, 9, 0, 1], [1, 3, 1, 2], [4, 6, 2, 0],
              [6, 7, 0, 0], [1, 3, 2, 0], [8, 9, 1, 2], [3, 5, 2, 0],
              [1, 2, 1, 1], [2, 3, 1, 2], [4, 5, 2, 0]]
    histories, checkpoints, cursor = [], {0: [], 1: [], 2: []}, 0
    for start, stop, parent, save in chunks:
        end = cursor + stop - start
        path = checkpoints[parent] + list(range(cursor, end))
        histories.append(path)
        checkpoints[0] = path
        if save:
            checkpoints[save] = path
        cursor = end
    for leaves in ([4, 5, 7, 10], [10], [7, 5, 4, 5], [2, 4]):
        unique, first, paths, last = session.run(
            None, {"chunks": np.asarray(chunks, np.int64), "leaves": np.asarray(leaves, np.int64)}
        )
        np.testing.assert_array_equal(paths.ravel()[first], np.arange(len(unique)))
        for i, leaf in enumerate(leaves):
            expected = histories[leaf]
            np.testing.assert_array_equal(unique[paths[i, :len(expected)]], expected)
            assert unique[last[i]] == expected[-1]


def test_shared_root_eligibility():
    constants = {"true": numpy_helper.from_array(np.array(True), "true")}
    graph = Builder("root_check", constants)
    steps, parents = parent_steps(graph)
    lengths = graph.op("Sub", graph.op("Gather", "chunks", 1, axis=1),
                       graph.op("Gather", "chunks", 0, axis=1))
    ends = graph.op("CumSum", lengths, 0)
    valid = shared_root_eligible(graph, steps, parents, ends,
                                 graph.op("ReduceSum", lengths, keepdims=0),
                                 graph.length("readout_steps"))
    body = graph.graph([info("chunks", T.INT64, [None, 4]), info("readout_steps", T.INT64, [None])],
                       [info(valid, T.BOOL, [])])
    body.initializer.extend(constants.values())
    model = helper.make_model(body, ir_version=10, opset_imports=[helper.make_opsetid("", 23)])
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    def eligible(chunks, readouts):
        return session.run(None, {"chunks": np.asarray(chunks, np.int64),
                                  "readout_steps": np.asarray(readouts, np.int64)})[0].item()

    root = [[0, 256, 0, 0], [256, 512, 0, 1]]
    branch = [[512, 515, 1, 2], [515, 520, 2, 0], [520, 525, 2, 0]]
    assert eligible(root + branch, [3, 4])
    assert eligible(root + branch + branch, [3, 4, 6, 7])
    assert not eligible([[0, 255, 0, 0], root[1]] + branch, [3, 4])
    assert not eligible(root + branch, [1, 3])
    assert not eligible(root + [[512, 515, 1, 1]] + branch, [4, 5])
    assert not eligible([[0, 256, 0, 2], root[1], [512, 515, 2, 0]], [2])
    assert not eligible(root + branch, [3] * 11000)


def test_parallel_limits():
    graph = Builder("limits", {"true": numpy_helper.from_array(np.array(True), "true")})
    steps, parents, widths = parent_steps(graph, track_lengths=True)
    lengths = graph.op("Sub", graph.op("Gather", "chunks", 1, axis=1),
                       graph.op("Gather", "chunks", 0, axis=1))
    ends = graph.op("CumSum", lengths, 0)
    total = graph.op("ReduceSum", lengths, keepdims=0)
    fits = parallel_eligible(graph, steps, parents, widths, ends, total)
    body = graph.graph([info("chunks", T.INT64, [None, 4]), info("readout_steps", T.INT64, [None])],
                       [info(fits, T.BOOL, []), info(widths, T.INT64, [None])])
    body.initializer.extend(graph.constants.values())
    model = helper.make_model(body, ir_version=10, opset_imports=[helper.make_opsetid("", 23)])
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    def check(root, options):
        chunks = [[0, root, 0, 1], [root, root + 8, 1, 2]]
        for size in options:
            start = chunks[-1][1]
            chunks.append([start, start + size, 2, 0])
        selected, sizes = session.run(None, {"chunks": np.asarray(chunks, np.int64),
                                              "readout_steps": np.arange(2, len(chunks), dtype=np.int64)})
        assert sizes.tolist() == [root, root + 8] + [root + 8 + n for n in options]
        return selected.item()

    assert check(32, [400] * 25)
    assert not check(32, [400] * 24 + [2000])
    assert check(16000, [188, 188])
    assert not check(16001, [188, 188])
    assert check(512, [8184, 1])
    assert not check(512, [8185, 1])
    assert not check(512, [1] * 65)


def block_runner(**kwargs):
    graph = Builder("blocks", {})
    starts = graph.op("Gather", "chunks", 0, axis=1)
    ends = graph.op("Gather", "chunks", 1, axis=1)
    plan = block_plan(graph, graph.length("chunks"), starts, ends, **kwargs)
    body = graph.graph([info("chunks", T.INT64, [None, 4])],
                       [info(column, T.INT64, [None]) for column in plan])
    body.initializer.extend(graph.constants.values())
    model = helper.make_model(body, ir_version=10, opset_imports=[helper.make_opsetid("", 23)])
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    def blocks(chunks):
        result = session.run(None, {"chunks": np.asarray(chunks, np.int64)})
        return np.stack(result, axis=1).tolist()

    return blocks


def test_streaming_boundaries():
    blocks = block_runner()
    assert blocks([[0, 3, 0, 0]]) == [[0, 3, 0, 0]]
    root = [[i * 256, (i + 1) * 256, 0, 0] for i in range(9)]
    root[-1][3] = 1
    tails = [[2304, 2310, 1, 2], [2310, 2312, 2, 0], [2312, 2313, 0, 0],
             [2313, 2320, 2, 0], [2320, 2323, 1, 2], [2323, 2328, 0, 0]]
    assert blocks([[i * 256, (i + 1) * 256, 0, 0] for i in range(33)]) == [
        [0, 8192, 0, 0], [8192, 8448, 0, 0]]
    assert blocks(root + tails) == [
        [0, 2304, 0, 1], [2304, 2310, 1, 2],
        [2310, 2313, 2, 0], [2313, 2320, 2, 0], [2320, 2323, 1, 2], [2323, 2328, 0, 0],
    ]


def test_block_size():
    assert resolve_block_size(True, None) == 8192
    assert resolve_block_size(False, None) is None
    for size in (0, -256, 255, 257, 33024, 4096.0):
        with np.testing.assert_raises(ValueError):
            resolve_block_size(True, size)
    with np.testing.assert_raises(ValueError):
        resolve_block_size(False, 8192)
    chunks = [[i * 256, (i + 1) * 256, 0, 0] for i in range(128)]
    chunks[-1][3] = 1
    for size in (256, 4096, 8192, 16384, 32768):
        blocks = block_runner(block_size=resolve_block_size(True, size))
        expected = [[start, start + size, 0, 0] for start in range(0, 32768, size)]
        expected[-1][3] = 1
        assert blocks(chunks) == expected
        branches = [[0, 4, 0, 1], [4, 6, 1, 2], [6, 7, 2, 0], [7, 8, 2, 0]]
        assert blocks(branches) == branches


if __name__ == "__main__":
    test_gpu_paths()
    test_expert_packing()
    test_shared_root_eligibility()
    test_streaming_boundaries()
    test_parallel_limits()
    test_block_size()
