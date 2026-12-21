"""Prepare one complete FRIDA V2 request for the native ONNX scorer."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from runner import DecisionInputs, answer


class RequestEncoder(DecisionInputs):
    def __init__(self, path):
        self.config = json.loads((path / "config.json").read_text())
        self.proc = json.loads((path / "preprocessor_config.json").read_text())
        self.load_tokenizer(path / "tokenizer.json")

    def encode(self, request):
        root, root_pos, groups, images, grids = self.prepare(request)
        ids, positions, chunks, readouts, questions = [], [], [], [], []

        def segment(tokens, coords, parent, save):
            begin = len(ids)
            ids.extend(tokens)
            positions.extend(coords)
            end = len(ids)
            for start in range(begin, end, 256):
                stop = min(start + 256, end)
                chunks.append(
                    [
                        start,
                        stop,
                        parent if start == begin else 0,
                        save if stop == end else 0,
                    ]
                )

        def linear(start, length):
            return np.repeat(np.arange(start, start + length)[:, None], 3, axis=1)

        segment(root, root_pos, 0, 1)
        cursor = int(root_pos.max()) + 1
        for name, question, labels, prompt, options in groups:
            segment(prompt, linear(cursor, len(prompt)), 1, 2)
            questions.append((name, question, labels))
            for option in options:
                segment(option, linear(cursor + len(prompt), len(option)), 2, 0)
                readouts.append(len(chunks) - 1)

        layout = []
        token_start, patch_start = 2, 0  # open token and first vision-start token
        for patches, (t, h, w) in zip(images, grids):
            layout.append([patch_start, token_start, t, h, w])
            token_start += len(patches) // self.proc["merge_size"] ** 2 + 2
            patch_start += len(patches)
        feeds = {
            "input_ids": np.asarray(ids, np.int64),
            "position_ids": np.asarray(positions, np.int64),
            "chunks": np.asarray(chunks, np.int64),
            "readout_steps": np.asarray(readouts, np.int64),
            "image_layout": np.asarray(layout, np.int64).reshape(-1, 5),
            "pixel_values": np.concatenate(images)
            if images
            else np.empty((0, 1536), np.float32),
        }
        return feeds, questions


def decode(questions, logits):
    if len(logits) != sum(len(labels) for _, _, labels in questions):
        raise ValueError("Unexpected number of candidate scores")
    offset, result = 0, {}
    for name, question, labels in questions:
        result[name] = answer(question, labels, logits[offset : offset + len(labels)])
        offset += len(labels)
    return result


def http_score(client, name, feeds):
    from tritonclient import http
    from tritonclient.utils import np_to_triton_dtype

    inputs = []
    for key, data in feeds.items():
        inp = http.InferInput(key, data.shape, np_to_triton_dtype(data.dtype))
        inp.set_data_from_numpy(data)
        inputs.append(inp)
    return client.infer(name, inputs).as_numpy("candidate_logits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path(__file__).parent)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="Triton HTTP host:port")
    target.add_argument("--onnx", type=Path, help="Local model.onnx")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Local ONNX Runtime provider")
    parser.add_argument("--name", default="frida_decisions_v2")
    parser.add_argument(
        "--timeout", type=float, default=1200, help="HTTP read timeout in seconds"
    )
    args = parser.parse_args()
    if args.url and args.device:
        parser.error("--device is only valid with --onnx")
    feeds, questions = RequestEncoder(args.assets).encode(json.load(sys.stdin))
    if args.url:
        from tritonclient import http

        with http.InferenceServerClient(
            args.url, network_timeout=args.timeout
        ) as client:
            logits = http_score(client, args.name, feeds)
    else:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        manifest = args.onnx.parent / "export.json"
        settings = json.loads(manifest.read_text()) if manifest.is_file() else {}
        device = args.device or settings.get("device", "cpu")
        providers = ["CPUExecutionProvider"]
        run = ort.RunOptions()
        if device == "cuda":
            cuda = {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}
            if settings.get("low_memory"):
                opts.enable_mem_pattern = False
                cuda["gpu_mem_limit"] = 8053063680
                run.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                parser.error("CUDAExecutionProvider is unavailable. Check onnxruntime-gpu and CUDA.")
            providers.insert(0, ("CUDAExecutionProvider", cuda))
        model = ort.InferenceSession(
            str(args.onnx), opts, providers=providers
        )
        if device == "cuda" and "CUDAExecutionProvider" not in model.get_providers():
            raise RuntimeError("CUDAExecutionProvider failed to initialize")
        logits = model.run(["candidate_logits"], feeds, run)[0]
    print(json.dumps(decode(questions, logits), ensure_ascii=False))
