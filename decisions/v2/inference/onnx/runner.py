"""CPU inference for the folded FRIDA Decisions 1.8B ONNX bundle."""

import argparse
import base64
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import Tokenizer


def content(value):
    return (
        value
        if isinstance(value, str)
        else json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )


def candidates(q):
    kind, criteria = q["type"], q.get("criteria")
    if kind == "noul":
        descriptions = criteria or {}
        return ["true", "false"], [
            content(descriptions.get(k))
            if descriptions.get(k) is not None
            else f"The answer to the question is {word}."
            for k, word in (("true", "yes"), ("false", "no"))
        ]
    if kind == "score" and isinstance(criteria, list) and len(criteria) >= 2:
        return list(map(str, range(len(criteria)))), list(map(content, criteria))
    if (
        kind in ("choice", "ranking")
        and isinstance(criteria, dict)
        and len(criteria) >= (2 if kind == "choice" else 1)
    ):
        labels = list(criteria)
        if kind == "ranking":
            return labels, [content(v) for v in criteria.values()]
        return labels, [k if v is None else k + ": " + content(v) for k, v in criteria.items()]
    raise ValueError(f"Invalid criteria for {kind}")


def answer(q, labels, logits):
    raw = dict(zip(labels, map(float, logits)))
    if q["type"] == "ranking":
        return {"type": "ranking", "ranking": sorted(raw, key=raw.get, reverse=True), "scores": raw}
    p = np.exp(np.asarray(logits, dtype=np.float64) - max(logits))
    p /= p.sum()
    if q["type"] == "noul":
        return {"type": "noul", "noul": float(p[0])}
    result = {
        "type": q["type"],
        "probabilities": dict(zip(labels, p.tolist())),
        "confidence": float(
            np.clip(1 + sum(x * math.log(x) for x in p if x) / math.log(len(p)), 0, 1)
        ),
    }
    if q["type"] == "choice":
        result["choice"] = labels[p.argmax()]
    else:
        result.update(score=float(p @ np.arange(len(p))), legend=dict(zip(labels, q["criteria"])))
    return result


def image_patches(encoded, cfg, limit):
    if not isinstance(encoded, str):
        raise TypeError("Expected a base64 image")
    data = encoded.split(",", 1)[1] if encoded.startswith("data:") else encoded
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
        w, h = im.size
        if max(w, h) > 200 * min(w, h):
            raise ValueError("Image aspect ratio exceeds 200")
        patch, merge = cfg["patch_size"], cfg["merge_size"]
        factor = patch * merge
        height, width = round(h / factor) * factor, round(w / factor) * factor
        minimum = min(limit, cfg["size"]["shortest_edge"])
        if height * width > limit:
            shrink = math.sqrt(h * w / limit)
            height, width = (max(1, math.floor(z / shrink / factor)) * factor for z in (h, w))
        elif height * width < minimum:
            grow = math.sqrt(minimum / (h * w))
            height, width = (math.ceil(z * grow / factor) * factor for z in (h, w))
        rgb = np.asarray(
            im.convert("RGB").resize((width, height), Image.Resampling.BICUBIC), np.float32
        )
    mean, std = np.array(cfg["image_mean"], np.float32), np.array(cfg["image_std"], np.float32)
    rgb = (rgb * np.float32(1 / 255) - mean) / std
    gh, gw = height // patch, width // patch
    blocks = rgb.reshape(gh // merge, merge, patch, gw // merge, merge, patch, 3)
    blocks = blocks.transpose(0, 3, 1, 4, 6, 2, 5)
    blocks = np.repeat(blocks[..., None, :, :], cfg["temporal_patch_size"], axis=-3)
    return blocks.reshape(gh * gw, -1), (1, gh, gw)


class DecisionInputs:
    def load_tokenizer(self, path):
        self.tok = Tokenizer.from_file(str(path))
        special = {x.content for x in self.tok.get_added_tokens_decoder().values() if x.special}
        special.update(("<|mark|>", "<|split|>"))
        self.controls = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted(special, key=len, reverse=True)) + ")"
        )
        self.tok.encode_special_tokens = True
        self.open_id, self.end_id = (
            self.tok.token_to_id(t) for t in ("<|im_start|>", "<|im_end|>")
        )
        self.newline = self.tok.encode("\n", add_special_tokens=False).ids

    def segment(self, text):
        text = text.replace("\U000f0000", "").replace("\U000f0001", "")
        parts = self.controls.split(text)
        ids = self.tok.encode(parts[0], add_special_tokens=False).ids
        for part in parts[1:]:
            if part:
                more = self.tok.encode("\n" + part, add_special_tokens=False).ids
                ids += (
                    more[len(self.newline) :]
                    if more[: len(self.newline)] == self.newline
                    else self.tok.encode(part, add_special_tokens=False).ids
                )
        return ids + [self.end_id]

    def prepare(self, request):
        if isinstance(request, str):
            request = json.loads(request)
        groups = []
        state = [self.open_id] + self.segment(content(request["state"]))
        for name, q in request["questions"].items():
            labels, texts = candidates(q)
            groups.append(
                (
                    name,
                    q,
                    labels,
                    self.segment(content(q.get("instructions"))),
                    [self.segment(t) for t in texts],
                )
            )
        if not groups:
            raise ValueError("Expected at least one question")
        images = request.get("images", [])
        if not isinstance(images, list) or len(images) > 16:
            raise ValueError("Expected a list of up to 16 images")
        pixels, grids = [], []
        for image in images:
            patches, grid = image_patches(image, self.proc, self.config["max_pixels"])
            pixels.append(patches)
            grids.append(grid)
        vl = self.config["backbone_config"]
        ids, positions = [state[0]], [[0, 0, 0]]
        cursor = 1
        for _, h, w in grids:
            ids.append(vl["vision_start_token_id"])
            positions.append([cursor] * 3)
            cursor += 1
            merge = self.proc["merge_size"]
            h, w = h // merge, w // merge
            ids.extend([vl["image_token_id"]] * (h * w))
            positions.extend([cursor, cursor + y, cursor + x] for y in range(h) for x in range(w))
            cursor += max(h, w)
            ids.append(vl["vision_end_token_id"])
            positions.append([cursor] * 3)
            cursor += 1
        ids += state[1:]
        positions.extend([i] * 3 for i in range(cursor, cursor + len(state) - 1))
        budget = len(ids) + 8 + (2 if grids else 0)
        budget += sum(
            4 + len(qids) + sum(2 + len(o) for o in opts) for _, _, _, qids, opts in groups
        )
        if budget > 32768:
            raise ValueError(f"Whole request uses {budget} positions, limit 32768")
        return ids, np.asarray(positions), groups, pixels, grids


class FridaOnnx(DecisionInputs):
    def __init__(self, path, threads=4):
        import onnxruntime as ort

        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text())
        self.proc = json.loads((self.path / "preprocessor_config.json").read_text())
        bundle = json.loads((self.path / "bundle.json").read_text())
        if bundle["format"] != 1:
            raise ValueError("Unknown ONNX bundle format")
        self.types = bundle["layers"]
        self.load_tokenizer(self.path / "tokenizer.json")
        self.table = np.load(self.path / "embedding.npy", mmap_mode="r")
        self.freq = np.load(self.path / "frequencies.npy")
        self.opts = ort.SessionOptions()
        self.opts.intra_op_num_threads = threads
        self.opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.layers = [self.session(f"layer-{i:02}.onnx") for i in range(len(self.types))]
        self.head = self.session("head.onnx")
        self.vision = None

    def session(self, name):
        import onnxruntime as ort

        return ort.InferenceSession(
            str(self.path / name), self.opts, providers=["CPUExecutionProvider"]
        )

    def embeddings(self, ids):
        return (self.table[np.asarray(ids)].astype(np.uint32) << 16).view(np.float32)[None]

    def advance(self, hidden, positions, cache, past):
        for start in range(0, hidden.shape[1], 256):
            h = hidden[:, start : start + 256]
            pos = positions[start : start + 256]
            freq = pos[:, :1] * self.freq[None, :]
            for axis, end in ((1, 33), (2, 30)):
                freq[:, axis:end:3] = pos[:, axis : axis + 1] * self.freq[None, axis:end:3]
            freq = np.tile(freq.astype(np.float32), (1, 2))[None]
            cos, sin = np.cos(freq), np.sin(freq)
            n = h.shape[1]
            mask = np.where(
                np.arange(past + n) > (past + np.arange(n)[:, None]), -np.inf, 0
            ).astype(np.float32)[None, None]
            next_cache = []
            for i, (layer, kind) in enumerate(zip(self.layers, self.types)):
                if cache is not None:
                    a, b = cache[i]
                elif kind == "linear_attention":
                    a, b = (
                        np.zeros((1, 6144, 3), np.float32),
                        np.zeros((1, 16, 128, 128), np.float32),
                    )
                else:
                    a = b = np.empty((1, 2, 0, 256), np.float32)
                feeds = {"hidden": h, "a": a, "b": b}
                if kind == "full_attention":
                    feeds.update(cos=cos, sin=sin, mask=mask)
                h, a, b = layer.run(None, feeds)
                next_cache.append((a, b))
            cache, past = next_cache, past + n
        return h, cache

    def score(self, request):
        ids, pos, groups, pixels, grids = self.prepare(request)
        state = self.embeddings(ids)
        if pixels:
            if self.vision is None:
                self.vision = self.session("vision_encoder.onnx")
            # One image per tower call bounds attention memory; preserve wire order.
            features = [
                self.vision.run(
                    None, {"pixel_values": p, "image_grid_thw": np.array([g], np.int64)}
                )[0]
                for p, g in zip(pixels, grids)
            ]
            state[0, np.array(ids) == self.config["backbone_config"]["image_token_id"]] = (
                np.concatenate(features).reshape(-1, state.shape[-1])
            )
        _, root = self.advance(state, pos, None, 0)
        cursor = int(pos.max()) + 1
        responses, margins = {}, {}
        for name, q, labels, qids, options in groups:

            def linear_positions(first, length):
                return np.repeat(np.arange(first, first + length)[:, None], 3, axis=1)

            _, parent = self.advance(
                self.embeddings(qids), linear_positions(cursor, len(qids)), root, len(ids)
            )
            logits = []
            for option in options:
                h, _ = self.advance(
                    self.embeddings(option),
                    linear_positions(cursor + len(qids), len(option)),
                    parent,
                    len(ids) + len(qids),
                )
                logits.append(self.head.run(None, {"hidden": h})[0].item())
            margins[name] = logits
            responses[name] = answer(q, labels, logits)
        return responses, margins

    def __call__(self, request):
        return self.score(request)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(__file__).parent)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(FridaOnnx(a.model, a.threads)(json.load(sys.stdin)), ensure_ascii=False))
