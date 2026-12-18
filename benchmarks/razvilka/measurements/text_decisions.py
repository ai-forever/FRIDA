"""Run one pinned decision model on the two released razvilka text subsets."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

if __package__:
    from . import razvilka_eval as rz
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import razvilka_eval as rz


MODELS = {
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "cb83b363e8cbef0b2345a5f656eee0c5fc820146"),
    "jina": ("jinaai/jina-decision-v1", "5c294bed9209531d5ee74b824728f0b6db0fe801"),
}
FILES = {
    "default": ("short-test.parquet", "fb4625a75d3a86e56fd5b32ddf80e6f55332908c4612d6142eef497d6f68329b"),
    "long_text": ("long/test.parquet", "77b55ba573295115e56f9cc162dcfa92a862c67e2d971a09b6b60d0bb6843dc2"),
}


def payload(item):
    key, q = rz.question(item)
    if q["type"] == "ranking":
        q = dict(q, type="choice")
    return dict(item["request"], questions={key: q})


def nemotron(path, tokenizer):
    from transformers import AutoModelForDecision

    engine = AutoModelForDecision.from_pretrained(
        path, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa",
    ).eval().to("cuda")

    def predict(items):
        for item in items:
            key, _ = rz.question(item)
            yield engine.predict_decisions(payload(item), tokenizer=tokenizer)[key]

    return predict


def jina(path, tokenizer):
    sys.path.insert(0, str(path))
    import decision_vllm as adapter
    import modeling
    from vllm import LLM

    adapter.register()
    engine = LLM(**adapter.vllm_llm_kwargs(
        str(path), max_num_seqs=32, max_num_batched_tokens=2048,
        max_model_len=65536, enforce_eager=True, gpu_memory_utilization=0.93,
    ))
    adapter._require_raw_logits(engine)
    size = adapter._text_vocab(path)
    markers = list(range(size, size + adapter._MARKER_COUNT))
    temps = modeling._serving_temperatures(str(path))
    modeling._ensure_marker_tokens(tokenizer, size)
    # The marker inventory stays fixed. Avoid copying the 262K vocabulary per item.
    vocab = tokenizer.get_vocab()
    tokenizer.get_vocab = lambda: vocab

    def predict(items):
        prompts = []
        for item in items:
            prompt, = modeling.prepare_decision_inputs(payload(item), tokenizer, size)
            prompts.append(prompt)
        slices, params = adapter._prompt_slices(prompts, markers)
        outputs = adapter._generate(engine, slices, params)
        # Each razvilka question fits in a single marker slice (at most 25 options).
        for (_, (q,)), part, output in zip(prompts, slices, outputs, strict=True):
            columns = part[1]
            if len(columns) != len(q.options):
                raise ValueError("Unexpected marker count")
            logits = adapter._read_logits([output], [part], markers, columns)
            yield q.answer(torch.softmax(logits / temps.get(q.type, 1.0), -1).tolist())

    return predict


def answer_key(item, answer):
    if item["type"] != "noul":
        probs = answer["probabilities"]
        if (set(probs) != set(rz.options(item)) or any(not 0 <= v <= 1 for v in probs.values())
                or abs(sum(probs.values()) - 1) > 1e-4):
            raise ValueError(f"{item['id']}: invalid probabilities")
    key = rz.decide(item, answer)
    if key is None:
        raise ValueError(f"{item['id']}: missing decision")
    return key


@torch.inference_mode()
def run(args):
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[args.model]
    path = args.checkpoint or Path(snapshot_download(repo, revision=rev))
    tokenizer = AutoTokenizer.from_pretrained(path)
    predict = (nemotron if args.model == "nemotron" else jina)(path, tokenizer)
    args.output.mkdir(exist_ok=True, parents=True)
    for subset, (filename, digest) in FILES.items():
        source = args.data / filename
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different release of {source}")
        table = pq.read_table(source, columns=["id", "type", "request"])
        items = [rz._parse(row) for row in table.to_pylist()]
        start = time.monotonic()
        with (args.output / f"{subset}.jsonl").open("x", encoding="utf-8") as sink, (
            args.output / f"{subset}.answers.jsonl"
        ).open("x", encoding="utf-8") as raw:
            for i in range(0, len(items), 32):
                batch = items[i:i + 32]
                for item, answer in zip(batch, predict(batch), strict=True):
                    key = answer_key(item, answer)
                    print(json.dumps(dict(id=item["id"], prediction=key), ensure_ascii=False), file=sink)
                    print(json.dumps(dict(id=item["id"], answer=answer), ensure_ascii=False, allow_nan=False), file=raw)
                raw.flush()
                sink.flush()
                if i % 256 == 0 or i + len(batch) == len(items):
                    print(subset, i + len(batch), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the pinned model revision")
    parser.add_argument("--data", type=Path, required=True, help="Released data directory")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
