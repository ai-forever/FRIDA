"""Pinned Jina Decision v1 vLLM adapter."""

import sys
from contextlib import contextmanager

from .base import TEXT, BatchModel, ModelMeta
from .decision import payload, validate


@contextmanager
def load(meta, options):
    import torch
    from transformers import AutoTokenizer

    path = meta.snapshot(options)
    tokenizer = AutoTokenizer.from_pretrained(path)
    sys.path.insert(0, str(path))
    import decision_vllm as adapter
    import modeling
    from vllm import LLM

    adapter.register()
    engine = LLM(
        **adapter.vllm_llm_kwargs(
            str(path),
            max_num_seqs=32,
            max_num_batched_tokens=2048,
            max_model_len=65536,
            enforce_eager=True,
            gpu_memory_utilization=0.93,
        )
    )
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
            (prompt,) = modeling.prepare_decision_inputs(payload(item), tokenizer, size)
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

    def checked(items):
        with torch.inference_mode():
            return [validate(item, answer) for item, answer in zip(items, predict(items), strict=True)]

    yield BatchModel(checked)


MODELS = [
    ModelMeta(
        "jina_decision_v1",
        "jinaai/jina-decision-v1",
        "5c294bed9209531d5ee74b824728f0b6db0fe801",
        TEXT,
        load,
        32,
    )
]
