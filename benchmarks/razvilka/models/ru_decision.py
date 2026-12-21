"""Russian 4B LoRA with the original eight-prompt batches after filtering."""

import ast
import json
from contextlib import contextmanager
from pathlib import Path

import razvilka_eval as rz

from .base import TEXT, ModelMeta

BASE = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def prepare(r):
    if r.get("images"):
        raise ValueError(f"{r['id']}: image input")
    _, q = rz.question(r)
    if r["type"] == "noul":
        labels, desc = ["yes", "no"], ["Да", "Нет"]
    else:
        labels = rz.options(r)
        criteria = q["criteria"]
        desc = [criteria[k] for k in labels] if isinstance(criteria, dict) else list(criteria)
    return dict(
        id=r["id"],
        labels=labels,
        descriptions=desc,
        instructions=q["instructions"],
        state=r["request"]["state"],
    )


class LetterModel:
    def __init__(self, base, adapter):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.base, self.adapter = base, adapter
        tok = AutoTokenizer.from_pretrained(base)
        # Import only the upstream prompt constants, without loading its reference engine.
        code = ast.parse((Path(adapter) / "decide.py").read_text())
        constants = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in code.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {"LETTERS", "SYSTEM"}
        }
        letters = constants["LETTERS"]
        token_ids = [tok.encode(c, add_special_tokens=False) for c in letters]
        assert all(len(ids) == 1 for ids in token_ids) and len({ids[0] for ids in token_ids}) == len(
            letters
        )
        cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
        engine = LLM(
            model=base,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=max(8, cfg["r"]),
            max_model_len=32768,
            enforce_eager=True,
            max_num_seqs=8,
            max_logprobs=32,
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_prefix_caching=False,
        )
        lora = LoRARequest("ru-decision-4b", 1, adapter)

        self.engine, self.lora, self.tok = engine, lora, tok
        self.letters, self.token_ids, self.system = letters, token_ids, constants["SYSTEM"]

    def records(self, rows):
        from vllm import SamplingParams

        engine, lora, tok = self.engine, self.lora, self.tok
        letters, token_ids = self.letters, self.token_ids
        batch, prompts, sampling = [], [], []

        def flush():
            if not batch:
                return
            results = engine.generate(prompts, sampling, lora_request=lora, use_tqdm=False)
            for record, result in zip(batch, results, strict=True):
                allowed = [x[0] for x in token_ids[: len(record["labels"])]]
                dist = result.outputs[0].logprobs[0]
                assert set(allowed) <= set(dist)
                index = max(range(len(allowed)), key=lambda i: dist[allowed[i]].logprob)
                record["pred"] = record["labels"][index]
                yield record
            batch.clear()
            prompts.clear()
            sampling.clear()

        for row in rows:
            labels = row["labels"]
            rec = {k: row[k] for k in ("id", "profile", "gold", "labels") if k in row}
            if len(labels) > len(letters):
                yield dict(rec, pred=None, reason="option limit")
                continue
            opts = [dict(label=c, description=d) for c, d in zip(letters, row["descriptions"])]
            user = json.dumps(
                dict(state=row["state"], question=row["instructions"], options=opts), ensure_ascii=False
            )
            msgs = [dict(role="system", content=self.system), dict(role="user", content=user)]
            text = tok.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
            )
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) >= 32768:
                yield dict(rec, pred=None, reason="context limit")
                continue
            prompts.append({"prompt_token_ids": ids})
            selected = [x[0] for x in token_ids[: len(labels)]]
            sampling.append(SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=selected))
            batch.append(rec)
            if len(batch) == 8:
                yield from flush()
        yield from flush()

    def predict(self, requests):
        predictions = {r["id"]: r["pred"] for r in self.records(map(prepare, requests))}
        return [predictions[r["id"]] for r in requests]


@contextmanager
def load(meta, options):
    from huggingface_hub import snapshot_download

    base = snapshot_download("Qwen/Qwen3.5-4B", revision=BASE)
    lora = meta.snapshot(
        options, allow_patterns=["adapter_config.json", "adapter_model.safetensors", "decide.py"]
    )
    yield LetterModel(base, str(lora))


MODELS = [
    ModelMeta(
        "ru_decision_4b",
        "6E6E/ru-decision-4b",
        "438a5f7a3161c919a9ee7db11747257af052fb85",
        TEXT,
        load,
        4603,
    )
]
