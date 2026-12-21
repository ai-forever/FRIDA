"""Short-text adapters using the JSONL order of the original runs."""

from contextlib import contextmanager

import razvilka_eval as rz

from .base import SHORT, BatchModel, ModelMeta


@contextmanager
def lexical(meta, options):
    def predict(items):
        scores = rz.lexical_baseline(items)
        return [scores[item["id"]] for item in items]

    yield BatchModel(predict)


@contextmanager
def native(meta, options):
    if meta.key == "open_jev":
        from .open_jev import load
    elif meta.key == "kalm_nano":
        from .kalm_nano import load
    else:
        from .decider_runtime import load
    yield BatchModel.single(load(meta.snapshot(options)))


@contextmanager
def laya_model(meta, options):
    import laya
    import torch

    subfolder = "multilingual" if meta.key == "laya_multilingual" else None
    if options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    folder = options.checkpoint
    if folder is None:
        prefix = subfolder + "/" if subfolder else ""
        patterns = [
            prefix + f for f in ("rl_agent_config.json", "model.safetensors", "encoder/*", "tokenizer/*")
        ]
        folder = meta.snapshot(options, allow_patterns=patterns) / prefix
    agent = laya.load(str(folder), device=options.device)

    def predict(item):
        qid, question = rz.question(item)
        wire = dict(question, type="choice" if question["type"] == "ranking" else question["type"])
        answers = agent.predict(item["request"]["state"], {qid: wire})["answers"]
        answer = answers[qid]
        distribution = answer["noul"] if question["type"] == "noul" else answer["probabilities"]
        picked = rz.decide(item, distribution)
        if picked is None:
            raise ValueError(f"{item['id']}: no valid decision")

        return picked

    yield BatchModel.single(predict)


def clean(value):
    value = value.replace("(", "[").replace(")", "]")
    for token in ("[P]", "[L]", "[C]", "[E]", "[R]", "[DESCRIPTION]", "[EXAMPLE]", "[OUTPUT]"):
        value = value.replace(token, "<" + token[1:-1] + ">")
    return value if value.strip() else "-"


def labels_for(item, q):
    criteria = q.get("criteria") or {}
    if q["type"] == "noul":
        names = {"true": "yes", "false": "no"}
        labels = (
            {names[k]: clean(criteria[k]) for k in names}
            if all(criteria.get(k) for k in names)
            else list(names.values())
        )
        return names, labels
    names, labels = {}, {}
    for key in rz.options(item):
        desc = criteria[int(key)] if isinstance(criteria, list) else criteria[key]
        label = clean(key)
        while label in labels:
            label += "'"
        names[key] = label
        labels[label] = clean(desc) if desc is not None and desc != key else None
    if all(v is None for v in labels.values()):
        return names, list(labels)
    return names, {k: v if v is not None else k for k, v in labels.items()}


@contextmanager
def gliner(meta, options):
    from gliner2.classification import ClassificationSchema
    from gliner2.classification.engine import Classifier

    folder = meta.snapshot(
        options,
        allow_patterns=[
            "config.json",
            "encoder_config/config.json",
            "model.safetensors",
            "tokenizer*.json",
        ],
    )
    classifier = Classifier.from_pretrained(str(folder), device="cpu")

    def predict(item):
        _, q = rz.question(item)
        names, labels = labels_for(item, q)
        schema = ClassificationSchema().single("q", labels, instruction=clean(q["instructions"]))
        logits = dict(classifier.score(item["request"]["state"], schema).tasks["q"])
        if set(logits) != set(names.values()):
            raise ValueError(f"{item['id']}: GLiNER returned different labels")
        picked = rz.argmax({key: logits[name] for key, name in names.items()})

        return picked

    yield BatchModel.single(predict)


MODELS = [
    ModelMeta(
        "lexical_idf",
        "Lexical IDF baseline",
        "6530f17985775985b1741a6219b25b0a58b66450",
        SHORT,
        lexical,
        735,
        short_jsonl=True,
    ),
    ModelMeta(
        "migom_2b",
        "smolnikov/migom-2b",
        "ca57eefc5186c894b4f224804a13175f95446d08",
        SHORT,
        native,
        short_jsonl=True,
    ),
    ModelMeta(
        "decider_2b",
        "Mapika/decider-2b",
        "533964dae8be954c5b5e19fa4948e48408094c1e",
        SHORT,
        native,
        short_jsonl=True,
    ),
    ModelMeta(
        "kalm_nano",
        "KaLM-Embedding/KaLM-Reranker-V1-Nano-R2",
        "32b242bb7fd7ad6fd404154c09560d249ffe017f",
        SHORT,
        native,
        short_jsonl=True,
    ),
    ModelMeta(
        "open_jev",
        "com-kotobalabs/open-jev-deberta-v3-large",
        "19bf9a64815add579fbf6c907bef584d9277a8e4",
        SHORT,
        native,
        short_jsonl=True,
    ),
    ModelMeta(
        "gliner_cpu",
        "fastino/GLiNER2.5-multi-Decide (CPU)",
        "6bc1d43d201b0691e733626389af8c57eea3ea68",
        SHORT,
        gliner,
        short_jsonl=True,
        repo="fastino/GLiNER2.5-multi-Decide",
    ),
    ModelMeta(
        "kivok",
        "smolnikov/kivok-0.3b",
        "5739091664dc79eaff3c76396d29279e6cd893d5",
        SHORT,
        laya_model,
        short_jsonl=True,
    ),
    ModelMeta(
        "laya_multilingual",
        "convaiinnovations/laya (multilingual)",
        "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
        SHORT,
        laya_model,
        short_jsonl=True,
        repo="convaiinnovations/laya",
    ),
]
