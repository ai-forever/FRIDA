"""Score the CPU GLiNER2.5 multi-Decide checkpoint with gliner2==2.0.0."""
import argparse
import json
import sys
from pathlib import Path

from gliner2.classification import ClassificationSchema
from gliner2.classification.engine import Classifier
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import razvilka_eval as rz


def clean(value):
    value = value.replace("(", "[").replace(")", "]")
    for token in ("[P]", "[L]", "[C]", "[E]", "[R]", "[DESCRIPTION]", "[EXAMPLE]", "[OUTPUT]"):
        value = value.replace(token, "<" + token[1:-1] + ">")
    return value if value.strip() else "-"


def labels_for(item, q):
    criteria = q.get("criteria") or {}
    if q["type"] == "noul":
        names = {"true": "yes", "false": "no"}
        labels = {names[k]: clean(criteria[k]) for k in names} if all(criteria.get(k) for k in names) else list(names.values())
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned checkpoint")
    args = parser.parse_args()
    folder = args.model_dir or snapshot_download("fastino/GLiNER2.5-multi-Decide",
                revision="6bc1d43d201b0691e733626389af8c57eea3ea68",
                allow_patterns=["config.json", "encoder_config/config.json", "model.safetensors", "tokenizer*.json"])
    classifier = Classifier.from_pretrained(str(folder), device="cpu")
    with args.output.open("x", encoding="utf-8") as out:
        for item in rz.load(args.data):
            _, q = rz.question(item)
            names, labels = labels_for(item, q)
            schema = ClassificationSchema().single("q", labels, instruction=clean(q["instructions"]))
            logits = dict(classifier.score(item["request"]["state"], schema).tasks["q"])
            if set(logits) != set(names.values()):
                raise ValueError(f"{item['id']}: GLiNER returned different labels")
            picked = rz.argmax({key: logits[name] for key, name in names.items()})
            out.write(json.dumps({"id": item["id"], "prediction": picked}, ensure_ascii=False) + "\n")
