"""Evaluate the pinned Russian 4B LoRA on a local short or long subset."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate import examples, rz
from models import get_model, get_model_meta
from models.ru_decision import BASE, prepare

ADAPTER = get_model_meta("ru_decision_4b").revision


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", type=Path, required=True)
    cli.add_argument("--subset", choices=["short", "long"], required=True)
    cli.add_argument("--output-dir", type=Path, required=True, help="New run directory")
    args = cli.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir / "requests.jsonl"
    ids = set()
    with manifest.open("x", encoding="utf-8") as output:
        for r in examples(args.data):
            if r.get("images") or r["id"] in ids:
                raise ValueError(f"{r['id']}: image input or duplicate ID")
            ids.add(r["id"])
            row = prepare(r)
            gold = ("yes" if r["gold"] else "no") if r["type"] == "noul" else rz.gold_key(r)
            output.write(
                json.dumps(
                    dict(
                        profile=args.subset,
                        id=row["id"],
                        labels=row["labels"],
                        descriptions=row["descriptions"],
                        gold=gold,
                        instructions=row["instructions"],
                        state=row["state"],
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    with get_model("ru_decision_4b", subset="default" if args.subset == "short" else "long_text") as model:
        (args.output_dir / "runtime.json").write_text(
            json.dumps(
                dict(
                    manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    base=Path(model.base).name,
                    adapter=Path(model.adapter).name,
                )
            )
        )
        with manifest.open() as stream, (args.output_dir / "predictions.jsonl").open("x") as sink:
            for record in model.records(map(json.loads, stream)):
                print(json.dumps(record), file=sink)
    with (args.output_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        records = {r["id"]: r for line in f if (r := json.loads(line))}
    assert records.keys() == ids
    summary = dict(
        model="6E6E/ru-decision-4b",
        revision=ADAPTER,
        base_revision=BASE,
        total=len(ids),
        answered=sum(r["pred"] is not None for r in records.values()),
        correct=sum(r["pred"] == r["gold"] for r in records.values()),
    )
    summary["inputs"] = []
    for path in args.data:
        with path.open("rb") as stream:
            summary["inputs"].append(
                dict(file=path.name, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
            )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
