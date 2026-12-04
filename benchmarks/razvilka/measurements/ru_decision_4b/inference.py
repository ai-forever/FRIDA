"""Evaluate the pinned Russian 4B LoRA on a local short or long subset."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decision_rows import examples, rz

BASE="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ADAPTER="438a5f7a3161c919a9ee7db11747257af052fb85"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",nargs="+",type=Path,required=True)
    cli.add_argument("--subset",choices=["short","long"],required=True)
    cli.add_argument("--output-dir",type=Path,required=True,help="New run directory")
    args=cli.parse_args()
    from huggingface_hub import snapshot_download
    from engine import main as infer
    base=snapshot_download("Qwen/Qwen3.5-4B",revision=BASE)
    lora=snapshot_download("6E6E/ru-decision-4b",revision=ADAPTER,
                           allow_patterns=["adapter_config.json","adapter_model.safetensors","decide.py"])
    args.output_dir.mkdir(parents=True,exist_ok=False)
    manifest=args.output_dir/"requests.jsonl"
    ids=set()
    with manifest.open("x",encoding="utf-8") as output:
        for r in examples(args.data):
            if r.get("images") or r["id"] in ids:
                raise ValueError(f"{r['id']}: image input or duplicate ID")
            ids.add(r["id"])
            _,q=rz.question(r)
            if r["type"]=="noul":
                labels,desc,gold=["yes","no"],["Да","Нет"],"yes" if r["gold"] else "no"
            else:
                labels,gold=rz.options(r),rz.gold_key(r)
                criteria=q["criteria"]
                desc=[criteria[k] for k in labels] if isinstance(criteria,dict) else list(criteria)
            output.write(json.dumps(dict(profile=args.subset,id=r["id"],labels=labels,descriptions=desc,gold=gold,
                                        instructions=q["instructions"],state=r["request"]["state"]),ensure_ascii=False)+"\n")
    infer(str(manifest),base,lora,str(args.output_dir))
    with (args.output_dir/"predictions.jsonl").open(encoding="utf-8") as f:
        records={r["id"]:r for line in f if (r:=json.loads(line))}
    assert records.keys()==ids
    summary=dict(model="6E6E/ru-decision-4b",revision=ADAPTER,base_revision=BASE,total=len(ids),
                 answered=sum(r["pred"] is not None for r in records.values()),
                 correct=sum(r["pred"]==r["gold"] for r in records.values()))
    summary["inputs"]=[]
    for path in args.data:
        with path.open("rb") as stream:
            summary["inputs"].append(dict(file=path.name,sha256=hashlib.file_digest(stream,"sha256").hexdigest()))
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
