"""Compatibility command for the two pinned text runs and their raw answer traces."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate, examples, inputs
from models import Options, get_model_meta


def run(args):
    meta = get_model_meta(args.model)
    files = {s: inputs(meta, s, args.data) for s in meta.subsets}
    args.output.mkdir(exist_ok=True, parents=True)
    with meta.load_model(Options(checkpoint=args.checkpoint)) as model:
        for subset, paths in files.items():
            with (args.output / f"{subset}.answers.jsonl").open("x", encoding="utf-8") as raw:
                stats = evaluate(
                    model,
                    examples(paths),
                    args.output / f"{subset}.jsonl",
                    batches=meta.batch_sizes(subset),
                    raw=raw,
                )
                print(subset, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["nemotron", "jina"], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
