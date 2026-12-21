"""Original single-subset Perplexity command."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate import evaluate, examples, inputs
from models import Options, get_model_meta
from models.pplx import adapter


def run(data, subset, output, decide):
    meta = get_model_meta("pplx")
    return evaluate(
        adapter(decide), examples(inputs(meta, subset, data)), output, batches=meta.batch_sizes(subset)
    )


if __name__ == "__main__":
    meta = get_model_meta("pplx")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--subset", required=True, choices=meta.subsets)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = inputs(meta, args.subset, args.data)
    with meta.load_model(Options(args.subset)) as model:
        evaluate(model, examples(paths), args.output, batches=meta.batch_sizes(args.subset))
