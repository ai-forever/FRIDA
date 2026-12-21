"""Preserve historical command lines and trace formats on the shared Model interface."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate, examples
from models import Options, get_model_meta


def main(key, subset=None):
    meta = get_model_meta(key)
    t_decision = key.startswith("t_decision_")
    parser = argparse.ArgumentParser(description=f"Evaluate {meta.name}")
    parser.add_argument("--data", nargs="+", type=Path, required=not t_decision)
    parser.add_argument("--output", type=Path, required=not t_decision)
    parser.add_argument("--url")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--model", help="FRIDA served model name")
    if t_decision:
        parser.add_argument("--short-text", action="store_true")
        parser.add_argument("--serve-command", action="store_true")
    args = parser.parse_args()
    if t_decision:
        from models.t_decision import serve

        if args.serve_command:
            return serve(meta, args.short_text)
        if not args.data or not args.output:
            parser.error("--data and --output are required for inference")
        subset = "default" if args.short_text else "long_text"
    if subset is None:
        # The original multi-subset commands use one wire protocol for every subset.
        subset = "default"
    options = Options(subset, args.model_dir, args.url, args.device, args.model)
    trace = meta.ordered_short or key == "startlux_4b" or (meta.hosted and "image" in meta.subsets)
    if t_decision:
        trace = not args.short_text
    items = examples(args.data, meta.ordered_short and subset == "default")
    with meta.load_model(options) as model:
        stats = evaluate(model, items, args.output, batches=meta.batch_sizes(subset), trace=trace)
    if trace or t_decision:
        inputs = []
        for path in args.data:
            with path.open("rb") as f:
                inputs.append(dict(file=path.name, sha256=hashlib.file_digest(f, "sha256").hexdigest()))
        stats.update(model=meta.name, revision=meta.revision, inputs=inputs)
        if key == "startlux_4b":
            from models.http import PLUGIN

            stats["plugin_revision"] = PLUGIN
        args.output.with_suffix(".summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
