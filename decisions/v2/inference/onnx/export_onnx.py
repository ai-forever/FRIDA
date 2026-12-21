"""Export an official FRIDA-Decisions V2 checkpoint to ONNX or a Triton repository."""

import argparse
import json
import tempfile
from pathlib import Path


DENSE = "ai-forever/FRIDA-Decisions-V2-1.8B"
MOE = "ai-forever/FRIDA-Decisions-V2-28B-A2.5B"
REVISIONS = {
    DENSE: "30dc5a7fe217d9b11a61866059c0d059ecb7cd38",
    MOE: "877bbc0d3d4250ffcd848b997de628fd3e8fa6b1",
}
SCHEMA_REPO = "onnx-community/Qwen3.5-2B-ONNX-OPT"
SCHEMA_REVISION = "ed446636739bf426e73c5a00714fd8e010d36c21"
FILES = [
    "config.json", "model.safetensors.index.json", "weights/*.safetensors",
    "tokenizer.json", "preprocessor_config.json", "base/preprocessor_config.json",
    "decision.json", "decision_template.jinja", "LICENSE",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Official Hugging Face model ID or local snapshot directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the exported package")
    parser.add_argument("--precision", choices=("bf16", "fp16", "int8", "fp32"), default="bf16",
                        help="GPU bf16 (default) or fp16, CPU mixed int8 or fp32")
    parser.add_argument("--triton", action="store_true", help="Write a native Triton ONNX Runtime repository")
    parser.add_argument("--low-memory", action="store_true", help="Use the memory-constrained 1.8B BF16 graph")
    parser.add_argument("--block-size", type=int, help="Streamed tokens per block with --low-memory (default 8192)")
    parser.add_argument("--moe-reduction", choices=("stable", "fused"),
                        help="28B only. Repeatable FP32 expert sum (stable, default) or faster fused sum")
    parser.add_argument("--vision-template", type=Path, help="Local copy of the pinned vision_encoder.onnx schema")
    parser.add_argument("--local-files-only", action="store_true", help="Disable downloads and use local files or cache")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    model = args.model
    if model not in REVISIONS:
        config = Path(model) / "config.json"
        if not config.is_file():
            parser.error(f"Expected {DENSE}, {MOE} or a local checkpoint with config.json")
        text = json.loads(config.read_text())["backbone_config"]["text_config"]
        model = MOE if text.get("num_experts") else DENSE
    args.moe = model == MOE
    if args.moe and args.precision != "bf16":
        parser.error("28B supports only --precision bf16")
    if args.moe_reduction and not args.moe:
        parser.error("--moe-reduction applies only to 28B")
    if args.low_memory and (args.moe or args.precision != "bf16"):
        parser.error("--low-memory requires 1.8B and --precision bf16")
    if args.block_size is not None:
        from optimize_gpu import resolve_block_size

        try:
            resolve_block_size(args.low_memory, args.block_size)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def sources(args):
    import hashlib
    from huggingface_hub import hf_hub_download, snapshot_download
    from vision import SCHEMA_SHA

    template = args.vision_template or Path(hf_hub_download(
        SCHEMA_REPO, "onnx/vision_encoder.onnx", revision=SCHEMA_REVISION,
        local_files_only=args.local_files_only,
    ))
    if hashlib.sha256(template.read_bytes()).hexdigest() != SCHEMA_SHA:
        raise ValueError("Unexpected vision template SHA-256")
    if args.model in REVISIONS:
        return Path(snapshot_download(
            args.model, revision=REVISIONS[args.model], allow_patterns=FILES,
            local_files_only=args.local_files_only,
        )), template
    return Path(args.model), template


def main(argv=None):
    args = parse_args(argv)
    checkpoint, template = sources(args)
    import torch
    from optimize_gpu import resolve_block_size

    torch.set_num_threads(4)
    device = "cpu" if args.precision in ("int8", "fp32") else "cuda"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        package = work / "package"
        if args.moe:
            import build_moe

            build_moe.build(checkpoint, template, package, work / "layers", args.moe_reduction or "stable")
        else:
            import build
            import triton_export
            import vision

            vision.build(checkpoint, template, work / "vision")
            source = work / "layers"
            build.build(checkpoint, work / "vision", source)
            if args.precision == "int8":
                import quantize

                quantize.build(source, work / "int8", keep_down=True)
                source = work / "int8"
            gpu = args.precision if args.precision in ("bf16", "fp16") else None
            triton_export.export(source, package, gpu, low_memory=args.low_memory, block_size=args.block_size)
        if not args.triton:
            model = package / "models/frida_decisions_v2/1"
            flat = work / "onnx"
            model.rename(flat)
            for name in ("client", "LICENSE"):
                (package / name).rename(flat / name)
            package = flat
            (package / "README.md").write_text(
                f"# FRIDA-Decisions V2 ONNX ({args.precision})\n\n"
                "Keep model.onnx and model.onnx_data together. Run from this directory.\n\n"
                f"```bash\npython client/triton_client.py --onnx model.onnx --device {device} < request.json\n```\n"
            )
        settings = {
            "model": args.model if args.model in REVISIONS else "local",
            "revision": REVISIONS.get(args.model),
            "vision_template_revision": SCHEMA_REVISION,
            "precision": args.precision,
            "device": device,
            "triton": args.triton,
            "low_memory": args.low_memory,
            "block_size": resolve_block_size(args.low_memory, args.block_size),
            "moe_reduction": (args.moe_reduction or "stable") if args.moe else None,
        }
        (package / "export.json").write_text(json.dumps(settings, indent=2) + "\n")
        package.rename(args.output)
    print(f"Exported {args.precision} to {args.output}")


if __name__ == "__main__":
    main()
