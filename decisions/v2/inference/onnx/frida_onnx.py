"""Run the FRIDA-Decisions V2 1.8B mixed INT8 graph on CPU."""

from pathlib import Path

from triton_client import RequestEncoder, decode


MODEL_ID = "ai-forever/FRIDA-Decisions-V2-1.8B"
ASSETS = ("config.json", "preprocessor_config.json", "tokenizer.json")
FILES = (*ASSETS, "onnx/model.onnx", "onnx/model.onnx_data")


class OnnxJudge:
    """Load one CPU session and reuse it across text and image requests."""

    def __init__(self, path, *, threads=4):
        import onnxruntime as ort

        root = Path(path)
        # A Hub snapshot shares tokenizer assets with the BF16 release.
        # A local export includes its own client directory.
        if (root / "onnx/model.onnx").is_file():
            assets, graph = root, root / "onnx/model.onnx"
        else:
            assets, graph = root / "client", root / "model.onnx"
        for file in (graph, graph.with_name("model.onnx_data"), *(assets / name for name in ASSETS)):
            if not file.is_file():
                raise FileNotFoundError(f"Incomplete FRIDA-Decisions V2 CPU package. Missing {file}")
        self.encoder = RequestEncoder(assets)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )

    @classmethod
    def from_pretrained(cls, model=MODEL_ID, *, threads=4, revision=None, local_files_only=False):
        """Use a local directory or download just the graph, weights and three assets."""
        if Path(model).is_dir():
            return cls(model, threads=threads)

        from huggingface_hub import snapshot_download

        folder = snapshot_download(
            repo_id=str(model),
            revision=revision,
            allow_patterns=list(FILES),
            local_files_only=local_files_only,
        )
        return cls(folder, threads=threads)

    def __call__(self, request):
        feeds, groups = self.encoder.encode(request)
        scores = self.session.run(["candidate_logits"], feeds)[0]
        return decode(groups, scores)
