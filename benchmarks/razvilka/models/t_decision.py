"""T-Decision releases. Keep the serial Short protocol and concurrent Long/Image protocol."""

import asyncio
import importlib.util
import shlex
from contextlib import contextmanager

from .base import ALL, BatchModel, ModelMeta, Options
from .http import async_adapter, local_batches


def serve(meta, short_text):
    model = meta.snapshot(Options())
    repo = meta.name
    options = (
        [
            "--max-num-batched-tokens",
            "49152",
            "--no-enable-chunked-prefill",
            "--max-num-seqs",
            "8",
            "--limit-mm-per-prompt",
            '{"image":0,"video":0}',
        ]
        if short_text
        else [
            "--max-num-batched-tokens",
            "8192",
            "--max-num-seqs",
            "12",
            "--limit-mm-per-prompt",
            '{"image":2,"video":0}',
        ]
    )
    print(
        shlex.join(
            [
                "vllm",
                "serve",
                str(model),
                "--served-model-name",
                repo,
                "--dtype",
                "bfloat16",
                "--enforce-eager",
                "--no-enable-prefix-caching",
                "--max-model-len",
                "32768",
                "--logprobs-mode",
                "raw_logprobs",
                *options,
            ]
        )
    )


@contextmanager
def load(meta, options):
    model = meta.snapshot(options)
    repo = meta.name
    spec = importlib.util.spec_from_file_location("tdecision_adapter", model / "src/tdecision_adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    client = adapter.TDecisionClient(
        url=options.url or "http://127.0.0.1:8000", model_path=str(model), backend="vllm"
    )

    def check():
        if client.model != repo:
            raise ValueError(f"Expected {repo} to be served, found {client.model}")

    if options.subset == "default":
        try:
            check()

            def predict(item):
                request = item["request"]
                (qid,) = request["questions"]
                return client.decide(request)["answers"][qid]

            yield BatchModel.single(predict)
        finally:
            client.close()
    else:
        with asyncio.Runner() as runner:
            try:
                check()
                yield async_adapter(runner, client)
            finally:
                runner.run(client.aclose())


MODELS = [
    ModelMeta(
        "t_decision_0_8b",
        "t-tech/T-Decision-1-0.8B",
        "5dc30f6f882da2d23cbadf9c26169d7f1594e27b",
        ALL,
        load,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "t_decision_2b",
        "t-tech/T-Decision-1-2B",
        "e950b63d2acc2a1bb91702fa24ea82594d1f743f",
        ALL,
        load,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "t_decision_4b",
        "t-tech/T-Decision-1-4B",
        "c3312e62e5b1d0a1b6cf06bee56eb5cbacd4ca6a",
        ALL,
        load,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "t_decision_9b",
        "t-tech/T-Decision-1-9B",
        "a034d52dd1010cdbb832b83f3d8e8332d4025b38",
        ALL,
        load,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "t_decision_27b",
        "t-tech/T-Decision-1-27B",
        "26e77203b657719967000fe6682bac465559cf6d",
        ALL,
        load,
        local_batches,
        ordered_short=True,
    ),
]
