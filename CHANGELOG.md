# Changelog

## Unreleased

- Expanded [razvilka](benchmarks/razvilka/) to 9,368 examples across 62 tasks with separate Short text, Long text and Image evaluations. Added [per-item predictions](benchmarks/razvilka/results/) for Perplexity Decider v1.3, NVIDIA Nemotron 3.5 Decision 8B and Jina Decision v1.
- Added a shared [Model interface](benchmarks/razvilka/models/) and [evaluation CLI](benchmarks/razvilka/#run-a-model). The [Short text notebook](benchmarks/razvilka/run_razvilka.ipynb) shows how to run a registered model and test a custom adapter.
- Added [four-model vLLM measurement scripts](benchmarks/razvilka/measurements/) for accuracy and H100 latency on razvilka short.

## 2026-11-28 · FRIDA V2

- The V2 release adds text and image retrieval with [FRIDA-Embeddings V2](embeddings/v2/inference/) and structured decisions over text and images with [FRIDA-Decisions V2](decisions/v2/inference/). [Decisions 0.5.0](https://github.com/ai-forever/FRIDA/releases/tag/decisions-v0.5.0) includes the V1 SDK and both generations of the vLLM plugin.
- The repository now groups code and documentation by project. The [FRIDA-Decisions V1 package](decisions/v1/) lives in `decisions/v1/`. The Python import is still `frida_decisions`.
- The [FRIDA-Embeddings guide](embeddings/) covers the original FRIDA encoder and the V2 inference integrations.

## 2026-10-06 · FRIDA-Decisions 0.4.0

Added the MLX backend for Apple Silicon. [Release tag](https://github.com/ai-forever/FRIDA/tree/v0.4.0)

## 2026-10-04 · FRIDA-Decisions 0.3.0

Added asynchronous inference with `AsyncJudge` and `VllmJudge`. [Release tag](https://github.com/ai-forever/FRIDA/tree/v0.3.0)

## 2026-10-02 · FRIDA-Decisions 0.2.0

Added the vLLM backend for serving concurrent requests on GPU. [Release tag](https://github.com/ai-forever/FRIDA/tree/v0.2.0)

## 2026-10-02 · FRIDA-Decisions 0.1.x

The initial release included PyTorch inference, an int8 ONNX CPU backend and the razvilka evaluation. Version 0.1.1 added float16 support for GPUs without native bfloat16. [0.1.0](https://github.com/ai-forever/FRIDA/tree/v0.1.0) · [0.1.1](https://github.com/ai-forever/FRIDA/tree/v0.1.1)
