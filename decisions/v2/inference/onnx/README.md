# FRIDA-Decisions V2 on ONNX Runtime

## Run the 1.8B CPU model

Use the [mixed INT8 package](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B/tree/main/onnx) for text and images. Run from this directory on Linux with Python 3.12. The CPU client needs neither PyTorch nor Triton.

```bash
python -m pip install -r requirements.txt
```

```python
from frida_onnx import OnnxJudge

judge = OnnxJudge.from_pretrained("ai-forever/FRIDA-Decisions-V2-1.8B", threads=4)
answers = judge({
    "state": "The sky is blue.",
    "questions": {
        "color": {"type": "choice", "instructions": "Pick the sky color.",
                  "criteria": {"blue": "blue", "red": "red"}},
        "is_blue": {"type": "noul", "instructions": "Is the sky blue?"},
    },
})
print(answers["color"]["choice"], answers["is_blue"]["noul"])
```

The first call downloads about 3.9 GB. It selects only `onnx/model.onnx`, `onnx/model.onnx_data`, `config.json`, `preprocessor_config.json` and `tokenizer.json`. Keep the graph and its external weights together. Reuse the judge for subsequent requests. Use `local_files_only=True` with a populated cache, or pass a local snapshot directory to `from_pretrained`. The client also accepts a directory produced by the CPU export below.

For images, add a top-level `images` list of base64 strings. The client supports `choice`, `noul`, `score` and `ranking`. Each question ID maps directly to its result. The request budget of 32,768 positions covers text, images, questions, candidates and formatting. Validate close scores and thresholds on your workload. The V1 SDK uses a different tensor interface.

## Export your own package

Start with the public BF16 checkpoint. The exporter reads safetensors directly, including the trained image encoder and decision head. It does not import Python code from the model repository. It creates temporary layer files beside the requested output and removes them on exit. No separate FP32 download is needed.

### Install and export

Run from this directory on Linux with Python 3.12. Export uses CPU even for a GPU target. Allow space for the Hugging Face cache, temporary weights and final package at the same time. For 28B the source weights alone occupy about 56 GB.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-export.txt
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --precision int8 --output ./cpu
```

This writes `model.onnx`, `model.onnx_data`, `client/`, `export.json`, `LICENSE` and a short README. Keep the two model files together. Use a new directory for each export.

In a separate CPU inference environment, run the following from the exporter directory.

```bash
python -m pip install -r requirements.txt
echo '{"state":"The order arrived yesterday.","questions":{"delivered":{"type":"noul","instructions":"Was the order delivered?"}}}' > request.json
python cpu/client/triton_client.py --onnx cpu/model.onnx < request.json
```

For GPU serving with the native Triton ONNX Runtime backend, add `--triton`. It moves the graph and external weights under `models/frida_decisions_v2/1/` and adds `config.pbtxt`. The client still prepares all six input tensors. See [server setup and the 32k smoke test](TRITON.md).

```bash
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --output ./gpu --triton --low-memory
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-28B-A2.5B --output ./moe --triton
```

## Choose a profile

| Model | Target | Arguments |
|---|---|---|
| 1.8B | CPU | `--precision int8` for mixed INT8 or `--precision fp32` |
| 1.8B | CUDA | `--precision bf16` (default) or `--precision fp16` |
| 1.8B | CUDA with limited memory | `--low-memory`, optionally `--block-size 16384` |
| 28B-A2.5B | CUDA | BF16 with stable expert summation by default |

Mixed INT8 quantizes 84 decoder projections per token and keeps vision, down projections, recurrent state and readout in FP32. Low-memory BF16 uses 8,192-token blocks by default. The whole request, including images and alternatives, is limited to 32,768 positions. Block size affects temporary memory and can change rounding. Test on your own GPU and runtime before selecting concurrency.

The models use ONNX Runtime operators including `com.microsoft::LinearAttention`. The Triton GPU tests used ONNX Runtime 1.31.1 and Triton 2.75.0 on H100. For direct GPU execution use a matching ONNX Runtime GPU installation with CUDA and the exported client. Generic ONNX consumers may lack these operators.

## Why 28B has two summation modes

For each token the router selects eight of 256 routed experts. The default `stable` graph computes their contributions separately and sums the weighted outputs in FP32 before casting back to BF16. Use it for repeatable scoring. `--moe-reduction fused` uses the faster native top-eight operation. Its accumulation order can vary and change close rankings even on identical requests. The two modes use the same trained weights. On the tested H100 stack, set `ORT_FORCE_DETERMINISTIC_MOE=1` before starting the server for either mode. This fixes kernel selection but does not make fused accumulation repeatable. Repeatability on one setup does not guarantee identical scores in PyTorch or on other GPUs.

## Sources and offline export

The exporter pins the [1.8B release](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B/tree/30dc5a7fe217d9b11a61866059c0d059ecb7cd38), [28B release](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-28B-A2.5B/tree/877bbc0d3d4250ffcd848b997de628fd3e8fa6b1) and a [vision graph template](https://huggingface.co/onnx-community/Qwen3.5-2B-ONNX-OPT/blob/ed446636739bf426e73c5a00714fd8e010d36c21/onnx/vision_encoder.onnx). Only the template graph is downloaded from ONNX Community. Its SHA-256 is checked before use. The 28B export needs no 1.8B weights.

Use `--local-files-only` for a populated Hugging Face cache. Alternatively, supply a local snapshot with its original directory structure and the template file.

```bash
python export_onnx.py --model ./checkpoint --vision-template ./vision_encoder.onnx --local-files-only --output ./offline --triton
```
