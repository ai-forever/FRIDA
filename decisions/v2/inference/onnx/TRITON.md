# FRIDA-Decisions V2 on Triton

Each package contains one ONNX graph for the visual encoder, decoder and candidate readout. The client handles tokenization, image resizing and normalization, and formats the candidate scores into answers.

## Export

Already have a package containing `models/` and `client/`? Skip to [Run on Triton](#run-on-triton). To export an official BF16 checkpoint, run these commands from the exporter directory in the source repository.

```bash
python -m pip install -r requirements-export.txt
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --output ./bf16 --triton
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --output ./int8 --precision int8 --triton
```

The GPU profiles use 16-bit projections and residuals, FP32 reductions and delta state, and an FP32 readout. Both model sizes prefill an eligible long shared context once per request. Each option starts from the saved attention keys and values, convolution state and delta state. The parallel shared-prefix path requires one common root of at least 512 tokens and bounded suffix padding.

### 1.8B BF16 with a 10 GB device budget

Use the following command to build a single-instance package for a memory-constrained GPU.

```bash
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --output ./bf16-low-memory --triton --low-memory
```

The client uses the same 32,768-position budget for the complete request, including image tokens, questions, candidates and formatting allowances. The streamed path processes at most 8,192 tokens per block by default and saves the root and question states within each layer. The parallel path requires at most 16,384 packed tokens, 64 candidates and 16,384 padded path positions. Each path includes its ancestors up to the readout, excluding a cached shared root when eligible. The six input tensors and output scores use the same format as the ordinary GPU profile.

Use `--block-size` with `--low-memory` to set the streamed block limit at export time. It accepts multiples of 256 from 256 through 32,768 tokens. For example, to combine up to 64 chunks per block, run

```bash
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-1.8B --output ./bf16-16k --triton --low-memory --block-size 16384
```

Changing the block size does not change the parallel path, request budget or CUDA arena limit. Larger blocks can increase peak memory. A valid block size does not guarantee that the model will fit a specific device.

Serve one instance on logical CUDA device 0 with one request in flight. The exported config sets a 7.5 GiB CUDA arena limit, disables memory patterns and releases unused arena allocations after each request. Total device use also includes the CUDA context, Triton buffers and allocations outside the arena. Qualification used an H100 with 8,998 MiB free before starting Triton. Verify the target A800 partition with its deployed server version before setting concurrency.

After starting the server and installing the client dependencies below, run the bundled smoke test from the package root. Monitor memory on the allocated device from before model loading through the last short request. Use a dedicated test instance for the large image payload.

```bash
python client/smoke_32k.py --url localhost:8000 --images 16
```

The test checks the client limit, repeated 32k requests, a 25-option request, finite scores and the return to a short request. Omit `--images` for text only. The reported HTTP times exclude encoding. The script does not reserve GPU memory or enforce a process-wide limit.

### 28B BF16

```bash
python export_onnx.py --model ai-forever/FRIDA-Decisions-V2-28B-A2.5B --output ./moe --triton
```

The exporter builds the 32 decoder layers with native BF16 routed experts and stages intermediate tensors under the output parent. All learned vision parameters come from this same checkpoint.

The 28B exporter interleaves each expert's gate and up rows. By default it runs the eight selected experts separately inside a native ORT kernel and sums their weighted outputs in FP32. Repeated H100 requests produced identical logits on the repeatability fixtures. Use `--moe-reduction fused` to export the faster native top-8 reduction. Its summation can vary between identical requests, even with fixed tactic selection. Both modes use the same BF16 weights. H100 qualification covers quality, serial latency and peak device memory. V100 and A100 remain untested.

## Run on Triton

Use the `models/` directory of the desired precision as the Triton model repository. Keep `1/model.onnx` and `1/model.onnx_data` together under `models/frida_decisions_v2/`. The exporter writes a native `onnxruntime` config with a single instance, `KIND_CPU` for the CPU packages or `KIND_GPU` for the 16-bit profiles. The tested GPU stack is Triton 2.75.0 with ONNX Runtime 1.31.1, opset 23 Attention, and the CUDA implementations of CausalConvWithState, LinearAttention and (for 28B) MoE. The H100 28B timing run set `ORT_FORCE_DETERMINISTIC_MOE=1` in the server environment to avoid benchmarking GEMM tactics on the first request of each size.

From the package root, start Triton:

```bash
tritonserver --model-repository="$PWD/models"
```

For the tested 28B H100 configuration, select the same GEMM tactics as the benchmark.

```bash
ORT_FORCE_DETERMINISTIC_MOE=1 tritonserver --model-repository="$PWD/models"
```

In another terminal, from the same package root:

```bash
python -m pip install 'tritonclient[http]==2.75.0' numpy==2.5.5 Pillow==13.0.0 tokenizers==0.23.3
cat > request.json <<'JSON'
{"state":"The order arrived yesterday.","questions":{"delivered":{"type":"noul","instructions":"Was the order delivered?"}}}
JSON
python client/triton_client.py --url localhost:8000 < request.json
```

For images, add `"images": ["<base64 image bytes>", ...]` to the same JSON object. The client makes one HTTP inference call for all images, questions and candidates. `--timeout` sets the HTTP read timeout in seconds.

## Run a CPU package directly with ONNX Runtime

```bash
python -m pip install onnxruntime==1.31.1 numpy==2.5.5 Pillow==13.0.0 tokenizers==0.23.3
python client/triton_client.py --onnx models/frida_decisions_v2/1/model.onnx < request.json
```

## Tensor interface

`RequestEncoder.encode(request)` returns the input tensors and the question metadata for `decode(questions, logits)`. Applications using gRPC or another ONNX Runtime binding can pass the same tensors. Each inference call processes one complete request. The tokenizer and image processor settings ship in `client/`.

| Tensor | Type and shape | Meaning |
|---|---|---|
| `input_ids` | INT64 [T] | Root tokens, then each question followed by its options in input order |
| `position_ids` | INT64 [T, 3] | Temporal, height and width rotary coordinates for each token, with each branch continuing from its parent |
| `chunks` | INT64 [C, 4] | Each row gives the start and exclusive end in the token array, the parent cache to read and the cache to save. Chunks contain 1–256 tokens. Parent 0 continues, 1 restores the root and 2 restores the question. Save 0 keeps the checkpoints, 1 saves the root and 2 saves the question. |
| `readout_steps` | INT64 [N] | Zero-based index of the last chunk of each candidate |
| `image_layout` | INT64 [M, 5] | Per image, the first patch row, first visual token index, and temporal, height and width grid sizes |
| `pixel_values` | FP32 [P, 1536] | Image patches concatenated in request order. For text only, send shapes [0, 1536] and [0, 5] for the two image inputs. |
| `candidate_logits` (output) | FP32 [N] | One raw score per candidate in question and option order |

The client applies the release limit of 32,768 positions across the packed request. All caches are local to the call.
