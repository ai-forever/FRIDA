"""Evaluate KnowLine-31B-Gen2 on a released Short text or Long text file."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_rows import examples, rz

MODEL = "PelaAI/KnowLine-31B-Gen2"
REVISION = "fd99a9ed2255d8a67dd47a44cc429e638f611593"


class PendingLogprobs(Exception):
    def __init__(self, text, ids):
        self.prompt = {"prompt": text}
        self.ids = ids


class LabelLogprobs:
    result = None

    def score(self, text, media, ids):
        if media:
            raise ValueError("This runner expects a text subset")
        if self.result is None:
            raise PendingLogprobs(text, ids)
        return self.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE"] = "0"
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = Path(snapshot_download(MODEL, revision=REVISION))
    sys.path.insert(0, str(model))
    from knowline_layout import Layout
    from knowline_server import KnowLine

    engine = LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=2, max_model_len=131072,
                 gpu_memory_utilization=0.92, enforce_eager=True, max_num_seqs=8,
                 limit_mm_per_prompt={"image": 2, "video": 0}, enable_prefix_caching=False, max_logprobs=256)
    backend = LabelLogprobs()
    front = KnowLine(AutoTokenizer.from_pretrained(model), backend, workers=1,
                     temperatures=json.loads((model / "temperatures.json").read_text()),
                     layout=Layout(read_twice=True, twice_max_tokens=3000))
    with args.output.open("x", encoding="utf-8") as sink:
        from itertools import islice
        rows = examples(args.data)
        while batch := list(islice(rows, 8)):
            pending = []
            for item in batch:
                if item.get("images"):
                    raise ValueError("Select Short text or Long text")
                qid, question = rz.question(item)
                if question["type"] == "ranking":
                    question = dict(question, type="choice")
                state = item["request"]["state"]
                questions = {qid: question}
                backend.result = None
                try:
                    front.run(state, questions, {})
                except PendingLogprobs as query:
                    pending.append((item, state, questions, qid, query))
                except ValueError as exc:
                    if "too many options" not in str(exc):
                        raise
                    sink.write(json.dumps({"id": item["id"], "prediction": None}) + "\n")
            if pending:
                params = [SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=q.ids)
                          for _, _, _, _, q in pending]
                outputs = engine.generate([q.prompt for _, _, _, _, q in pending], params, use_tqdm=False)
                for (item, state, questions, qid, q), result in zip(pending, outputs, strict=True):
                    scores = result.outputs[0].logprobs[0]
                    backend.result = ([scores[k].logprob for k in q.ids], len(result.prompt_token_ids))
                    answers, _ = front.run(state, questions, {})
                    prediction = rz.decide(item, answers[qid])
                    sink.write(json.dumps({"id": item["id"], "prediction": prediction}) + "\n")


if __name__ == "__main__":
    main()
