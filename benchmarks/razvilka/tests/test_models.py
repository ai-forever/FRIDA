"""Offline contract tests. No weights, inference dependencies or credentials required."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import COUNTS, evaluate, predict_rows, run
from models import MODEL_REGISTRY, BatchModel, Options, get_model, get_model_meta
from models.decision import payload, validate
from models.http import async_adapter, request_for
from models.ru_decision import prepare


def item(name="a", kind="choice", gold="b"):
    criteria = {"b": "B", "a": "A"}
    if kind == "score":
        criteria = ["bad", "good"]
    if kind == "noul":
        criteria = {}
    q = dict(type=kind, instructions="Choose", criteria=criteria)
    return dict(
        id=name,
        gold=gold,
        type=kind,
        task="demo",
        source_row=100,
        request=dict(state="B", questions={"q": q}),
    )


class RegistryTests(unittest.TestCase):
    def test_published_runs(self):
        index = json.loads((ROOT / "results/index.json").read_text(encoding="utf-8"))
        keys = set()
        for row in index["models"]:
            (key,) = {v["predictions"].split("/")[0] for v in row["results"].values()}
            meta = get_model_meta(key)
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertEqual((meta.name, meta.revision), (row["model"], row["revision"]))
            self.assertLessEqual(set(row["results"]), set(meta.subsets))
            for subset, result in row["results"].items():
                self.assertEqual(COUNTS[subset], result["total"])
                plan = meta.batch_sizes(subset)
                if isinstance(plan, int):
                    self.assertGreater(plan, 0)
                else:
                    self.assertTrue(all(size > 0 for size in plan))
                    self.assertEqual(sum(plan), result["total"])
                self.assertTrue((ROOT / "results" / result["inference"]).is_file())
        self.assertLessEqual(keys, set(MODEL_REGISTRY))
        for key, meta in MODEL_REGISTRY.items():
            self.assertEqual(key, meta.key)
            self.assertTrue(meta.subsets)
            self.assertLessEqual(set(meta.subsets), set(COUNTS))

    def test_guard_before_loading(self):
        for key in ["jina", "nemotron", "clef"]:
            with self.assertRaisesRegex(ValueError, "supports"):
                get_model(key, subset="image")
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            get_model("typo")
        with self.assertRaisesRegex(ValueError, "OpenRouter"):
            get_model("qwen_35b", url="http://localhost:8000")
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "short-test.parquet").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Different release"):
                run(get_model_meta("jina"), Options(), data, data / "out.jsonl")
            with self.assertRaisesRegex(ValueError, "vision shards"):
                run(get_model_meta("pplx"), Options("image"), data, data / "out.jsonl")

    def test_no_dependencies(self):
        import subprocess

        lines = subprocess.check_output(
            [sys.executable, "-S", str(ROOT / "evaluate.py"), "--list"], text=True
        )
        self.assertEqual({line.split()[0] for line in lines.splitlines()}, set(MODEL_REGISTRY))


class EvaluatorTests(unittest.TestCase):
    def test_plain_model_and_denominator(self):
        rows = [
            item(),
            item("r", "ranking", "a"),
            item("s", "score", 1),
            item("n", "noul", False),
            item("miss"),
            item("skip"),
        ]

        class Fake:
            def predict(self, requests):
                for req in requests:
                    if set(req) != {"id", "request", "type", "images"}:
                        raise AssertionError("Leaked labels or metadata")
                    yield {
                        "a": "b",
                        "r": {"a": 1, "b": 1},
                        "s": [0.2, 0.8],
                        "n": 0.5,
                        "miss": {"type": "refusal"},
                        "skip": None,
                    }[req["id"]]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.jsonl"
            stats = evaluate(Fake(), rows, path, batches=[2, 4])
            self.assertEqual(stats, dict(correct=4, answered=4, total=6, accuracy=4 / 6))
            self.assertEqual(
                [json.loads(l)["prediction"] for l in path.read_text().splitlines()],
                ["b", "a", "1", "false", None, None],
            )
            with self.assertRaises(FileExistsError):
                evaluate(Fake(), rows, path)

    def test_invalid_predictions_and_batches(self):
        model = BatchModel.single(lambda _: "a")
        for plan in [0, [0], [1], [3]]:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                list(predict_rows(model, [item(), item("b")], plan))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(predict_rows(model, [item(), item()]))
        for output in [[], ["a", "b"], ["z"], [{"a": float("nan")}]]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                list(predict_rows(BatchModel(lambda _: output), [item()]))

    def test_ranking_and_images(self):
        row = item(kind="ranking")
        row["images"] = [dict(bytes=b"img", path="test.png")]
        qid, request = request_for(row)
        self.assertEqual(request["images"], ["data:image/png;base64,aW1n"])
        self.assertEqual(request["questions"][qid]["type"], "choice")
        self.assertEqual(list(payload(row)["questions"][qid]["criteria"]), ["b", "a"])
        self.assertEqual(row["request"]["questions"][qid]["type"], "ranking")
        self.assertEqual(prepare(item(kind="noul"))["labels"], ["yes", "no"])
        with self.assertRaisesRegex(ValueError, "invalid probabilities"):
            validate(row, {"probabilities": {"a": 0.8}})

    def test_concurrent_client_preserves_order(self):
        class Client:
            async def adecide(self, request):
                if request["state"] == "B":
                    await asyncio.sleep(0.001)
                return {"answers": {"q": request["state"].lower()}}

        rows = [item(), item("other")]
        rows[1]["request"]["state"] = "A"
        with asyncio.Runner() as runner:
            model = async_adapter(runner, Client())
            self.assertEqual([key for _, _, key in predict_rows(model, rows, 2)], ["b", "a"])

    def test_native_loader_with_local_checkpoint(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock

        engine = Mock()
        engine.eval.return_value.to.return_value = engine
        engine.predict_decisions.return_value = {
            "q": {"type": "choice", "probabilities": {"b": 1.0, "a": 0.0}}
        }
        transformers = SimpleNamespace(AutoTokenizer=Mock(), AutoModelForDecision=Mock())
        transformers.AutoModelForDecision.from_pretrained.return_value = engine
        torch = SimpleNamespace(bfloat16="bf16", inference_mode=nullcontext)
        with patch.dict(sys.modules, torch=torch, transformers=transformers):
            with get_model("nemotron", checkpoint=ROOT) as model:
                self.assertEqual(list(predict_rows(model, [item(kind="ranking")]))[0][2], "b")
        self.assertEqual(engine.predict_decisions.call_args.args[0]["questions"]["q"]["type"], "choice")


if __name__ == "__main__":
    unittest.main()
