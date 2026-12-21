"""Set RAZVILKA_DATA to the released data/ directory to test saved predictions offline."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import razvilka_eval as rz
from evaluate import evaluate, examples, inputs
from models import BatchModel, get_model, get_model_meta


@unittest.skipUnless(os.environ.get("RAZVILKA_DATA"), "set RAZVILKA_DATA for the full release check")
class ReplayTests(unittest.TestCase):
    def test_replay(self):
        """Check the evaluator and plans independently of the model backends."""
        data = Path(os.environ["RAZVILKA_DATA"])
        index = json.loads((ROOT / "results/index.json").read_text(encoding="utf-8"))
        for subset in index["configurations"]:
            sources = {}
            for entry in index["models"]:
                if subset not in entry["results"]:
                    continue
                result = entry["results"][subset]
                key = result["predictions"].split("/")[0]
                meta = get_model_meta(key)
                ordered = meta.ordered_short and subset == "default"
                source = (ordered, meta.short_jsonl and subset == "default")
                if source not in sources:
                    rows = []
                    for row in examples(inputs(meta, subset, data), ordered):
                        # No image bytes are needed to replay a saved label.
                        rows.append({k: row[k] for k in ("id", "request", "gold", "type", "task")})
                    sources[source] = rows
                with self.subTest(model=key, subset=subset), tempfile.TemporaryDirectory() as folder:
                    output = Path(folder) / "replay.jsonl"
                    with (ROOT / "results" / result["predictions"]).open(encoding="utf-8") as f:
                        saved = {r["id"]: r["prediction"] for r in map(json.loads, f)}
                    model = BatchModel.single(lambda req: saved[req["id"]])
                    counts = evaluate(
                        model,
                        sources[source],
                        output,
                        batches=meta.batch_sizes(subset),
                        expected=result["total"],
                    )
                    for name in ("correct", "answered", "total"):
                        self.assertEqual(counts[name], result[name])
                    # Older files may encode a boolean or ordinal as a JSON primitive.
                    # Compare every canonical option key against the standalone scorer.
                    reference = rz.score(saved, sources[source])
                    self.assertEqual(reference["invalid"], 0)
                    with output.open(encoding="utf-8") as f:
                        for actual, expected in zip(map(json.loads, f), reference["items"], strict=True):
                            self.assertEqual(
                                actual, {"id": expected["id"], "prediction": expected["predicted"]}
                            )
                    if key == "lexical_idf":
                        fresh = Path(folder) / "fresh.jsonl"
                        with get_model(key) as baseline:
                            evaluate(baseline, sources[source], fresh, batches=meta.batch_sizes(subset))
                        self.assertEqual(output.read_bytes(), fresh.read_bytes())
