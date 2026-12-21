"""Check wire formats and backend lifetimes without any external requests."""

import json
import sys
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import predict_rows
from measurements.short_protocol import measure
from models import get_model, get_model_meta


def example():
    return dict(
        id="1",
        type="ranking",
        gold="b",
        request={
            "state": "B",
            "questions": {"q": dict(type="ranking", instructions="Choose", criteria={"b": "B", "a": "A"})},
        },
    )


class Server:
    def __init__(self, **kwargs):
        self.closed = False
        self.calls = []

    async def get(self, route):
        info = {"data": [{"id": "frida-18"}, {"id": "frida-28"}, {"id": "clef"}, {"id": "clef-flash"}]}
        if route == "/health":
            info = {"model": get_model_meta("startlux_4b").revision, "kind": "instant"}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: info)

    async def post(self, route, json):
        self.calls.append((route, json))
        result = {
            "answers": {"q": {"type": "choice", "probabilities": {"a": 0.1, "b": 0.9}}},
            "usage": {"input_tokens": 10},
            "model": json.get("model"),
        }
        if route == "/pooling":
            result = {"data": result}
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: result)

    async def aclose(self):
        self.closed = True


class Adapters(unittest.TestCase):
    def test_servers(self):
        for key in [
            "frida_18b",
            "frida_28b",
            "clef",
            "clef_flash",
            "startlux_4b",
            "jev_1_14",
            "gemini_decision_1",
            "gpt_6_luna_decisions",
        ]:
            for subset in get_model_meta(key).subsets:
                server = Server()
                httpx = SimpleNamespace(AsyncClient=lambda **kwargs: server)
                row = example()
                if subset == "image":
                    row["images"] = [dict(bytes=b"image", path="a.jpg")]
                with (
                    self.subTest(key=key, subset=subset),
                    patch.dict(sys.modules, httpx=httpx),
                    patch.dict("os.environ", OPENROUTER_API_KEY="test"),
                    patch("models.http.image_asset", return_value={"type": "image"}),
                ):
                    with get_model(key, subset=subset) as model:
                        self.assertEqual(list(predict_rows(model, [row]))[0][2], "b")
                    self.assertTrue(server.closed)
                    ((route, body),) = server.calls
                    request = body.get("data", body)
                    self.assertEqual(request["questions"]["q"]["type"], "choice")
                    if subset == "image":
                        if route == "/pooling":
                            self.assertEqual(request["images"], ["aW1hZ2U="])
                        elif route == "/v1/systemone":
                            self.assertEqual(request["images"], ["data:image/jpeg;base64,aW1hZ2U="])
                        else:
                            self.assertIn("image-1", request["assets"])

    def test_chat_and_ties(self):
        for key in ["qwen_35b", "gpt_oss_20b", "jev_1_13"]:
            answer = dict(type="choice", choice="b", probabilities=dict(a=0.5, b=0.5))
            result = dict(
                model=get_model_meta(key).revision,
                answers={"q": answer},
                choices=[{"message": {"content": '{"answer":"b"}'}}],
            )
            response = BytesIO(json.dumps(result).encode())
            with (
                patch.dict("os.environ", OPENROUTER_API_KEY="test"),
                patch("urllib.request.urlopen", return_value=response),
                get_model(key) as model,
            ):
                self.assertEqual(list(predict_rows(model, [example()]))[0][2], "b")

    def test_managed_timing(self):
        row = example()
        sink = StringIO()
        post = Mock(return_value={"q": {"type": "choice", "probabilities": {"a": 0.1, "b": 0.9}}})
        measure([(row, row["request"])], None, "alias", post, sink)
        self.assertEqual(post.call_count, 3)
        record = json.loads(sink.getvalue())
        self.assertEqual(record["predicted"], "b")
        self.assertEqual(record["gold"], "b")
        self.assertGreaterEqual(record["ms"], 0)
