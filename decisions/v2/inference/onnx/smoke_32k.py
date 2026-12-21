"""Exercise the 1.8B client limit and serial Triton inference on the target GPU."""

import argparse
import base64
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tritonclient import http

from triton_client import RequestEncoder, http_score


def fixture(encoder, budget, candidates, images=0):
    question = {"type": "choice", "instructions": "Select the topic",
                "criteria": {str(i): str(i) for i in range(candidates)}}
    request = {"state": "", "questions": {"q": question}}
    if images:
        buf = io.BytesIO()
        Image.new("RGB", (1280, 1280), (40, 120, 190)).save(buf, format="PNG")
        request["images"] = [base64.b64encode(buf.getvalue()).decode()] * images
    # One question, including the release renderer's formatting allowance.
    overhead = 8 + 2 * bool(images) + 4 + 2 * candidates
    tokens = budget - overhead
    request["state"] = " x" * (tokens - len(encoder.encode(request)[0]["input_ids"]))
    feeds, _ = encoder.encode(request)
    if len(feeds["input_ids"]) != tokens:
        raise ValueError("Unexpected token count with this tokenizer")
    if budget == 32768:
        request["state"] += " x"
        try:
            encoder.encode(request)
        except ValueError as exc:
            if "32769 positions" not in str(exc):
                raise
        else:
            raise RuntimeError("The encoder accepted an oversized request")
    return feeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Triton HTTP host:port")
    parser.add_argument("--images", type=int, choices=range(17), default=0)
    parser.add_argument("--assets", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    encoder = RequestEncoder(args.assets)
    cases = [(256, 2, 0), (16400, 2, 0), (16401, 2, 0), (32768, 2, 0), (32768, 2, 0),
             (32768, 25, 0)]
    if args.images:
        cases.append((32768, 2, args.images))
    cases.append((256, 2, 0))
    with http.InferenceServerClient(args.url, network_timeout=1200) as client:
        for budget, candidates, images in cases:
            feeds = fixture(encoder, budget, candidates, images)
            start = time.perf_counter()
            scores = http_score(client, "frida_decisions_v2", feeds)
            elapsed = time.perf_counter() - start
            if scores.shape != (candidates,) or not np.isfinite(scores).all():
                raise ValueError("Invalid candidate scores")
            print(f"positions={budget} tokens={len(feeds['input_ids'])} images={images} "
                  f"candidates={candidates} http_ms={1000 * elapsed:.1f}", flush=True)


if __name__ == "__main__":
    main()
