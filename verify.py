"""Exercise the live API, including functional, integration and concurrent tests."""
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(url, payload=None, raw=None):
    data = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response), response.headers.get("X-Request-ID")
    except HTTPError as error:
        with error:
            return error.code, json.load(error), error.headers.get("X-Request-ID")


def verify(base, max_p95):
    assert call(base + "/health")[1]["status"] == "ready"
    path = base + "/predict"
    status, body, request_id = call(path, {"texts": ["A wonderful and excellent item", "Terrible and broken"]})
    assert status == 200 and request_id
    assert body["model_version"]
    assert [row["label"] for row in body["predictions"]] == ["positive", "negative"]
    for text, expected in [("I love this product!", True), ("I hate this service.", False)]:
        status, prediction, _ = call(path, {"text": text})
        assert status == 200 and prediction["positive"] is expected
        print(f"{text} -> {prediction['label']}")
    for text in [" A GREAT buy! ", "🙂", "x" * 1000, "<b>good</b>"]:
        status, result, _ = call(path, {"texts": [text]})
        assert status == 200
        assert result["predictions"][0]["label"] in {"positive", "neutral", "negative"}
        assert 0 <= result["predictions"][0]["confidence"] <= 1
    for payload in [{}, {"texts": []}, {"texts": [123]}, {"texts": [" "]},
                    {"texts": ["x" * 1001]}, {"texts": ["good"] * 13},
                    {"texts": ["good"], "unexpected": True}]:
        status, error, _ = call(path, payload)
        assert status == 422 and "input" not in error
    assert call(path, raw=b"{invalid-json")[0] == 422
    assert call(path, raw=b"x" * 82000)[0] == 413
    print("PASS: health, batch order, sentiment, edge cases, malformed and oversized requests.")

    def timed_call(_):
        start = perf_counter()
        status, result, _ = call(path, {"texts": ["An excellent experience"]})
        assert status == 200 and result["predictions"][0]["label"] == "positive"
        return (perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=8) as executor:
        samples = sorted(executor.map(timed_call, range(80)))
    p95 = samples[math.ceil(len(samples) * .95) - 1]
    print(f"80 requests; 8 concurrent clients; p95 {p95:.2f} ms (limit {max_p95:g} ms)")
    assert p95 <= max_p95
    print("PASS: concurrent requests and p95 latency gate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8083")
    parser.add_argument("--max-p95-ms", type=float, default=750)
    args = parser.parse_args()
    verify(args.url.rstrip("/"), args.max_p95_ms)
