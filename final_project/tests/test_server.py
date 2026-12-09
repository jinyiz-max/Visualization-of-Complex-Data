"""Server tests: the contract holds for good requests, and bad requests are rejected (never a 500).

Runs against the real model in server/model/bundle.joblib (or the one named by SSOFF_BUNDLE).
"""
import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import main  # noqa: E402

client = TestClient(main.app)
EXAMPLES = sorted((ROOT / "data" / "examples").glob("*.wav"))


def wav(samples: np.ndarray, rate=22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def test_health_and_info():
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model-info").json()
    assert info["metrics"]["real_n"] > 0 and len(info["map_points"]) > 100 and info["reliability"]


def test_predict_from_features():
    r = client.post("/predict", json={"features": main.B["example_features"]})
    assert r.status_code == 200
    b = r.json()
    assert abs(sum(b["probabilities"].values()) - 1) < 1e-3
    assert b["prediction"] == max(b["probabilities"], key=b["probabilities"].get)
    assert len(b["map_xy"]) == 2 and "band_accuracy" in b["real_world"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_classify_with_spectrogram(path):
    r = client.post("/predict/audio", files={"file": (path.name, path.read_bytes())})
    assert r.status_code == 200
    b = r.json()
    assert b["prediction"] in main.CLASSES and len(b["spectrogram"]["db"]) == len(b["spectrogram"]["hz"])


@pytest.mark.parametrize("body", [{}, {"features": {"crest_factor": 2.0}},
                                  {"features": {**main.B["example_features"], "crest_factor": "loud"}},
                                  {"features": {**main.B["example_features"], "volume": 1.0}}])
def test_bad_json_is_422(body):
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("name,payload,status", [
    ("notes.txt", b"hello", 400),                               # unsupported type
    ("x.wav", b"not audio", 400),                               # undecodable
    ("x.wav", b"", 400),                                        # empty
    ("x.wav", wav(np.full(5000, 0.2)), 400),                    # too short
    ("x.wav", wav(np.zeros(22050 * 3)), 400),                   # silent
])
def test_bad_audio_is_rejected(name, payload, status):
    r = client.post("/predict/audio", files={"file": (name, payload)})
    assert r.status_code == status and r.json()["detail"]


def test_missing_file_is_422():
    assert client.post("/predict/audio").status_code == 422
