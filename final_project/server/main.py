"""Something Sounds Off: model server (FastAPI).

    uvicorn main:app --port 8000          (from this folder)   then open http://127.0.0.1:8000/docs

    GET  /health          is it up, which model
    GET  /model-info      how the model was trained and how well it does, on synthetic and on real recordings
    POST /predict         JSON body with the 38 audio features    -> prediction and confidence
    POST /predict/audio   an uploaded recording                    -> the same, plus a spectrogram, the clip's
                                                                       position on the 2-D map, and a real-world
                                                                       check of how often this answer is right

Every answer carries the full probability distribution and a plain-language caution when the model is unsure.
Bad input gets a 4xx with a reason; the server does not crash.
"""
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import joblib
import librosa
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

import audio_features as af

BUNDLE_PATH = Path(os.environ.get("SSOFF_BUNDLE", Path(__file__).resolve().parent / "model" / "bundle.joblib"))
if not BUNDLE_PATH.exists():
    raise FileNotFoundError(f"No model at {BUNDLE_PATH}. Build it from the repository root: "
                            "python scripts/build_model.py")

B = joblib.load(BUNDLE_PATH)              # load once, at startup
MODEL = B["model"]
CLASSES = list(B["classes"])
FEATURES = list(B["feature_names"])
VERSION = B["version"]
assert FEATURES == af.FEATURE_NAMES, "feature code and model disagree"

MAX_BYTES = 15 * 1024 * 1024
MIN_SECONDS, MAX_SECONDS = 1.0, 120.0
LOW_CONFIDENCE = 0.60
SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".webm"}

app = FastAPI(
    title="Something Sounds Off: defect checker",
    version=VERSION,
    description=("Says whether a voice recording is **clean** or has **wind**, **mains hum**, **clipping** or "
                 "**background noise**, and how far to trust that answer. The model was trained only on synthetic "
                 "defects; `/model-info` reports how it does on 121 real phone recordings."),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
STARTED = time.time()


# --- contracts -----------------------------------------------------------------------------------
class FeatureRequest(BaseModel):
    """The 38 features of one 3-second clip, by name (see GET /model-info). Missing or extra names are rejected."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"features": B["example_features"]}})
    features: dict[str, float]

    @field_validator("features")
    @classmethod
    def exactly_the_model_features(cls, v: dict[str, float]) -> dict[str, float]:
        missing = [n for n in FEATURES if n not in v]
        unknown = [k for k in v if k not in FEATURES]
        if missing or unknown:
            raise ValueError(f"expected exactly the {len(FEATURES)} model features; "
                             f"missing {missing[:4]}{'...' if len(missing) > 4 else ''}, "
                             f"unknown {unknown[:4]}{'...' if len(unknown) > 4 else ''}")
        bad = [k for k, x in v.items() if not math.isfinite(x)]
        if bad:
            raise ValueError(f"values must be finite numbers; got a non-finite value for {bad[:4]}")
        return v


class RealWorldCheck(BaseModel):
    """How this kind of answer held up on the 121 real recordings the model never trained on."""
    label_precision: float | None = Field(description="Of real clips the model gave this label, the share that "
                                                      "truly had it.")
    label_n: int = Field(description="How many real clips got this label.")
    confidence_band: str = Field(description="The band this answer's confidence falls in.")
    band_accuracy: float | None = Field(description="Share of real clips in this confidence band the model got right.")
    band_n: int


class Prediction(BaseModel):
    prediction: str
    confidence: float = Field(description="Probability of the predicted class, 0 to 1.")
    probabilities: dict[str, float] = Field(description="Probability of every class; sums to 1.")
    low_confidence: bool = Field(description=f"True below {LOW_CONFIDENCE}.")
    note: str | None = None
    real_world: RealWorldCheck
    map_xy: list[float] = Field(description="The clip's position on the 2-D map of training and real clips (PCA).")
    model_version: str
    latency_ms: float


class AudioInfo(BaseModel):
    filename: str
    duration_s: float
    analysed_start_s: float
    analysed_window_s: float


class Spectrogram(BaseModel):
    db: list[list[float]]
    hz: list[float]
    seconds: list[float]


class AudioPrediction(Prediction):
    audio: AudioInfo
    spectrogram: Spectrogram


# --- helpers ---------------------------------------------------------------------------------------------
def band_of(conf: float) -> dict:
    for b in B["reliability"]:
        if b["low"] <= conf < b["high"] or (b["high"] >= 1 and conf >= b["low"]):
            return b
    return B["reliability"][-1]


def answer(x: np.ndarray, started: float) -> dict:
    proba = MODEL.predict_proba(x.reshape(1, -1))[0]
    by_class = dict(zip(MODEL.classes_, proba))
    probs = {c: round(float(by_class.get(c, 0.0)), 4) for c in CLASSES}
    pred = max(probs, key=probs.get)
    conf = probs[pred]
    prec = B["real_precision"].get(pred, {"precision": None, "n": 0})
    band = band_of(conf)
    notes = []
    if conf < LOW_CONFIDENCE:
        notes.append("The model is not sure: look at the other probabilities before trusting the label.")
    if prec["precision"] is not None and prec["precision"] < 0.5 and prec["n"] >= 5:
        notes.append(f"On real recordings, a '{pred}' answer was right only {prec['precision']:.0%} of the time.")
    xy = B["pca"].transform(MODEL[0].transform(x.reshape(1, -1)))[0]
    return {
        "prediction": pred, "confidence": conf, "probabilities": probs,
        "low_confidence": conf < LOW_CONFIDENCE, "note": " ".join(notes) or None,
        "real_world": {"label_precision": prec["precision"], "label_n": prec["n"],
                       "confidence_band": band["name"], "band_accuracy": band["accuracy"], "band_n": band["n"]},
        "map_xy": [round(float(v), 3) for v in xy],
        "model_version": VERSION, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def decode(data: bytes, suffix: str) -> np.ndarray:
    """Mono audio at the model's sample rate. WAV/FLAC/OGG/MP3 are read directly; phone formats (M4A, AAC, WEBM)
    go through ffmpeg if it is installed."""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / f"in{suffix}"
        src.write_bytes(data)
        try:
            return librosa.load(src, sr=af.SAMPLE_RATE, mono=True)[0]
        except Exception:
            pass
        if not shutil.which("ffmpeg"):
            raise HTTPException(400, f"Could not read this {suffix} file. Send a WAV, or install ffmpeg on the server "
                                     "to accept phone formats.")
        wav = Path(d) / "out.wav"
        run = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                              "-ar", str(af.SAMPLE_RATE), str(wav)], capture_output=True, timeout=60)
        if run.returncode != 0 or not wav.exists():
            raise HTTPException(400, "That file could not be read as audio. Try a WAV recording.")
        return librosa.load(wav, sr=af.SAMPLE_RATE, mono=True)[0]


# --- endpoints ---------------------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return {"docs": "/docs", "endpoints": ["/health", "/model-info", "/predict", "/predict/audio"]}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION, "classes": CLASSES, "uptime_s": round(time.time() - STARTED, 1)}


@app.get("/model-info")
def model_info():
    keys = ["version", "model_type", "trained_on", "sklearn_version", "classes", "feature_names", "metrics",
            "reliability", "real_precision", "confusion_real", "gap_table", "seed_table", "importance", "map_points",
            "failures", "limits"]
    return {k: B[k] for k in keys if k in B} | {"low_confidence_below": LOW_CONFIDENCE,
                                                 "upload_limits": {"min_s": MIN_SECONDS, "max_s": MAX_SECONDS,
                                                                   "max_mb": MAX_BYTES // 2**20,
                                                                   "formats": sorted(SUFFIXES)}}


@app.post("/predict", response_model=Prediction)
def predict(req: FeatureRequest):
    """Classify a clip from its 38 features. A request that breaks the schema gets a 422 before this runs."""
    started = time.perf_counter()
    return answer(np.array([req.features[n] for n in FEATURES], dtype=np.float32), started)


@app.post("/predict/audio", response_model=AudioPrediction)
def predict_audio(file: UploadFile = File(..., description="A recording: WAV, FLAC, OGG, MP3, M4A or WEBM, 1 s to 2 min.")):
    """Classify an uploaded recording, the same way the real test clips were scored."""
    started = time.perf_counter()
    name = file.filename or "recording"
    suffix = Path(name).suffix.lower() or ".wav"
    if suffix not in SUFFIXES:
        raise HTTPException(400, f"'{suffix}' files are not supported. Send one of: {', '.join(sorted(SUFFIXES))}.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_BYTES // 2**20} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    y = decode(data, suffix)
    duration = len(y) / af.SAMPLE_RATE
    if duration < MIN_SECONDS:
        raise HTTPException(400, f"Recording is {duration:.2f} s; need at least {MIN_SECONDS:g} s.")
    if duration > MAX_SECONDS:
        raise HTTPException(400, f"Recording is {duration:.0f} s; the limit is {MAX_SECONDS:g} s.")
    if float(np.max(np.abs(y))) < 1e-4:
        raise HTTPException(400, "The recording is silent, so there is nothing to check.")

    window, start = af.most_active_window(y)
    out = answer(af.extract(window), started)
    out["audio"] = {"filename": name, "duration_s": round(duration, 2), "analysed_start_s": round(start, 2),
                    "analysed_window_s": af.CLIP_SECONDS}
    out["spectrogram"] = af.spectrogram(window)
    out["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return out
