"""Talking to the model server. Every failure becomes a ServerError with a message a person can act on."""
from __future__ import annotations

import requests

TIMEOUT_S = 90          # a free Render server can take about a minute to wake up


class ServerError(Exception):
    pass


def _check(r: requests.Response) -> dict:
    ctype = r.headers.get("content-type", "")
    body = r.json() if "json" in ctype else None
    if r.status_code >= 400:
        detail = (body or {}).get("detail", r.text[:150]) if isinstance(body, dict) else r.text[:150]
        if isinstance(detail, list):                                  # FastAPI's 422 format
            detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail)
        raise ServerError(f"The server could not use that (HTTP {r.status_code}): {detail}")
    if not isinstance(body, dict):
        raise ServerError(f"The server answered with {ctype or 'no content type'}, not JSON. Is the URL right?")
    return body


def _call(method: str, url: str, **kw) -> dict:
    try:
        return _check(requests.request(method, url, timeout=TIMEOUT_S, **kw))
    except requests.exceptions.Timeout:
        raise ServerError("The server took too long to answer. It may be waking up; try again in a minute.") from None
    except requests.exceptions.ConnectionError:
        raise ServerError(f"Could not reach the server at {url.rsplit('/', 1)[0]}. Is it running? "
                          "Locally: cd server && uvicorn main:app --port 8000") from None


def health(base: str) -> dict:
    return _call("GET", f"{base}/health")


def model_info(base: str) -> dict:
    return _call("GET", f"{base}/model-info")


def check_audio(base: str, filename: str, data: bytes) -> dict:
    return _call("POST", f"{base}/predict/audio", files={"file": (filename, data)})
