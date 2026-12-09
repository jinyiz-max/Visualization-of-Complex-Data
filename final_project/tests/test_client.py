"""Client tests: server failures turn into readable errors (no server needed)."""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
import api  # noqa: E402


class Fake:
    def __init__(self, status, ctype="application/json", body=None, text=""):
        self.status_code, self.headers, self._b, self.text = status, {"content-type": ctype}, body, text

    def json(self):
        return self._b


def use(monkeypatch, resp=None, exc=None):
    def fake(*a, **k):
        if exc:
            raise exc
        return resp
    monkeypatch.setattr(api.requests, "request", fake)


def test_unreachable(monkeypatch):
    use(monkeypatch, exc=requests.exceptions.ConnectionError())
    with pytest.raises(api.ServerError, match="Is it running"):
        api.health("http://127.0.0.1:1")


def test_timeout_mentions_waking_up(monkeypatch):
    use(monkeypatch, exc=requests.exceptions.Timeout())
    with pytest.raises(api.ServerError, match="waking up"):
        api.health("http://x")


def test_400_shows_the_servers_reason(monkeypatch):
    use(monkeypatch, Fake(400, body={"detail": "The recording is silent."}))
    with pytest.raises(api.ServerError, match="silent"):
        api.check_audio("http://x", "a.wav", b"..")


def test_422_list_is_flattened(monkeypatch):
    use(monkeypatch, Fake(422, body={"detail": [{"loc": ["body", "file"], "msg": "Field required"}]}))
    with pytest.raises(api.ServerError, match="body.file: Field required"):
        api.check_audio("http://x", "a.wav", b"")


def test_html_instead_of_json(monkeypatch):
    use(monkeypatch, Fake(200, ctype="text/html", text="<html>"))
    with pytest.raises(api.ServerError, match="not JSON"):
        api.health("http://x")
