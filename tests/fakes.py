"""Fake HTTP responses, so no test touches the network."""


class FakeResponse:
    def __init__(self, status=200, payload=None, headers=None, url="https://example.test/"):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.url = url

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} Client Error: for url: {self.url}")


class Recorder:
    """Callable that returns queued responses and records each call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        r = self.responses.pop(0) if self.responses else FakeResponse(500)
        return r(url, **kwargs) if callable(r) else r
