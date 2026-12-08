"""Invented articles and an in-process HTTP-shaped mock, never a live endpoint."""
from copy import deepcopy
from datetime import timedelta
from .common import instant

START = "2025-01-01T00:00:00Z"
END = "2025-01-02T00:00:00Z"
OBSERVED = "2025-01-03T12:00:00Z"
QUERY = {"id": "synthetic-demo", "kind": "company", "params": {
    "symbols": ["DEMO"], "limit": 2, "group_similar": False, "filter_entities": False}}
DUMMY_TOKEN = "offline-example-placeholder"


def article(number, title=None):
    return {"uuid": f"00000000-0000-4000-8000-{number:012d}",
            "published_at": f"2025-01-01T{number:02d}:00:00Z",
            "title": title or f"Synthetic company update number {number}",
            "description": "Invented content for software verification only.",
            "snippet": "Synthetic text, not financial reporting.",
            "url": f"https://example.invalid/synthetic/{number}",
            "source": "Synthetic Example", "language": "en",
            "entities": [{"symbol": "DEMO", "name": "Invented Demonstration Company",
                          "industry": "Technology", "type": "equity", "country": "us",
                          "match_score": 1.0, "sentiment_score": 0.0}]}


class Clock:
    def __init__(self, value=OBSERVED): self.value = instant(value)
    def __call__(self): return self.value
    def advance(self, seconds=1): self.value += timedelta(seconds=seconds)


class Response:
    def __init__(self, payload, status=200, headers=None):
        self.payload, self.status_code = payload, status
        self.headers = headers or {}
    def json(self): return deepcopy(self.payload)


class MockSession:
    """Implements only Session.get. It makes no calls to requests or sockets."""
    def __init__(self, articles=None, *, responses=None):
        self.articles = deepcopy(articles if articles is not None else [article(i) for i in (1, 2, 3)])
        self.responses = list(responses) if responses is not None else None
        self.pages = []
    def get(self, url, *, params, timeout, allow_redirects):
        self.pages.append(params.get("page", 1))
        if self.responses is not None:
            response = self.responses.pop(0)
            if isinstance(response, Exception): raise response
            return response
        page, limit = params["page"], params["limit"]
        data = self.articles[(page-1)*limit:page*limit]
        return Response({"meta": {"found": len(self.articles), "returned": len(data),
                                  "limit": limit, "page": page}, "data": data})


def settings(max_requests=3, **changes):
    return {"daily_limit": 100, "reserve": 0, "max_run_requests": max_requests,
            "limit": 2, "plan_max_limit": 2, "min_interval_seconds": 0,
            "retries": 0, **changes}
