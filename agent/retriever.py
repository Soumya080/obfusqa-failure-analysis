"""Retrieval client.

The BM25 index runs in a SEPARATE Python environment as an HTTP server (agent/retrieval_server.py),
the same design Search-R1 uses. Pyserini needs Java and pins packages that conflict with vLLM, so
keeping them in different environments avoids dependency breakage.

Every query/result pair is cached to disk: re-runs are exact and a restart costs no retrieval time.
Docs are dicts {"docid", "title", "text"}.
"""
import json
import urllib.request
from pathlib import Path

from src.utils import append_jsonl, read_jsonl


class HTTPRetriever:
    def __init__(self, url, cache_path=None, timeout=300, batch=64):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.batch = batch
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path:
            for r in read_jsonl(self.cache_path):
                self.cache[(r["q"], r["k"])] = r["docs"]

    def health(self):
        with urllib.request.urlopen(self.url + "/health", timeout=30) as r:
            return json.loads(r.read())

    def _post(self, queries, k):
        body = json.dumps({"queries": queries, "k": k}).encode()
        req = urllib.request.Request(self.url + "/search", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["results"]

    def search_batch(self, queries, k):
        todo = sorted({q for q in queries if q.strip() and (q, k) not in self.cache})
        for i in range(0, len(todo), self.batch):
            chunk = todo[i: i + self.batch]
            res = self._post(chunk, k)
            new = []
            for q, docs in zip(chunk, res):
                self.cache[(q, k)] = docs
                new.append({"q": q, "k": k, "docs": docs})
            if self.cache_path:
                append_jsonl(self.cache_path, new)
        return [self.cache.get((q, k), []) if q.strip() else [] for q in queries]


class FakeRetriever:
    """lookup(query) -> list of docs. For tests."""

    def __init__(self, lookup):
        self.lookup = lookup
        self.queries = []

    def search_batch(self, queries, k):
        self.queries.extend(queries)
        return [self.lookup(q)[:k] if q.strip() else [] for q in queries]
