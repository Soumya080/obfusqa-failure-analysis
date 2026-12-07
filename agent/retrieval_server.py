"""BM25 retrieval server over Wikipedia (DPR 2018, 100-word passages).

Run it in its OWN environment (see the notebook), e.g.:
    /content/ret_env/bin/python agent/retrieval_server.py --index wikipedia-dpr-100w --port 8765

Endpoints:
    GET  /health                       -> {"ok": true, "index": ...}
    POST /search {"queries": [...], "k": 3} -> {"results": [[{"docid","title","text"}, ...], ...]}

Standard library only, plus pyserini. No imports from the rest of the repo.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

SEARCHER = None
INDEX = None
THREADS = 8


def _parse(raw):
    try:
        contents = json.loads(raw).get("contents", raw)
    except (ValueError, AttributeError):
        contents = raw
    title, _, text = contents.partition("\n")
    return title.strip().strip('"'), text.strip()


def search(queries, k):
    qids = [str(i) for i in range(len(queries))]
    hits = SEARCHER.batch_search(queries, qids, k=k, threads=THREADS)
    out = []
    for qid in qids:
        docs = []
        for h in hits.get(qid, []):
            raw = SEARCHER.doc(h.docid).raw()
            title, text = _parse(raw)
            docs.append({"docid": h.docid, "title": title, "text": text, "score": float(h.score)})
        out.append(docs)
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"ok": True, "index": INDEX})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/search"):
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        qs = [str(q) for q in req.get("queries", [])]
        k = int(req.get("k", 3))
        try:
            self._send(200, {"results": search(qs, k)})
        except Exception as e:  # report, keep serving
            self._send(500, {"error": repr(e)})

    def log_message(self, *args):  # quiet
        pass


def main():
    global SEARCHER, INDEX, THREADS
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="wikipedia-dpr-100w", help="pyserini prebuilt index name")
    ap.add_argument("--index-dir", default=None, help="local Lucene index directory (overrides --index)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    from pyserini.search.lucene import LuceneSearcher

    THREADS = a.threads
    if a.index_dir:
        SEARCHER, INDEX = LuceneSearcher(a.index_dir), a.index_dir
    else:
        # Prebuilt-index names changed across pyserini versions; try the requested one, then known aliases.
        names = [a.index] + [n for n in ("wikipedia-dpr-100w", "wikipedia-dpr") if n != a.index]
        last = None
        for name in names:
            try:
                SEARCHER, INDEX = LuceneSearcher.from_prebuilt_index(name), name
                break
            except Exception as e:  # unknown name or download failure: try the next
                last = e
                print(f"[retrieval] could not load {name}: {e!r}", flush=True)
        if SEARCHER is None:
            raise SystemExit(f"no Wikipedia index could be loaded: {last!r}")
    SEARCHER.set_bm25(0.9, 0.4)  # pyserini defaults, written explicitly for the preregistration
    print(f"[retrieval] {INDEX} loaded; serving on :{a.port}", flush=True)
    # Single-threaded on purpose: Lucene is called through the JVM from the main thread only;
    # batch_search already parallelises inside Java.
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
