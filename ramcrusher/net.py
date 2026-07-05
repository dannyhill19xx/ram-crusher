"""Swarm transport: real HTTP peers + a fan-out coordinator (stdlib only).

Each PeerServer holds a shard of the corpus (its own ContextStore) and answers
/retrieve over real TCP. DistributedStore fans a query out to all peers
concurrently, merges their scored hits (global top-k), and tolerates dead/slow
peers (skips on timeout — consumer-node churn). Only the selected top-k chunks
cross the network.

DistributedStore is a DROP-IN for ContextStore at the retrieval interface, so the
same Engine + [2] policy run over the swarm unchanged.
"""
import json
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


@dataclass
class RemoteChunk:
    text: str
    source: str = "peer"
    tokens: int = 0
    fetch_cost: float = 0.0        # network cost (bytes over the wire) — fed to [2] net-aware policy


class PeerServer:
    def __init__(self, store, host="127.0.0.1", port=0):
        self.store = store
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self.port = self._httpd.server_address[1]
        self._thread = None

    def _handler(self):
        store = self.store

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass                                   # quiet

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                u = urlparse(self.path)
                qs = parse_qs(u.query)
                if u.path == "/health":
                    self._send(200, {"ok": True, "chunks": len(store)})
                elif u.path == "/retrieve":
                    q = qs.get("query", [""])[0]
                    k = int(qs.get("k", ["5"])[0])
                    scored = store.retrieve_scored(q, k)
                    self._send(200, {"hits": [{"text": c.text, "score": s, "source": c.source}
                                              for c, s in scored]})
                else:
                    self._send(404, {"error": "not found"})

        return H

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self):
        """Block serving (for running a peer as its own process)."""
        self._httpd.serve_forever()

    def stop(self):
        if getattr(self, "_closed", False):
            return                                 # idempotent
        self._closed = True
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=2)


class DistributedStore:
    def __init__(self, peer_urls, timeout=2.0):
        self.peer_urls = list(peer_urls)
        self.timeout = timeout

    def _ask(self, url, query, k):
        try:
            req = f"{url}/retrieve?query={urllib.parse.quote(query)}&k={k}"
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.load(r)
            return [(RemoteChunk(h["text"], h.get("source", "peer"),
                                 fetch_cost=len(h["text"].split())),   # bytes over the wire (word proxy)
                     h["score"]) for h in data.get("hits", [])]
        except Exception:
            return []                                  # churn: skip dead/slow peer

    def retrieve_scored(self, query, k=5):
        if not self.peer_urls:
            return []
        with ThreadPoolExecutor(max_workers=len(self.peer_urls)) as ex:
            batches = ex.map(lambda u: self._ask(u, query, k), self.peer_urls)
        # dedup replicated chunks (same text from >1 replica), keeping the max score
        best = {}
        for batch in batches:
            for c, s in batch:
                if c.text not in best or s > best[c.text][1]:
                    best[c.text] = (c, s)
        merged = sorted(best.values(), key=lambda cs: cs[1], reverse=True)
        return merged[:k]

    def retrieve(self, query, k=5):
        return [c for c, _ in self.retrieve_scored(query, k)]
