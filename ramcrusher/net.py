"""Swarm transport: real HTTP peers + a fan-out coordinator (stdlib only).

Each PeerServer holds a shard of the corpus (its own ContextStore) and answers
/retrieve over real TCP. DistributedStore fans a query out to all peers
concurrently, merges their scored hits (global top-k), and tolerates dead/slow
peers (skips on timeout — consumer-node churn). Only the selected top-k chunks
cross the network.

DistributedStore is a DROP-IN for ContextStore at the retrieval interface, so the
same Engine + [2] policy run over the swarm unchanged.
"""
import hashlib
import hmac
import json
import os
import ssl
import subprocess
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


def gen_self_signed_cert(dirpath):
    """Generate an ephemeral self-signed cert for 127.0.0.1 via the openssl CLI
    (no `cryptography` dep). Returns (cert_path, key_path). For adding TLS
    confidentiality to the swarm transport (HMAC already gives integrity; TLS adds
    encryption-in-transit — SWARM.md §5). Production would use real CA-issued certs."""
    cert = os.path.join(dirpath, "peer_cert.pem")
    key = os.path.join(dirpath, "peer_key.pem")
    env = {k: v for k, v in os.environ.items() if k != "OPENSSL_CONF"}   # ignore a stale conf path
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", key, "-out", cert,
         "-days", "1", "-nodes", "-subj", "/CN=127.0.0.1",
         "-addext", "subjectAltName=IP:127.0.0.1"],
        check=True, capture_output=True, env=env)
    return cert, key


def sign(secret, text):
    """HMAC-SHA256 of chunk text under the owner's key. Untrusted peers cannot
    produce a valid signature for content they were not given by the owner, so
    the coordinator rejects fabricated/tampered chunks. (Does NOT stop omission,
    score manipulation, or eavesdropping — see SWARM.md §5.)"""
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()


@dataclass
class RemoteChunk:
    text: str
    source: str = "peer"
    tokens: int = 0
    fetch_cost: float = 0.0        # network cost (bytes over the wire) — fed to [2] net-aware policy


class PeerServer:
    def __init__(self, store, host="127.0.0.1", port=0, secret=None, tls=None):
        self.store = store
        self.secret = secret                       # owner key; host=0.0.0.0 to serve on the WAN
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self.port = self._httpd.server_address[1]
        self._scheme = "http"
        if tls is not None:                        # tls = (cert_path, key_path) -> TLS transport
            cert, key = tls
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            self._httpd.socket = ctx.wrap_socket(self._httpd.socket, server_side=True)
            self._scheme = "https"
        self._thread = None

    def _handler(self):
        store = self.store
        secret = self.secret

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
                    self._send(200, {"hits": [
                        {"text": c.text, "score": s, "source": c.source,
                         "sig": sign(secret, c.text) if secret else ""}
                        for c, s in scored]})
                else:
                    self._send(404, {"error": "not found"})

        return H

    @property
    def url(self):
        return f"{self._scheme}://127.0.0.1:{self.port}"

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
    def __init__(self, peer_urls, timeout=2.0, secret=None, reputation=None, cafile=None):
        self.peer_urls = list(peer_urls)
        self.timeout = timeout
        self.secret = secret                           # if set, verify every hit's owner signature
        self.reputation = reputation                   # if set, down-weight hits by peer credibility
        self._ssl = None
        if cafile is not None:                         # trust the peers' (self-signed) TLS cert
            ctx = ssl.create_default_context(cafile=cafile)
            ctx.check_hostname = False                 # self-signed for an IP; chain still verified vs cafile
            self._ssl = ctx

    def _ask(self, url, query, k):
        try:
            req = f"{url}/retrieve?query={urllib.parse.quote(query)}&k={k}"
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl) as r:
                data = json.load(r)
            w = self.reputation.weight(url) if self.reputation else 1.0
            out = []
            for h in data.get("hits", []):
                if self.secret and not hmac.compare_digest(h.get("sig", ""), sign(self.secret, h["text"])):
                    continue                           # drop forged/tampered content (bad signature)
                out.append((RemoteChunk(h["text"], source=url,       # tag by peer for reputation
                                        fetch_cost=len(h["text"].split())), h["score"] * w))
            return out
        except Exception:
            return []                                  # churn: skip dead/slow peer

    def probe(self, url, query, expected):
        """Spot-check a peer with a known-answer query; record pass/fail in the
        reputation (free ground truth — the coordinator planted the answer)."""
        hits = self._ask(url, query, k=3)
        passed = any(str(expected) in c.text for c, _ in hits)
        if self.reputation is not None:
            self.reputation.record(url, passed)
        return passed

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
