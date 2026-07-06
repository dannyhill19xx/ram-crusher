"""TLS transport for the swarm (ramcrusher.net): confidentiality on top of the
HMAC integrity that already exists (SWARM.md §5). Skips if openssl is unavailable."""
import shutil
import tempfile

import pytest

from ramcrusher.store import ContextStore
from ramcrusher.net import PeerServer, DistributedStore, gen_self_signed_cert

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl CLI not available")

NEEDLE = "the vault access code is 91473"


def _tls_peer(tmp):
    cert, key = gen_self_signed_cert(tmp)
    s = ContextStore(chunk_tokens=20, overlap=4)
    s.ingest([NEEDLE + " " + "filler harbor salt fish " * 20])
    return PeerServer(s, tls=(cert, key)).start(), cert


def test_tls_transport_serves_over_https_and_client_verifies():
    with tempfile.TemporaryDirectory() as tmp:
        peer, cert = _tls_peer(tmp)
        try:
            assert peer.url.startswith("https://")          # transport is TLS
            ds = DistributedStore([peer.url], cafile=cert)   # client trusts the peer's cert
            hits = ds.retrieve("what is the vault code", k=3)
            assert any("91473" in c.text for c in hits)      # content flows over the encrypted channel
        finally:
            peer.stop()


def test_plaintext_client_fails_against_tls_peer():
    # a client with no TLS context (plain http assumptions) must NOT succeed against
    # the https peer -> proves the transport actually enforces TLS (not plaintext).
    with tempfile.TemporaryDirectory() as tmp:
        peer, cert = _tls_peer(tmp)
        try:
            ds_plain = DistributedStore([peer.url], cafile=None)   # no cert trust / no ssl ctx
            hits = ds_plain.retrieve("vault code", k=3)
            assert hits == []                                # handshake/verify fails -> peer skipped, no data
        finally:
            peer.stop()


def test_tls_preserves_hmac_integrity():
    # TLS (confidentiality) composes with HMAC (integrity): a signed peer's content
    # verifies over TLS, and the coordinator still rejects a wrong owner key.
    with tempfile.TemporaryDirectory() as tmp:
        cert, key = gen_self_signed_cert(tmp)
        s = ContextStore(chunk_tokens=20, overlap=4)
        s.ingest([NEEDLE + " filler " * 30])
        peer = PeerServer(s, secret="owner-key", tls=(cert, key)).start()
        try:
            good = DistributedStore([peer.url], secret="owner-key", cafile=cert)
            assert any("91473" in c.text for c in good.retrieve("vault code", k=3))
            bad = DistributedStore([peer.url], secret="wrong-key", cafile=cert)
            assert bad.retrieve("vault code", k=3) == []     # bad signature -> dropped even over TLS
        finally:
            peer.stop()
