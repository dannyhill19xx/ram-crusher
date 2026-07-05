"""[3b] Semantic store: the long-term "disk" of the LLM Memory OS.

Ingests a corpus far larger than the context window, splits it into chunks, and
retrieves the most relevant chunks per query. MVP retriever is lexical (BM25) —
pluggable; dense embeddings are a drop-in later (see ARCHITECTURE.md §5).
"""
import math
import re
from dataclasses import dataclass, field

_WORD = re.compile(r"[A-Za-z0-9]+")


def tokenize_words(text):
    return _WORD.findall(text.lower())


@dataclass
class Chunk:
    id: int
    text: str
    tokens: int          # word-count proxy (real tokenizer applied at window/engine layer)
    source: str
    position: int


class ContextStore:
    """Chunk + index a corpus; retrieve top-k relevant chunks (BM25)."""

    def __init__(self, chunk_tokens=256, k1=1.5, b=0.75):
        self.chunk_tokens = chunk_tokens
        self.k1, self.b = k1, b
        self.chunks = []
        self._tf = []            # per-chunk {term: freq}
        self._df = {}            # term -> #chunks containing it
        self._len = []           # per-chunk word length
        self._avgdl = 0.0

    def __len__(self):
        return len(self.chunks)

    def ingest(self, docs, source="corpus"):
        for doc in docs:
            words = doc.split()
            for i in range(0, len(words), self.chunk_tokens):
                piece = " ".join(words[i:i + self.chunk_tokens])
                if not piece.strip():
                    continue
                cid = len(self.chunks)
                self.chunks.append(Chunk(id=cid, text=piece, tokens=len(words[i:i + self.chunk_tokens]),
                                         source=source, position=cid))
                terms = tokenize_words(piece)
                tf = {}
                for t in terms:
                    tf[t] = tf.get(t, 0) + 1
                self._tf.append(tf)
                self._len.append(len(terms))
                for t in tf:
                    self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0

    def _idf(self, term):
        n = len(self.chunks)
        nt = self._df.get(term, 0)
        return math.log(1 + (n - nt + 0.5) / (nt + 0.5))

    def score(self, query, cid):
        tf = self._tf[cid]
        dl = self._len[cid] or 1
        s = 0.0
        for t in set(tokenize_words(query)):
            f = tf.get(t, 0)
            if not f:
                continue
            idf = self._idf(t)
            s += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1)))
        return s

    def retrieve(self, query, k=5):
        scored = sorted(range(len(self.chunks)), key=lambda c: self.score(query, c), reverse=True)
        return [self.chunks[c] for c in scored[:k]]
