"""[3b] Semantic store: the long-term "disk" of the LLM Memory OS.

Ingests a corpus far larger than the context window, splits it into chunks, and
retrieves the most relevant chunks per query via a pluggable Retriever (default
BM25; dense/hybrid available in ramcrusher.retriever). See ARCHITECTURE.md §3.
"""
from dataclasses import dataclass

from ramcrusher.retriever import BM25Retriever


@dataclass
class Chunk:
    id: int
    text: str
    tokens: int          # WORD count (the chunking unit) -- NOT model tokens, see n_tokens
    source: str
    position: int
    kind: str = None       # entity kind for links: "event"|"post"|"community"|"comment"
    ref_id: str = None     # club entity id (Guid string) for {links}
    domain_id: str = None  # Department.Id / Conversation.Id for domain[] filtering
    title: str = None      # human title for the link
    page: int = None       # source page number for page-level citations (P0; None if not paged)
    # REAL model-tokenizer count, filled lazily by the serving path (service/rag.py) the
    # first time this chunk is packed, then reused for the life of the index. None = not
    # counted yet. Separate from `tokens` because the two units differ by a LOT on Russian:
    # measured 3.22 model tokens per whitespace word on the club corpus with Qwen2.5, so a
    # budget enforced in words admits ~3x the tokens it claims to (and costs ~3x the prefill).
    n_tokens: int = None


class ContextStore:
    def __init__(self, chunk_tokens=256, retriever=None, overlap=0):
        if not 0 <= overlap < chunk_tokens:
            raise ValueError("overlap must be in [0, chunk_tokens)")
        self.chunk_tokens = chunk_tokens
        self.overlap = overlap
        self.retriever = retriever or BM25Retriever()
        self.chunks = []

    def __len__(self):
        return len(self.chunks)

    def ingest(self, docs, source="corpus"):
        step = self.chunk_tokens - self.overlap
        for doc in docs:
            words = doc.split()
            for i in range(0, len(words), step):
                piece_words = words[i:i + self.chunk_tokens]
                piece = " ".join(piece_words)
                if not piece.strip():
                    continue
                cid = len(self.chunks)
                self.chunks.append(Chunk(id=cid, text=piece, tokens=len(piece_words),
                                         source=source, position=cid))
        self.retriever.index(self.chunks)

    def ingest_docs(self, docs, source="corpus"):
        """Like ingest(), but each doc is a dict {text, kind?, ref_id?, domain_id?, title?}
        whose metadata is stamped onto every chunk it produces (for links + domain filter)."""
        step = self.chunk_tokens - self.overlap
        for doc in docs:
            words = doc["text"].split()
            for i in range(0, len(words), step):
                piece_words = words[i:i + self.chunk_tokens]
                piece = " ".join(piece_words)
                if not piece.strip():
                    continue
                cid = len(self.chunks)
                self.chunks.append(Chunk(
                    id=cid, text=piece, tokens=len(piece_words), source=source, position=cid,
                    kind=doc.get("kind"), ref_id=doc.get("ref_id"),
                    domain_id=doc.get("domain_id"), title=doc.get("title"),
                    page=doc.get("page")))
        self.retriever.index(self.chunks)

    def retrieve(self, query, k=5):
        return self.retriever.search(query, k)

    def retrieve_scored(self, query, k=5):
        """Return [(Chunk, score)] ranked desc — for the query-aware [2] policy."""
        sc = self.retriever.scores(query)
        order = sorted(range(len(self.chunks)), key=lambda i: sc[i], reverse=True)
        return [(self.chunks[i], sc[i]) for i in order[:k]]
