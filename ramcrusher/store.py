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
    # The SOURCE's own words for this chunk, when `text` was augmented for retrieval. None (the
    # default, and what every plain-text ingest produces) means `text` already is the source's
    # words and there is nothing to separate.
    #
    # Contextual retrieval deliberately indexes something the document does not say: a situating
    # prefix welded onto each chunk so a fragment can still be matched by terms that identify the
    # whole document (see service/structure.py -- measured 0.188 -> 0.812 grounding). That is a
    # scoring input, not a quotation. Retrieval always reads `text`; any consumer that SHOWS a
    # chunk to a person, or exports it as source wording, must prefer `quote` -- otherwise the
    # augmentation is presented as something the archive contains.
    quote: str = None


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
        """Like ingest(), but each doc is a dict {text, kind?, ref_id?, domain_id?, title?,
        quote?} whose metadata is stamped onto every chunk it produces (for links + domain
        filter).

        `quote` (optional) is the source's own wording for the SAME span as `text`, for callers
        that augment the indexed text for retrieval. Absent -> Chunk.quote stays None and this
        method behaves exactly as it always has.
        """
        step = self.chunk_tokens - self.overlap
        for doc in docs:
            words = doc["text"].split()
            windows = [w for w in (words[i:i + self.chunk_tokens]
                                   for i in range(0, len(words), step))
                       if " ".join(w).strip()]
            # A `quote` describes doc["text"] AS A WHOLE. This method RE-SPLITS that text into
            # chunk_tokens-word windows, and when it produces more than one there is no honest
            # alignment: `quote` and `text` differ in length and content, so no word offset maps
            # between them and no slice of the quote can be attributed to a given window. The
            # quote is therefore dropped and each chunk speaks for itself -- showing the augmented
            # text is bad, but attaching wording that belongs to a DIFFERENT window and calling it
            # a verbatim quotation is worse and undetectable by the reader. In practice this does
            # not fire (service/structure.py caps parts at MAX_WORDS=64 against the default
            # chunk_tokens=256, i.e. 1:1), but "in practice" is not a guarantee and the failure it
            # guards is a misquoted contract clause.
            quote = doc.get("quote") if len(windows) == 1 else None
            for piece_words in windows:
                cid = len(self.chunks)
                self.chunks.append(Chunk(
                    id=cid, text=" ".join(piece_words), tokens=len(piece_words), source=source,
                    position=cid, kind=doc.get("kind"), ref_id=doc.get("ref_id"),
                    domain_id=doc.get("domain_id"), title=doc.get("title"),
                    page=doc.get("page"), quote=quote))
        self.retriever.index(self.chunks)

    def retrieve(self, query, k=5):
        return self.retriever.search(query, k)

    def retrieve_scored(self, query, k=5):
        """Return [(Chunk, score)] ranked desc — for the query-aware [2] policy."""
        sc = self.retriever.scores(query)
        order = sorted(range(len(self.chunks)), key=lambda i: sc[i], reverse=True)
        return [(self.chunks[i], sc[i]) for i in order[:k]]
