"""[3b] Retrieval strategies — pluggable behind ContextStore.

All retrievers implement `index(chunks)` and `scores(query) -> list[float]`
(one score per chunk, aligned to chunk order). `search(query, k)` is provided
by the base class. BM25 needs no dependencies; EmbeddingRetriever takes an
injectable `embed_fn` (str -> vector) so dense retrieval works with any
embedding backend (llama.cpp embeddings, sentence-transformers, ...).
"""
import math
import re

# \w is Unicode-aware in Python 3 (matches Cyrillic, Latin, digits); exclude "_".
# Fixes the Atlanty blocker: the old [A-Za-z0-9]+ produced 0 tokens on Russian text.
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

# Common function words carry no retrieval signal; without removing them BM25
# scores by stopword frequency (spurious), which pollutes hybrid fusion and
# defeats the adaptive no-signal gate on no-lexical-overlap queries.
STOPWORDS = frozenset(
    ("a an the of to in on at for and or is are was were be been being this that "
     "these those it its as by with from into over under out up down off no not "
     "what which who whom whose where when why how do does did can could would "
     "should i you he she they we me my your his her their our them us "
     # Russian function words (no retrieval signal):
     "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы "
     "по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг "
     "ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя "
     "ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтобы без "
     "это эта эти этот того про под над об при").split())


def _words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


_CYR = re.compile(r"[а-яё]")


def make_stemmer(latin_lang="english"):
    """Script-adaptive snowball stemmer callable (word -> stem). Essential for BM25 recall:
    BM25 is exact-match, so without stemming inflected forms ('инвестиции' vs 'инвестициям')
    never match. Cyrillic words use the Russian stemmer; Latin-script words use `latin_lang`
    (english by default; set german/french/spanish/... for a non-English corpus). This is the
    stemming half of a language PROFILE — the other half, the embedder, is already multilingual,
    so the stack is language-general, not RU-locked. Backward compatible: default is RU+EN.
    Opt-in (BM25Retriever(stemmer=make_stemmer())) so unstemmed behaviour is unchanged."""
    import snowballstemmer
    ru = snowballstemmer.stemmer("russian")
    try:
        latin = snowballstemmer.stemmer(latin_lang)
    except Exception:
        latin = snowballstemmer.stemmer("english")      # unknown language -> safe English fallback

    def stem(word):
        return ru.stemWord(word) if _CYR.search(word) else latin.stemWord(word)
    return stem


class Retriever:
    def index(self, chunks):
        raise NotImplementedError

    def scores(self, query):
        raise NotImplementedError

    def search(self, query, k=5):
        sc = self.scores(query)
        order = sorted(range(len(self._chunks)), key=lambda i: sc[i], reverse=True)
        return [self._chunks[i] for i in order[:k]]


class BM25Retriever(Retriever):
    def __init__(self, k1=1.5, b=0.75, stemmer=None):
        self.k1, self.b = k1, b
        self.stem = stemmer          # optional word->stem callable (e.g. make_stemmer())
        self._chunks = []

    def _terms(self, text):
        ws = _words(text)
        return [self.stem(w) for w in ws] if self.stem else ws

    def index(self, chunks):
        self._chunks = list(chunks)
        self._tf, self._len, self._df = [], [], {}
        for c in self._chunks:
            terms = self._terms(c.text)
            tf = {}
            for t in terms:
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            self._len.append(len(terms))
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0

    def _idf(self, term):
        n = len(self._chunks)
        nt = self._df.get(term, 0)
        return math.log(1 + (n - nt + 0.5) / (nt + 0.5))

    def scores(self, query):
        qs = set(self._terms(query))
        out = []
        for i in range(len(self._chunks)):
            tf, dl, s = self._tf[i], self._len[i] or 1, 0.0
            for t in qs:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * (f * (self.k1 + 1)) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1)))
            out.append(s)
        return out


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class EmbeddingRetriever(Retriever):
    def __init__(self, embed_fn, query_embed_fn=None):
        self.embed_fn = embed_fn                       # embeds PASSAGES (chunks) at index time
        # asymmetric embedders (e.g. E5: "passage:"/"query:" prefixes) need a distinct query
        # embedder; default to embed_fn for symmetric models (backward compatible).
        self.query_embed_fn = query_embed_fn or embed_fn
        self._chunks = []

    def index(self, chunks):
        self._chunks = list(chunks)
        self._embs = [_norm(self.embed_fn(c.text)) for c in self._chunks]

    def scores(self, query):
        q = _norm(self.query_embed_fn(query))
        return [sum(a * b for a, b in zip(q, e)) for e in self._embs]


def _minmax(v):
    lo, hi = min(v), max(v)
    if hi - lo < 1e-12:
        return [0.0] * len(v)
    return [(x - lo) / (hi - lo) for x in v]


class HybridRetriever(Retriever):
    """Fuse component retrievers. Default fusion is **reciprocal-rank fusion (RRF)**:
    each component contributes w/(k0+rank), which is robust to score scale and to a
    component that is pure noise (min-max score-averaging lets a noisy retriever
    dilute a strong one — measured in spike/dense_retrieval.py). fusion="score"
    keeps the legacy min-max weighted-sum."""

    def __init__(self, parts, fusion="rrf", k0=60, adaptive=True):
        self.parts = parts            # list of (retriever, weight)
        self.fusion = fusion
        self.k0 = k0
        self.adaptive = adaptive      # skip a component with no signal for THIS query
        self._chunks = []

    def index(self, chunks):
        self._chunks = list(chunks)
        for r, _ in self.parts:
            r.index(chunks)

    def scores(self, query):
        n = len(self._chunks)
        combined = [0.0] * n
        # query-adaptive: a component whose scores are ~uniform has no discriminative
        # signal for this query (e.g. BM25 on a no-lexical-overlap query) -> skip it,
        # so blending never lets a noise component drown a retriever that DOES have signal.
        active = []
        for r, w in self.parts:
            s = r.scores(query)
            spread = (max(s) - min(s)) if s else 0.0
            if not (self.adaptive and spread <= 1e-9):
                active.append((s, w))
        if not active and self.parts:                    # all flat -> use the first component raw
            active = [(self.parts[0][0].scores(query), 1.0)]
        for s, w in active:
            if self.fusion == "rrf":
                order = sorted(range(n), key=lambda i: s[i], reverse=True)
                for rank, idx in enumerate(order):
                    combined[idx] += w / (self.k0 + rank + 1)
            else:
                for i, v in enumerate(_minmax(s)):
                    combined[i] += w * v
        return combined
