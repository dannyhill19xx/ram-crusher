"""Lever 4 — learning-to-rank (LTR) fusion vs RRF. QuePasa uses data-tuned gradient-boosting
formulas to fuse signals; the sovereign equivalent is a GradientBoosting model over per-candidate
features (BM25 score, dense cosine, kind, query-intent match), trained on labeled queries and
tested on the HELD-OUT hard GOLD set. Compares against our RRF hybrid (recall@3 1.00 / MRR ~0.92-0.95).

Honest: on this small clean corpus RRF already saturates, so LTR can't clearly win — its value is
on LARGER/real data (train on the Lever-2 synthetic pairs). This measures the mechanism + the gap.

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_ltr
"""
import re
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, make_stemmer
from integrations.atlanty.etl import build_docs
from service.embed import make_embedder
from spike.atlanty_retrieval_eval import CORPUS, GOLD

TRAIN = [("расписание событий клуба", "E1"), ("ближайшая летучка", "E2"),
         ("мастер-класс про инвестиции", "E3"), ("группа про маркетинг", "D1"),
         ("сообщество финансистов", "D2"), ("клуб нетворкинга", "D3"),
         ("итоги маркетологов", "P1"), ("привлечь инвестора", "P2")]
_EV = re.compile(r"мероприят|событи|летучк|митап|мастер-класс|афиш", re.I)
_CO = re.compile(r"сообществ|квк|группа|клуб", re.I)


def _nz(a):
    a = np.asarray(a, float)
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def main():
    store = ContextStore(chunk_tokens=120, overlap=16)
    store.ingest_docs(build_docs(CORPUS))
    chunks = store.chunks
    de, qe = make_embedder()
    bm = BM25Retriever(stemmer=make_stemmer()); bm.index(chunks)
    dr = EmbeddingRetriever(embed_fn=de, query_embed_fn=qe); dr.index(chunks)

    def feats(q):
        bsn, dsn = _nz(bm.scores(q)), _nz(dr.scores(q))
        ev, co = bool(_EV.search(q)), bool(_CO.search(q))
        return np.array([[bsn[i], dsn[i],
                          1.0 if c.kind == "event" else 0.0, 1.0 if c.kind == "community" else 0.0,
                          1.0 if c.kind == "post" else 0.0,
                          1.0 if (ev and c.kind == "event") else 0.0,
                          1.0 if (co and c.kind == "community") else 0.0]
                         for i, c in enumerate(chunks)])

    X, y = [], []
    for q, pos in TRAIN:
        F = feats(q)
        for i, c in enumerate(chunks):
            X.append(F[i]); y.append(1 if c.ref_id == pos else 0)
    clf = GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=0).fit(X, y)

    def score(rank_fn):
        h = m = 0.0
        for q, gold in GOLD:
            order = rank_fn(q)
            if gold & set(order[:3]): h += 1
            rank = next((i + 1 for i, r in enumerate(order) if r in gold), 0)
            m += (1.0 / rank) if rank else 0.0
        n = len(GOLD); return h / n, m / n

    def rrf(q):  # the current default fusion (reciprocal-rank of BM25 + dense)
        bo = np.argsort(bm.scores(q))[::-1]; do = np.argsort(dr.scores(q))[::-1]
        s = {}
        for rank, i in enumerate(bo): s[i] = s.get(i, 0) + 1.0 / (60 + rank + 1)
        for rank, i in enumerate(do): s[i] = s.get(i, 0) + 0.7 / (60 + rank + 1)
        return [chunks[i].ref_id for i in sorted(s, key=s.get, reverse=True)]

    def ltr(q):
        p = clf.predict_proba(feats(q))[:, 1]
        return [chunks[i].ref_id for i in np.argsort(p)[::-1]]

    print(f"  {'fusion':16}{'recall@3':>10}{'MRR':>8}   (held-out GOLD, n={len(GOLD)})")
    print(f"  {'RRF (default)':16}{score(rrf)[0]:>10.2f}{score(rrf)[1]:>8.2f}")
    print(f"  {'LTR (GBoost)':16}{score(ltr)[0]:>10.2f}{score(ltr)[1]:>8.2f}")
    print("\n  READ: on this small clean corpus RRF already saturates, so LTR ties/under-performs")
    print("  (trained on 8 queries). Its win is on LARGER real data — train on the Lever-2")
    print("  synthetic pairs over the full club index. RRF stays the default until then.")


if __name__ == "__main__":
    main()
