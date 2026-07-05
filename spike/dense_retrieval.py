"""Real dense/hybrid retrieval on a NO-LEXICAL-OVERLAP query (NoLiMa-style),
using llama.cpp embeddings (no extra download — reuse the 0.5B in embedding mode).

BM25 (lexical) can't match a query that shares no words with the needle; a
semantic retriever should. This exercises ramcrusher/retriever.py's
EmbeddingRetriever/HybridRetriever (previously only unit-tested with a fake
embedder) against a real embedder, and closes the "hard retrieval" gap from
research/03 (NoLiMa). Run with free RAM.
"""
import llama_cpp
from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, HybridRetriever

# needle and query share NO content words (synonyms only):
#   ignition passphrase / seaside watchtower  vs  code activate / coastal lighthouse
NEEDLE = "the ignition passphrase for the seaside watchtower equals 55371"
QUERY = "numeric code to activate the coastal lighthouse"
FILLER = ("the harbor exported salt and dried fish to the northern provinces . "
          "migratory cranes rest in the wetlands before crossing the desert . "
          "the vineyard terraces followed the contour of the southern slope . ")


def needle_rank(hits):
    for i, c in enumerate(hits):
        if "55371" in c.text:
            return i + 1
    return None


def main():
    llm = llama_cpp.Llama(model_path="models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
                          embedding=True, n_ctx=2048, n_threads=8, verbose=False)

    def embed(text):
        v = llm.embed(text)
        if v and isinstance(v[0], list):                  # per-token -> MEAN-POOL over tokens
            return [sum(col) / len(col) for col in zip(*v)]
        return v

    store = ContextStore(chunk_tokens=16, overlap=4)
    store.ingest([FILLER * 60 + " " + NEEDLE + " " + FILLER * 60])
    chunks = store.chunks
    print(f"{len(chunks)} chunks | query has NO content-word overlap with the needle\n", flush=True)

    retrievers = {
        "BM25 (lexical)": BM25Retriever(),
        "Embedding (dense)": EmbeddingRetriever(embed),
        "Hybrid (BM25+dense)": HybridRetriever([(BM25Retriever(), 0.5), (EmbeddingRetriever(embed), 0.5)]),
    }
    print(f"{'retriever':22} {'needle in top-5?':>16} {'rank':>5}", flush=True)
    for name, r in retrievers.items():
        r.index(chunks)
        rank = needle_rank(r.search(QUERY, k=5))
        print(f"{name:22} {('YES' if rank else 'no'):>16} {str(rank):>5}", flush=True)
    print("\n(lexical BM25 should miss the synonym query; dense/hybrid should recover it)", flush=True)


if __name__ == "__main__":
    main()
