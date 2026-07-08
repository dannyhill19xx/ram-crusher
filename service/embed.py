"""Shared CPU embedder (fastembed ONNX, multilingual incl. Russian) used by BOTH the hybrid
dense retriever AND the semantic answer cache — ONE loaded model instance to save RAM on the
swap-0 box. E5-family models are asymmetric (passage vs query prefixes), which fastembed
handles via embed() / query_embed(). Returns (doc_embed_fn, query_embed_fn)."""


def make_embedder(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
    from fastembed import TextEmbedding
    model = TextEmbedding(model_name=model_name)

    def doc_embed(text):
        return list(next(model.embed([text])))        # passage-side embedding (index time)

    def query_embed(text):
        return list(next(model.query_embed([text])))  # query-side embedding (search time)

    return doc_embed, query_embed
