"""P3.10 (upsell) — sovereign fine-tuning DATA ENGINE for a legal-RU reranker.

For each document chunk, ask the model for the natural questions a lawyer would ask that the chunk
answers -> (query, positive ref_id) pairs. Hard negatives are other chunks. These pairs feed a
CrossEncoder fine-tune (offline, GPU) to obtain a legal-tuned reranker that beats the off-the-shelf
one. THIS module only GENERATES the pairs; the fine-tune itself needs labelled data + compute and is
out of scope here. stream_fn injected.
"""
from typing import Callable, List, Tuple

_SYS = ("Ты готовишь обучающие данные для юридического поиска. По тексту фрагмента сформулируй "
        "короткие естественные вопросы юриста, на которые этот фрагмент прямо отвечает. По одному "
        "вопросу на строке, только вопросы.")


def gen_pairs(stream_fn: Callable, docs: List[dict], *, per_chunk: int = 3,
              max_tokens: int = 120) -> List[Tuple[str, str]]:
    """docs: page-docs ({text, ref_id}). Returns [(query, ref_id)] training pairs."""
    pairs = []
    for d in docs:
        text = d.get("text", "")
        ref = d.get("ref_id")
        if not text.strip() or not ref:
            continue
        out = "".join(stream_fn(_SYS, text, "Сгенерируй вопросы.", max_tokens))
        qs = []
        for line in out.splitlines():
            q = line.strip(" \t-–—•*0123456789.").strip()
            if len(q) > 8 and "?" in q:
                qs.append(q)
        for q in qs[:per_chunk]:
            pairs.append((q, ref))
    return pairs
