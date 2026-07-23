"""Long-document summarization by MAP-REDUCE (P0).

A 300-page case (~150k tokens) is far too large for one CPU prompt (O(n²) prefill = hours), so we:
  MAP    — summarize each chunk independently (small, fast prompts), keeping its page number;
  REDUCE — fold the chunk-summaries into a single structured "key points" output, HIERARCHICALLY
           (in batches) so hundreds of summaries still fit the model's context.

`stream_fn(system, context, question, max_tokens) -> iterable[str]` is injected (the same seam the
rest of the service uses), so this orchestration is backend-agnostic and testable with a fake.
"""
from typing import Callable, List

MAP_SYS = ("Ты юридический ассистент. Кратко изложи суть этого ФРАГМЕНТА дела: факты, стороны, "
           "даты, суммы, требования, ссылки на нормы. Только из текста фрагмента, без домыслов.")
REDUCE_SYS = ("Ты юридический ассистент. Объедини приведённые выжимки фрагментов одного дела в единый "
              "структурированный список КЛЮЧЕВЫХ МОМЕНТОВ (стороны, предмет, требования, доказательства, "
              "даты, суммы, статус). Сохраняй ссылки на страницы в формате [стр. N]. Без домыслов.")

MAP_Q = "Сделай краткую выжимку фрагмента."
REDUCE_Q = "Объедини выжимки в ключевые моменты."


def _run(stream_fn: Callable, system: str, context: str, question: str, max_tokens: int) -> str:
    return "".join(stream_fn(system, context, question, max_tokens)).strip()


def _normalize(chunks) -> List[dict]:
    items = []
    for c in chunks:
        if isinstance(c, str):
            items.append({"text": c, "page": None})
        else:
            items.append({"text": c.get("text", ""), "page": c.get("page")})
    return [it for it in items if it["text"].strip()]


def map_reduce_summarize(chunks, stream_fn: Callable, *, max_map_tokens: int = 256,
                         max_reduce_tokens: int = 512, reduce_batch: int = 8) -> dict:
    """chunks: doc dicts ({text, page?}) or raw strings. Returns
    {"summary": <final key points>, "map": [{page, summary}, ...], "rounds": <reduce depth>}."""
    items = _normalize(chunks)
    if not items:
        return {"summary": "", "map": [], "rounds": 0}

    # MAP
    mapped = []
    for it in items:
        s = _run(stream_fn, MAP_SYS, it["text"], MAP_Q, max_map_tokens)
        if s:
            mapped.append({"page": it["page"], "summary": s})
    if not mapped:
        return {"summary": "", "map": [], "rounds": 0}

    # REDUCE (hierarchical): fold in batches until a single summary remains.
    level = [(f"[стр. {m['page']}] {m['summary']}" if m["page"] is not None else m["summary"])
             for m in mapped]
    rounds = 0
    while len(level) > 1:
        rounds += 1
        nxt = []
        for i in range(0, len(level), reduce_batch):
            combined = "\n".join(level[i:i + reduce_batch])
            nxt.append(_run(stream_fn, REDUCE_SYS, combined, REDUCE_Q, max_reduce_tokens))
        level = [x for x in nxt if x] or [level[0]]
    return {"summary": level[0], "map": mapped, "rounds": rounds}
