from service.cache import SemanticCache

# fake embedder: bag-of-keywords over a fixed vocab -> similar queries get similar vectors
VOCAB = ["митап", "нетворкинг", "инвестиции", "спикер", "когда", "кто"]


def _emb(text):
    t = text.lower()
    return [float(t.count(w)) for w in VOCAB]


def test_cache_hit_on_near_identical_query():
    c = SemanticCache(_emb, threshold=0.9)
    c.put("когда митап и кто спикер", "В четверг в 19:00, Анна Иванова.", [{"ref_id": "E1"}])
    hit = c.get("когда митап кто спикер")            # same keywords -> cos ~1.0
    assert hit is not None
    answer, links = hit
    assert "Анна Иванова" in answer and links[0]["ref_id"] == "E1"


def test_cache_miss_on_different_topic():
    c = SemanticCache(_emb, threshold=0.9)
    c.put("когда митап и кто спикер", "ответ про митап", [])
    assert c.get("расскажи про венчурные инвестиции") is None   # disjoint keywords -> low cos


def test_threshold_controls_strictness():
    c = SemanticCache(_emb, threshold=0.999)
    c.put("когда митап", "a", [])
    # a query with extra keyword lowers cosine below the very-strict threshold -> miss
    assert c.get("когда митап и кто спикер") is None


def test_eviction_bounds_memory():
    c = SemanticCache(_emb, threshold=0.9, max_entries=2)
    c.put("митап", "1", []); c.put("нетворкинг", "2", []); c.put("инвестиции", "3", [])
    assert len(c._entries) == 2                       # oldest evicted
