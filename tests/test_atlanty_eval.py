from spike.atlanty_rag_eval import recall_at_k


def test_recall_at_k_counts_hits():
    # gold ref_id present in top-k -> hit
    results = [
        {"gold": "E1", "retrieved": ["E1", "P2"]},
        {"gold": "P9", "retrieved": ["E1", "E2"]},   # miss
    ]
    assert recall_at_k(results, k=2) == 0.5
