from ramcrusher.policy import Candidate, GreedyRankPolicy, KnapsackPolicy


def test_greedy_rank_respects_budget_and_reports_dropped():
    cands = [Candidate(text="x", tokens=5, score=1.0) for _ in range(4)]
    sel = GreedyRankPolicy().select(cands, budget=12)
    assert sel.used_tokens <= 12
    assert len(sel.kept) == 2 and len(sel.dropped) == 2


def test_knapsack_beats_rank_greedy_under_budget():
    # A is highest-score but fills the whole budget; B+C together carry more relevance
    cands = [Candidate("A", tokens=10, score=6.0),
             Candidate("B", tokens=5, score=4.0),
             Candidate("C", tokens=5, score=4.0)]
    rank = GreedyRankPolicy().select(cands, budget=10)
    knap = KnapsackPolicy().select(cands, budget=10)
    assert sum(c.score for c in rank.kept) == 6.0     # rank-greedy grabs A, blocks B,C
    assert sum(c.score for c in knap.kept) == 8.0     # query-aware picks B+C
    assert knap.used_tokens <= 10


def test_policies_keep_all_when_budget_ample():
    cands = [Candidate("a", 3, 2.0), Candidate("b", 3, 1.0)]
    for pol in (GreedyRankPolicy(), KnapsackPolicy()):
        sel = pol.select(cands, budget=100)
        assert len(sel.kept) == 2 and len(sel.dropped) == 0


def test_zero_budget_keeps_nothing():
    cands = [Candidate("a", 3, 2.0)]
    sel = KnapsackPolicy().select(cands, budget=0)
    assert sel.kept == [] and len(sel.dropped) == 1 and sel.used_tokens == 0
