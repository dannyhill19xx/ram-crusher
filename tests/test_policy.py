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


def test_net_cost_prefers_local_over_remote_at_equal_relevance():
    local = Candidate("L", tokens=5, score=1.0, fetch_cost=0.0)
    remote = Candidate("R", tokens=5, score=1.0, fetch_cost=5.0)
    # token budget fits only one 5-token item; local has higher relevance-per-cost
    sel = KnapsackPolicy().select([remote, local], budget=5)
    assert [c.text for c in sel.kept] == ["L"]     # don't pay an RTT for what's local


def test_net_budget_caps_remote_fetches():
    cands = [Candidate(f"r{i}", tokens=2, score=1.0, fetch_cost=3.0) for i in range(5)]
    sel = KnapsackPolicy(net_budget=6.0).select(cands, budget=100)   # token budget ample
    assert len(sel.kept) == 2                       # net budget (6 / 3-per-fetch) caps to 2
    assert sel.used_net <= 6.0


def test_high_value_remote_is_worth_the_rtt():
    locals_ = [Candidate(f"L{i}", tokens=5, score=0.1, fetch_cost=0.0) for i in range(3)]
    remote_hi = Candidate("R", tokens=5, score=5.0, fetch_cost=5.0)
    sel = KnapsackPolicy(net_budget=10.0).select(locals_ + [remote_hi], budget=10)
    assert "R" in [c.text for c in sel.kept]        # high relevance justifies the fetch


def test_net_cost_backward_compatible_when_absent():
    # no fetch_cost, no net_budget -> identical to token-only knapsack
    cands = [Candidate("A", 10, 6.0), Candidate("B", 5, 4.0), Candidate("C", 5, 4.0)]
    sel = KnapsackPolicy().select(cands, budget=10)
    assert sum(c.score for c in sel.kept) == 8.0
