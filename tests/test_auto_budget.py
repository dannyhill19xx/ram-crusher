from service.config import GB, MODELS, auto_budget


def test_reserves_headroom_below_total():
    b = auto_budget(16 * GB, "qwen2.5-3b")
    assert b["ram_budget_bytes"] < 16 * GB              # OS/page-cache headroom reserved
    assert b["total_ram_bytes"] == 16 * GB


def test_n_ctx_clamped_and_multiple_of_512():
    b = auto_budget(64 * GB, "qwen2.5-3b")
    assert 2048 <= b["n_ctx"] <= 131072
    assert b["n_ctx"] % 512 == 0


def test_more_ram_gives_at_least_as_much_context():
    small = auto_budget(8 * GB, "qwen2.5-3b")["n_ctx"]
    big = auto_budget(32 * GB, "qwen2.5-3b")["n_ctx"]
    assert big >= small                                # monotonic in RAM


def test_weights_dont_fit_floors_context():
    # 4 GB box, 7B weights (~4.7 GB) don't fit the budget -> n_ctx floors, no crash
    b = auto_budget(4 * GB, "qwen2.5-7b")
    assert b["n_ctx"] == 2048


def test_falls_back_when_no_ram_detected():
    b = auto_budget(0, "qwen2.5-3b")                   # detection failed -> 8 GB default assumption
    assert b["ram_budget_bytes"] > 0 and b["n_ctx"] >= 2048
