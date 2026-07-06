"""Test the MQAR task construction (spike/hybrid_mqar.gen_batch): the recall numbers
only mean something if the task is built correctly — targets exactly at the query-key
positions, and each target is the value truly bound to that key in the pairs block."""
import numpy as np
import pytest

pytest.importorskip("torch")
from spike.hybrid_mqar import gen_batch, PAD_VAL, KEY0, VAL0, N_KEYS, N_VALS


def test_mqar_targets_only_at_query_positions_and_correctly_bound():
    n_pairs, n_queries, batch = 12, 5, 8
    x, y = gen_batch(batch, n_pairs, n_queries)
    L = 2 * n_pairs + 2 * n_queries
    assert x.shape == (batch, L) and y.shape == (batch, L)
    for b in range(batch):
        # rebuild the key->value binding from the pairs block
        bind = {}
        for i in range(n_pairs):
            k = int(x[b, 2 * i]) - KEY0
            v = int(x[b, 2 * i + 1]) - VAL0
            assert 0 <= k < N_KEYS and 0 <= v < N_VALS      # valid token ranges
            bind[k] = v
        # targets must be exactly the n_queries query-key positions
        nonpad = (y[b] != PAD_VAL).nonzero().flatten().tolist()
        assert len(nonpad) == n_queries
        for pos in nonpad:
            assert pos >= 2 * n_pairs and (pos - 2 * n_pairs) % 2 == 1   # query-KEY position
            qk = int(x[b, pos]) - KEY0                                    # the queried key
            assert bind[qk] == int(y[b, pos])                            # target == bound value


def test_distinct_keys_no_aliasing():
    # keys within a sequence are distinct (torch.randperm) so each query is unambiguous
    x, y = gen_batch(4, 20, 6)
    for b in range(4):
        keys = [int(x[b, 2 * i]) - KEY0 for i in range(20)]
        assert len(set(keys)) == len(keys)
