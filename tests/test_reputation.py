import pytest
from ramcrusher.reputation import PeerReputation, ProbeBook


def test_reputation_starts_trusting_and_decays_on_failure():
    rep = PeerReputation(alpha=0.5, threshold=0.5)
    assert rep.weight("p0") == 1.0            # optimistic default
    assert rep.trusted("p0")
    for _ in range(3):
        rep.record("p0", passed=False)        # repeated lies
    assert rep.weight("p0") < 0.5
    assert not rep.trusted("p0")


def test_reputation_recovers_on_success():
    rep = PeerReputation(alpha=0.5, threshold=0.5)
    rep.record("p0", passed=False)
    rep.record("p0", passed=False)
    low = rep.weight("p0")
    for _ in range(4):
        rep.record("p0", passed=True)
    assert rep.weight("p0") > low             # credibility can be earned back


def test_honest_peer_stays_trusted():
    rep = PeerReputation()
    for _ in range(5):
        rep.record("p1", passed=True)
    assert rep.weight("p1") == pytest.approx(1.0, abs=1e-6)
    assert rep.trusted("p1")


def test_probebook_check_detects_wrong_answer():
    pb = ProbeBook([("what is the vault code for zeta", "70707")])
    q, expected = pb.pick(0)
    assert pb.check(["... the vault code for zeta is 70707 ..."], expected) is True
    assert pb.check(["... the vault code for zeta is 99999 ..."], expected) is False
    assert pb.check([], expected) is False    # withholding also fails the probe
