"""Tests for the contamination guard.

The guard's whole value is in its edge cases: it must not call a busy box clean, must not
call ITS OWN benchmark load "contamination", and must say "I don't know" rather than "clean"
when it cannot measure.
"""
from bench import guard


class _FakePsutil:
    """Minimal psutil stand-in: scripted system load, own load, and an optional child."""

    def __init__(self, system_load, own_load=0.0, child_load=0.0, n_logical=8):
        self._system = system_load
        self._own = own_load
        self._child = child_load
        self._n = n_logical

    def cpu_percent(self, interval=None):
        return self._system

    def cpu_count(self, logical=True):
        return self._n

    def virtual_memory(self):
        return type("VM", (), {"available": 4_000_000_000, "total": 16_000_000_000})()

    def Process(self, pid=None):
        outer = self

        class _Child:
            def cpu_percent(self, interval=None):
                return outer._child

        class _Proc:
            def cpu_percent(self, interval=None):
                return outer._own

            def children(self, recursive=False):
                return [_Child()] if outer._child else []

        return _Proc()


def _report(fake, quiet_pct=25.0, n_logical=8):
    """One synchronous sample -> report. Threads would make assertions racy; what is under
    test is the ARITHMETIC (external = system - own-tree, clamped at 0), not the polling."""
    w = guard.LoadWitness(quiet_pct=quiet_pct, sample_interval=0.0)
    w.sample_once(fake, fake.Process(), n_logical)
    return w.report()


def test_own_cpu_includes_children_and_normalises():
    fake = _FakePsutil(0.0, own_load=400.0, child_load=400.0)
    # 400% (self) + 400% (child) of one core each, over 8 logical cores => 100% system-scale
    assert guard._own_cpu_pct(fake.Process(), 8) == 100.0


def test_own_cpu_survives_a_child_that_exited_mid_sample():
    class _Dead:
        def cpu_percent(self, interval=None):
            raise RuntimeError("NoSuchProcess")

    class _Proc:
        def cpu_percent(self, interval=None):
            return 800.0

        def children(self, recursive=False):
            return [_Dead()]

    assert guard._own_cpu_pct(_Proc(), 8) == 100.0      # dead child contributes 0, no crash


def test_own_benchmark_load_is_not_contamination():
    """System at 100% while OUR process tree accounts for all of it => clean."""
    rep = _report(_FakePsutil(100.0, own_load=800.0))
    assert rep["contaminated"] is False
    assert rep["external_cpu_pct_peak"] == 0.0


def test_external_load_is_flagged():
    """System at 100% but our tree only 50% => the other 50% belongs to somebody else."""
    rep = _report(_FakePsutil(100.0, own_load=400.0))
    assert rep["contaminated"] is True
    assert rep["external_cpu_pct_peak"] == 50.0


def test_external_load_below_threshold_is_clean():
    rep = _report(_FakePsutil(100.0, own_load=760.0))   # external = 100 - 95 = 5%
    assert rep["contaminated"] is False
    assert rep["external_cpu_pct_peak"] == 5.0


def test_negative_external_is_clamped_to_zero():
    """Sampling skew can make own > system; that is 0 external, never negative."""
    rep = _report(_FakePsutil(50.0, own_load=800.0))
    assert rep["external_cpu_pct_peak"] == 0.0


def test_unmeasurable_own_load_attributes_nothing_to_us():
    """If our own load cannot be read, own=0 -> all system load reads as external.
    Over-reporting contamination is the safe direction: it invalidates a number rather
    than blessing a contaminated one."""
    class _Broken:
        def cpu_percent(self, interval=None):
            raise RuntimeError("access denied")

        def children(self, recursive=False):
            return []

    w = guard.LoadWitness(quiet_pct=25.0, sample_interval=0.0)
    w.sample_once(_FakePsutil(90.0), _Broken(), 8)
    assert w.report()["contaminated"] is True


def test_no_samples_reports_unknown_not_clean():
    rep = guard.LoadWitness().report()
    assert rep["contaminated"] is None          # absence of evidence != evidence of quiet
    assert rep["reason"] == "no-samples"


def test_peak_not_mean_decides_contamination():
    """A short burst of interference is enough to invalidate a run, so the PEAK gates."""
    w = guard.LoadWitness(quiet_pct=25.0, sample_interval=0.0)
    w.samples = [0.0, 0.0, 0.0, 90.0]
    rep = w.report()
    assert rep["contaminated"] is True
    assert rep["external_cpu_pct_peak"] == 90.0
    assert rep["external_cpu_pct_mean"] == 22.5     # mean alone would have passed


def test_witness_does_not_swallow_exceptions():
    try:
        with guard.LoadWitness():
            raise RuntimeError("measured section failed")
    except RuntimeError as ex:
        assert "measured section failed" in str(ex)
    else:                                        # pragma: no cover
        raise AssertionError("LoadWitness suppressed the exception")


def test_cpu_load_without_psutil_is_none(monkeypatch):
    monkeypatch.setattr(guard, "_psutil", lambda: None)
    assert guard.cpu_load(interval=0.01) is None
    assert guard.available_ram_bytes() is None
    rep = guard.wait_for_quiet(timeout_s=0.01, log=None)
    assert rep["quiet"] is False and rep["reason"] == "psutil-absent"


def test_witness_without_psutil_still_works_as_context_manager(monkeypatch):
    monkeypatch.setattr(guard, "_psutil", lambda: None)
    with guard.LoadWitness() as w:
        pass
    assert w.report()["contaminated"] is None


def test_wait_for_quiet_returns_immediately_when_idle(monkeypatch):
    monkeypatch.setattr(guard, "cpu_load", lambda interval=1.0: 3.0)
    rep = guard.wait_for_quiet(quiet_pct=25.0, timeout_s=5.0, log=None)
    assert rep["quiet"] is True and rep["load_pct"] == 3.0


def test_wait_for_quiet_gives_up_rather_than_hanging(monkeypatch):
    monkeypatch.setattr(guard, "cpu_load", lambda interval=1.0: 99.0)
    rep = guard.wait_for_quiet(quiet_pct=25.0, timeout_s=0.05, interval=0.01, log=None)
    assert rep["quiet"] is False            # measure-and-mark beats never producing a number
