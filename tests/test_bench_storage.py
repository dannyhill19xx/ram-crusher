"""Tests for the storage facts in the benchmark fingerprint.

Added 2026-07-30 after the question "can the disk degrade?" found that the harness recorded CPU,
RAM and SIMD but nothing about the disk — while this project's whole design writes its overflow
tier to NVMe. Two facts turned out to matter and both were invisible: how full the volume is, and
whether the OS pagefile shares it.
"""
from bench import fingerprint


def test_storage_facts_reports_capacity_and_free_fraction(tmp_path):
    facts = fingerprint.storage_facts((str(tmp_path),))
    drives = [k for k in facts if not k.startswith("_")]
    assert drives
    entry = facts[drives[0]]
    assert entry["total_bytes"] > 0
    assert 0.0 <= entry["free_fraction"] <= 1.0
    assert entry["free_bytes"] <= entry["total_bytes"]


def test_storage_facts_survives_a_bad_path():
    """A missing path must not take the whole fingerprint down — a benchmark that cannot start
    because of a disk probe is worse than one that reports less."""
    assert fingerprint.storage_facts(("/no/such/volume/at/all",)) in ({}, {"_pagefile_volumes": []}) \
        or "_pagefile_volumes" in fingerprint.storage_facts(("/no/such/volume/at/all",))


def test_collect_includes_storage():
    fp = fingerprint.collect(with_runtime=False)
    assert "storage" in fp


def test_storage_is_not_part_of_comparability():
    """Free space changes by the hour. Gating comparability on it would mark every run
    incomparable; a warning is the right strength."""
    fp = {"cpu": "x86", "cores_physical": 4, "simd": {"AVX2": True},
          "storage": {"E:": {"free_fraction": 0.03}}}
    assert "storage" not in fingerprint.comparable_key(fp)


# ------------------------------------------------------------------ warnings

def test_low_free_space_is_flagged():
    fp = {"storage": {"C:": {"free_fraction": 0.03, "total_bytes": 1, "free_bytes": 0}}}
    msgs = fingerprint.storage_warnings(fp)
    assert any("3% free" in m for m in msgs)


def test_healthy_free_space_is_not_flagged():
    fp = {"storage": {"E:": {"free_fraction": 0.58, "total_bytes": 1, "free_bytes": 1}}}
    assert fingerprint.storage_warnings(fp) == []


def test_pagefile_co_location_is_flagged():
    """The claim being guarded: 'never swap, offload to NVMe instead' assumes the offload target
    is not the swap target. On this box it is."""
    fp = {"storage": {"E:": {"free_fraction": 0.58, "shares_volume_with_pagefile": True}}}
    msgs = fingerprint.storage_warnings(fp)
    assert any("pagefile" in m for m in msgs)
    assert any("control, not bandwidth" in m for m in msgs)


def test_both_warnings_can_fire_together():
    fp = {"storage": {"C:": {"free_fraction": 0.02, "shares_volume_with_pagefile": True}}}
    assert len(fingerprint.storage_warnings(fp)) == 2


def test_warnings_ignore_the_metadata_key():
    fp = {"storage": {"_pagefile_volumes": ["E:"],
                      "E:": {"free_fraction": 0.58}}}
    assert fingerprint.storage_warnings(fp) == []


def test_warnings_tolerate_a_missing_storage_section():
    assert fingerprint.storage_warnings({}) == []
    assert fingerprint.storage_warnings({"storage": None}) == []


def test_warnings_tolerate_an_unknown_free_fraction():
    fp = {"storage": {"E:": {"free_fraction": None}}}
    assert fingerprint.storage_warnings(fp) == []
