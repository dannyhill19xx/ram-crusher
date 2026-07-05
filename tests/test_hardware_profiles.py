from calc.hardware_profiles import PROFILES, HardwareProfile


def test_profiles_present_and_ordered_fast_to_slow():
    for key in ("consumer_gpu", "cpu_only", "unified_memory"):
        assert key in PROFILES
        hp = PROFILES[key]
        assert isinstance(hp, HardwareProfile)
        bws = [t.bandwidth for t in hp.tiers]
        assert bws == sorted(bws, reverse=True)   # fastest first


def test_cpu_only_has_no_vram_tier():
    hp = PROFILES["cpu_only"]
    assert all("vram" not in t.name for t in hp.tiers)
    assert hp.compute == "cpu"


def test_cheap_laptop_profile_is_measured_and_slower_than_server():
    # Empirically calibrated from the method-C spike (SPIKE.md, 2026-07-05):
    # laptop-class weight-read bandwidth ~28 GB/s, well below the server DDR5 profile.
    hp = PROFILES["cheap_laptop"]
    assert hp.compute == "cpu"
    ram = [t for t in hp.tiers if t.name == "ram"][0]
    assert ram.bandwidth < PROFILES["cpu_only"].tiers[0].bandwidth
