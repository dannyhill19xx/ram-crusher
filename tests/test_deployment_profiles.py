"""Two shipped configurations, and the measurement that separates them.

The interesting claim is not "big box gets more context". It is that Q4_K_M is FASTER than IQ3_M
on the same model -- 2.8x on prefill, 1.6x on decode, measured twice on 2026-08-07 -- because
i-quants pay for their smaller file with an expensive dequantisation step, and prefill is
compute-bound. IQ3_M wins on exactly one axis, resident memory, and is the right choice only when
the box forces it.

That is worth pinning, because the intuition runs the other way ("smaller file, so lighter") and
this repository shipped IQ3_M as the default while describing it as the better model rather than
as the one that fits.
"""
import pytest

from service.config import (DEPLOYMENT_PROFILES, MODELS, PROFILE_BOUNDARY_BYTES, GB,
                            profile_for_ram)


def test_both_profiles_name_a_model_the_engine_knows():
    """A profile pointing at a key absent from MODELS would fail at load, on the customer's box."""
    for name, p in DEPLOYMENT_PROFILES.items():
        assert p["model_key"] in MODELS, f"profile {name} names unknown model {p['model_key']}"


def test_the_small_profile_fits_eight_gigabytes():
    """The whole point of the 8 GB profile. 4275 MiB measured peak against an 8 GB VM leaves under
    4 GB for the OS, the index and the embedder -- tight, and it must stay under the ceiling."""
    p = DEPLOYMENT_PROFILES["8gb"]
    assert p["measured_rss_peak_mib"] * 2 ** 20 < 8 * GB


def test_the_large_profile_does_not_fit_a_twelve_gigabyte_box_comfortably():
    """Why the boundary is 14 GB and not 12. At 8405 MiB measured peak a 12 GB box keeps ~3.6 GB
    for everything else, which is the same tightness the 8 GB profile already represents. Choosing
    12 would hand a customer the heavy profile on a box that cannot carry it."""
    peak = DEPLOYMENT_PROFILES["16gb"]["measured_rss_peak_mib"] * 2 ** 20
    assert peak > 12 * GB - int(4.5 * GB)
    assert PROFILE_BOUNDARY_BYTES >= int(14 * GB)


@pytest.mark.parametrize("gb,expected", [(4, "8gb"), (8, "8gb"), (12, "8gb"),
                                         (14, "16gb"), (16, "16gb"), (64, "16gb")])
def test_the_boundary_selects_the_profile_the_box_can_carry(gb, expected):
    assert profile_for_ram(gb * GB)["profile"] == expected


def test_undetectable_ram_falls_back_to_the_small_profile(monkeypatch):
    """Guessing high OOMs a small box; guessing low only costs speed. The asymmetry decides it."""
    import service.config as cfg
    monkeypatch.setattr(cfg, "detect_total_ram_bytes", lambda: None)
    assert cfg.profile_for_ram(None)["profile"] == "8gb"
    monkeypatch.setattr(cfg, "detect_total_ram_bytes", lambda: 0)
    assert cfg.profile_for_ram(None)["profile"] == "8gb"


def test_the_large_profile_is_faster_on_both_axes_not_just_roomier():
    """The finding that makes the split worth having, and the one that contradicts intuition.

    If a future measurement reverses this -- a faster i-quant kernel would do it -- the profiles
    need rethinking, not just renumbering: the 8 GB box would then be paying nothing for its
    memory saving, and the 16 GB profile's only remaining argument would be context length.
    """
    small, large = DEPLOYMENT_PROFILES["8gb"], DEPLOYMENT_PROFILES["16gb"]
    assert large["measured_prefill_tok_s"] > 2 * small["measured_prefill_tok_s"]
    assert large["measured_decode_tok_s"] > small["measured_decode_tok_s"]


def test_the_large_profile_reads_a_whole_contract_where_the_small_one_map_reduces():
    """8x the context is the quality half of the trade: a long contract analysed in one prompt
    keeps cross-references the map-reduce path has to stitch back together."""
    assert DEPLOYMENT_PROFILES["16gb"]["n_ctx"] >= 8 * DEPLOYMENT_PROFILES["8gb"]["n_ctx"]


def test_every_profile_says_why_it_exists():
    """These get read by whoever provisions the VM, not by whoever wrote them."""
    for name, p in DEPLOYMENT_PROFILES.items():
        assert p.get("why"), f"profile {name} has no rationale"
        assert len(p["why"]) > 30, f"profile {name}'s rationale is too thin to act on"
