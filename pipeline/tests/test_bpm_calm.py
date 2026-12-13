"""Calm, barely danceable tracks detected at 130+ are usually double time (energy is only known after analysis)."""

import argparse
import json

from crate import bpm, cli


def track(value, energy, danceability, conf=0.8):
    return {
        "status": "tagged",
        "auto": {
            "bpm": value,
            "bpm_conf": conf,
            "bpm_candidates": [value, value * 2, value / 2],
            "energy": energy,
            "energy_features": {"danceability": danceability},
        },
    }


def halve(**tracks):
    lib = {"tracks": tracks}
    return bpm.halve_calm(lib), {k: t["auto"]["bpm"] for k, t in lib["tracks"].items()}


def test_calm_fast_track_is_halved():
    assert halve(a=track(155.0, 1, 0.64), b=track(130.0, 2, 0.94)) == (2, {"a": 77.5, "b": 65.0})


def test_half_is_rounded_like_other_tempos():
    assert halve(a=track(134.5, 1, 0.5))[1] == {"a": 67.0}


def test_other_tracks_are_left_alone():
    changed, out = halve(
        lively=track(150.0, 3, 0.5),
        danceable=track(140.0, 2, 0.95),  # quiet but clearly a dance beat
        slow=track(129.5, 1, 0.2),
    )
    assert changed == 0 and out == {"lively": 150.0, "danceable": 140.0, "slow": 129.5}


def test_halved_value_is_marked_uncertain_and_keeps_the_original():
    lib = {"tracks": {"a": track(150.0, 1, 0.5, conf=0.8), "b": track(150.0, 1, 0.5, conf=0.2)}}
    bpm.halve_calm(lib)
    a = lib["tracks"]["a"]["auto"]
    assert a["bpm_conf"] == 0.45 and 150.0 in a["bpm_candidates"]  # apps show "≈" below 0.5
    assert lib["tracks"]["b"]["auto"]["bpm_conf"] == 0.2


def test_running_twice_changes_nothing_more():
    lib = {"tracks": {"a": track(200.0, 1, 0.5)}}
    assert bpm.halve_calm(lib) == 1
    assert bpm.halve_calm(lib) == 0 and lib["tracks"]["a"]["auto"]["bpm"] == 100.0


def test_missing_data_is_skipped():
    assert bpm.halve_calm({"tracks": {"a": {"status": "pending"}, "b": {"auto": {"bpm": 150.0}}}}) == 0


def test_energy_command_applies_it(tmp_path, monkeypatch):
    features = {"arousal": 1.0, "loudness": -20.0, "onset_rate": 1.0, "danceability": 0.5}
    calm = {"status": "tagged", "auto": {"bpm": 150.0, "energy_features": features}}
    (tmp_path / "library.json").write_text(json.dumps({"tracks": {"a": calm}}))
    monkeypatch.setattr(cli, "DATA", tmp_path)
    cli.cmd_energy(argparse.Namespace())
    assert json.loads((tmp_path / "library.json").read_text())["tracks"]["a"]["auto"]["bpm"] == 75.0
