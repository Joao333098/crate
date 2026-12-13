"""Half/double-time by genre: outside techno, trance and breaks & bass, 145+ is taken as double time; inside them,
under 90 is taken as half time."""

import argparse
import json

from crate import bpm, cli


def track(value, family, stored=None):
    auto = {"bpm": value if stored is None else stored, "bpm_conf": 0.8, "bpm_candidates": [value, value / 2]}
    return {"status": "tagged", "family": family, "auto": auto}


def run(**tracks):
    lib = {"tracks": tracks}
    return bpm.correct(lib), {k: t["auto"]["bpm"] for k, t in lib["tracks"].items()}


def test_fast_reading_is_halved_outside_the_fast_genres():
    assert run(a=track(169.0, "reggae & dub"), b=track(145.0, "house")) == (2, {"a": 84.5, "b": 72.5})


def test_fast_genres_and_ordinary_tempos_are_left_alone():
    changed, out = run(
        techno=track(150.0, "techno"),
        trance=track(160.0, "trance"),
        dnb=track(174.0, "breaks & bass"),
        house=track(144.5, "house"),
        slow=track(70.0, "reggae & dub"),
        unknown=track(170.0, None),
    )
    assert changed == 0 and out["house"] == 144.5 and out["unknown"] == 170.0


def test_slow_reading_is_doubled_in_the_fast_genres():
    assert run(a=track(87.0, "breaks & bass"), b=track(81.0, "techno"), c=track(90.0, "techno"))[1] == {
        "a": 174.0,
        "b": 162.0,
        "c": 90.0,
    }


def test_a_genre_change_undoes_the_correction():
    lib = {"tracks": {"a": track(160.0, "rock & indie")}}
    bpm.correct(lib)
    a = lib["tracks"]["a"]
    assert a["auto"]["bpm"] == 80.0 and a["auto"]["bpm_conf"] == 0.45
    assert bpm.correct(lib) == 0  # repeatable
    a["family"] = "trance"
    assert bpm.correct(lib) == 1
    assert a["auto"]["bpm"] == 160.0 and a["auto"]["bpm_conf"] == 0.8


def test_already_halved_songs_are_judged_on_the_detected_tempo():
    assert run(a=track(150.0, "trance", stored=75.0))[1] == {"a": 150.0}


def test_consensus_command_applies_it(tmp_path, monkeypatch):
    lib = {"tracks": {"a": {"status": "tagged", "auto": {"bpm": 170.0, "styles": {"Reggae---Dub": 0.9}}}}}
    (tmp_path / "library.json").write_text(json.dumps(lib))
    monkeypatch.setattr(cli, "DATA", tmp_path)
    cli.cmd_consensus(argparse.Namespace())
    out = json.loads((tmp_path / "library.json").read_text())["tracks"]["a"]
    assert out["family"] == "reggae & dub" and out["auto"]["bpm"] == 85.0
