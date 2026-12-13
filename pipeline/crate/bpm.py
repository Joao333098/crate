"""BPM resolution across sources and octaves (build spec §6.5)."""

from __future__ import annotations

from dataclasses import dataclass

AGREE = 0.02  # two estimates agree within ±2 %
WEIGHTS = {"tempocnn": 1.0, "rhythm": 0.8, "deezer": 0.6}
OCTAVE_CREDIT = 0.35  # a source whose ×2 or ÷2 agrees counts a little
# Prior on the tempo itself: 80–180 is most likely, 60–80 and 180–200 plausible, anything else rare.
DANCE_HIGH = 0.95  # Discogs-EffNet danceability sits near 1 for most dance music; 0.6 flipped Teardrop to 154
SLOW_OCTAVE_PENALTY = 0.6  # danceable tracks estimated below 90 BPM lean to the faster octave
MIN_BPM, MAX_BPM = 40.0, 250.0
# Corrections applied once energy and genre are known. All thresholds come from the user's library and old playlists.
# Very calm, barely danceable songs at 130+ are usually double time.
CALM_MIN_BPM = 130.0
CALM_MAX_ENERGY = 2
CALM_DANCE_BELOW = 0.95
# Only these genres are really this fast; elsewhere 145+ is usually double time, and in them under 90 is half time.
FAST_FAMILIES = {"techno", "trance", "breaks & bass"}
DOUBLE_TIME_FROM = 145.0
HALF_TIME_BELOW = 90.0
CORRECTED_CONFIDENCE = 0.45  # below 0.5 the apps show "≈"


@dataclass(frozen=True)
class BpmResult:
    bpm: float
    confidence: float
    candidates: list[float]


def _agrees(a: float, b: float) -> bool:
    return abs(a - b) <= AGREE * b


def _round(v: float) -> float:
    return round(v * 2) / 2


def prior(c: float) -> float:
    if 80 <= c <= 180:
        return 1.0
    if 60 <= c < 80 or 180 < c <= 200:
        return 0.7
    return 0.3


def resolve(
    tempocnn: float | None = None,
    rhythm: float | None = None,
    deezer: float | None = None,
    danceability: float | None = None,
) -> BpmResult | None:
    """Pick the most plausible BPM from the estimates. Returns None if there are none."""
    sources = {k: v for k, v in (("tempocnn", tempocnn), ("rhythm", rhythm), ("deezer", deezer)) if v and v > 0}
    if not sources:
        return None

    cands: list[float] = []
    for v in sources.values():
        for c in (v, v * 2, v / 2):
            if MIN_BPM <= c <= MAX_BPM and not any(_agrees(c, x) for x in cands):
                cands.append(c)

    def score(c: float) -> float:
        s = 0.0
        for name, v in sources.items():
            if _agrees(v, c):
                s += WEIGHTS[name]
            elif _agrees(v * 2, c) or _agrees(v / 2, c):
                s += WEIGHTS[name] * OCTAVE_CREDIT
        s *= prior(c)
        if danceability is not None and danceability >= DANCE_HIGH and c < 90:
            s *= SLOW_OCTAVE_PENALTY
        return s

    scored = sorted(((score(c), c) for c in cands), key=lambda x: (-x[0], x[1]))
    total = sum(s for s, _ in scored)
    best_score, best = scored[0]
    bpm = _round(best)
    octaves = [bpm] + [_round(x) for x in (bpm * 2, bpm / 2) if MIN_BPM <= x <= MAX_BPM]
    return BpmResult(bpm=bpm, confidence=round(best_score / total, 3) if total else 0.0, candidates=octaves)


def _corrected(detected: float, auto: dict, family: str | None) -> float:
    energy = auto.get("energy")
    dance = (auto.get("energy_features") or {}).get("danceability")
    calm = energy is not None and dance is not None and energy <= CALM_MAX_ENERGY and dance < CALM_DANCE_BELOW
    if calm and detected >= CALM_MIN_BPM:
        return _round(detected / 2)
    if family in FAST_FAMILIES:
        return _round(detected * 2) if detected < HALF_TIME_BELOW else detected
    if family and detected >= DOUBLE_TIME_FROM:
        return _round(detected / 2)
    return detected


def correct(library: dict) -> int:
    """Fix half/double-time readings in ``auto.bpm`` using energy and genre. Returns how many tracks changed.

    Always starts from the detected tempo (``bpm_candidates[0]``), so it is safe to repeat and undoes itself when a
    track's genre changes.
    """
    changed = 0
    for t in library.get("tracks", {}).values():
        auto = t.get("auto") or {}
        if auto.get("bpm") is None:
            continue
        detected = (auto.get("bpm_candidates") or [auto["bpm"]])[0]
        value = _corrected(detected, auto, t.get("family"))
        if value != detected and "bpm_conf" in auto:
            auto.setdefault("bpm_conf_detected", auto["bpm_conf"])
            auto["bpm_conf"] = min(auto["bpm_conf_detected"], CORRECTED_CONFIDENCE)
        elif value == detected and "bpm_conf_detected" in auto:
            auto["bpm_conf"] = auto.pop("bpm_conf_detected")
        if value != auto["bpm"]:
            auto["bpm"] = value
            changed += 1
    return changed
