"""Tests for src/svara.py (notation parsing + post-render re-pitching). CPU only:  pytest tests/test_svara.py

The audio tests need pyworld and are skipped without it. They cannot judge how a re-pitched chant
SOUNDS (that needs a real render and an ear); they check that each akṣara lands on its written note.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import svara as V  # noqa: E402

RV = "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज᳚म् ।\nहोता॑रं रत्न॒धात॑मम् ॥"
SR = 24000


# ---------------------------------------------------------------- notation
def test_parse_vedic_marks():
    clean, aks = V.parse_svara(RV)
    assert clean == "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम् ।\nहोतारं रत्नधातमम् ॥"
    assert [a.text for a in aks[:8]] == ["अ", "ग्नि", "मी", "ळे", "पु", "रो", "हि", "तं"]
    assert [a.svara for a in aks[:8]] == ["anudatta", "udatta", "svarita", "udatta"] * 2
    assert len(aks) == 24 and [a.pada for a in aks] == [0] * 16 + [1] * 8
    assert aks[15].text == "जम्" and aks[15].svara == "dirgha_svarita" and aks[15].target == (0.0, 1.0)
    assert aks[0].target == (-2.0, -2.0) and aks[2].target == (1.0, 1.0) and aks[1].target == (0.0, 0.0)


def test_levels_are_settable_and_weights_follow_chandas():
    _, aks = V.parse_svara("अ॒ग्निमी॑ळे", levels=dict(anudatta=-3, svarita=2))
    assert [a.target[0] for a in aks] == [-3, 0, 2, 0]
    assert [a.weight for a in aks] == [V.GURU_WEIGHT, V.LAGHU_WEIGHT, V.GURU_WEIGHT, V.GURU_WEIGHT]


def test_strip_svara_leaves_plain_text_alone():
    plain = "वसुदेवसुतं देवं कंसचाणूरमर्दनम् ।"
    assert V.strip_svara(plain) == plain
    assert not V._VEDIC_RE.search(V.strip_svara(RV))


def test_marks_survive_other_scripts():
    from indic_transliteration import sanscript as S
    kn = S.transliterate("अग्निमीळे", S.DEVANAGARI, S.KANNADA)
    kn = kn[0] + V.ANUDATTA + kn[1:]
    _, aks = V.parse_svara(kn)
    assert [a.svara for a in aks] == ["anudatta", "udatta", "udatta", "udatta"]


def test_sargam():
    assert V.parse_sargam("S r R g G m M P d D n N") == [(float(i),) * 2 for i in range(12)]
    assert V.parse_sargam("S' N, S>R - _ +2") == [(12.0, 12.0), (-1.0, -1.0), (0.0, 2.0), (2.0, 2.0), None, (2.0, 2.0)]
    with pytest.raises(ValueError):
        V.parse_sargam("S X")
    _, aks = V.with_sargam("राम राम", "S R G m")
    assert [a.target[0] for a in aks] == [0, 2, 4, 5]
    with pytest.raises(ValueError):
        V.with_sargam("राम राम", "S R")


# ---------------------------------------------------------------- audio
def _voice(notes_st, sa=170.0, syl=0.30, gap_after=None, gap=0.5, vib=0.25):
    """A crude sung voice: harmonics under a fixed formant-ish envelope, one note per syllable,
    a 40 ms dip between syllables and an optional silence after syllable index gap_after."""
    rng = np.random.default_rng(0)
    out, ph = [], 0.0
    n = int(syl * SR)
    env = np.ones(n)
    r = int(0.02 * SR)
    env[:r] = np.linspace(0.15, 1, r)
    env[-r:] = np.linspace(1, 0.15, r)
    for i, st in enumerate(notes_st):
        t = np.arange(n) / SR
        f = sa * 2 ** ((st + vib * np.sin(2 * np.pi * 5.5 * t)) / 12)
        phase = ph + 2 * np.pi * np.cumsum(f) / SR
        ph = phase[-1]
        y = sum(np.sin(k * phase) / k ** 1.3 for k in range(1, 20))
        out.append(0.2 * env * y + 0.001 * rng.standard_normal(n))
        if gap_after is not None and i == gap_after:
            out.append(0.0005 * rng.standard_normal(int(gap * SR)))
    lead = 0.0005 * rng.standard_normal(int(0.1 * SR))
    return np.concatenate([lead] + out + [lead])


def _medians(y, aks, sa):
    f0, _ = V.analyse_f0(y, SR)
    return [12 * np.log2(V._akshara_median(f0, a) / sa) for a in aks]


@pytest.fixture(scope="module")
def pw():
    return pytest.importorskip("pyworld")


def test_placement_respects_pada_gap(pw):
    _, aks = V.with_sargam("रामो राजमणिः ।\nसदा विजयते ॥", " ".join(["S"] * 12))
    y = _voice([0] * 12, gap_after=5)
    V.place_aksharas(y, SR, aks)
    assert aks[5].t1 <= 0.1 + 6 * 0.30 + 0.03                 # pāda 1 ends where the sound does
    assert aks[6].t0 >= 0.1 + 6 * 0.30 + 0.5 - 0.03           # pāda 2 starts after the silence
    assert all(a.t1 > a.t0 for a in aks)
    assert all(abs(b.t0 - a.t1) < 1e-9 for a, b in zip(aks[:5], aks[1:6]))


def test_repitch_hits_written_notes(pw):
    # the "render" sings everything near Sa with its own wandering; we ask for a real melody
    sung = [0.3, -0.4, 0.2, 0.5, -0.3, 0.1, -0.2, 0.4]
    want = "S R G m G R S n,"
    _, aks = V.with_sargam("कमलनयन हरे", want)
    for a in aks:
        a.weight = 1.0                                         # the fake voice is isochronous
    y = _voice(sung)
    out, rep = V.repitch(y, SR, aks, sa_hz=170.0, verify=True)
    assert out.dtype == np.float32 and len(out) == len(y)
    got = [a.result_st for a in aks]
    target = [t[0] for t in V.parse_sargam(want)]
    assert np.max(np.abs(np.array(got) - target)) < 0.30, got  # within 30 cents on every akṣara
    assert rep["clamped"] == 0 and np.abs(out).max() <= np.abs(y).max() + 1e-6


def test_vedic_three_tone_and_glide(pw):
    clean, aks = V.parse_svara("अ॒ग्निमी॑ळे पु॒रोहि॑तम् ऋ॒त्विज᳚म्")
    for a in aks:
        a.weight = 1.0
    y = _voice([0.0] * len(aks))
    out, _ = V.repitch(y, SR, aks, sa_hz=170.0, verify=True)
    for a in aks[:-1]:
        assert abs(a.result_st - a.target[0]) < 0.30, (a.text, a.result_st)
    f0, _ = V.analyse_f0(out, SR)
    last = aks[-1]
    seg = f0[int(last.t0 / V.FRAME_S):int(last.t1 / V.FRAME_S)]
    seg = 12 * np.log2(seg[seg > 0] / 170.0)
    assert seg[len(seg) // 5] < 0.45 < 0.55 < seg[-len(seg) // 5]   # dīrgha svarita rises Sa -> svarita


def test_unmarked_verse_is_returned_untouched(pw):
    _, aks = V.parse_svara("राम राम")
    y = _voice([0.0] * 4, vib=0.0)
    out, rep = V.repitch(y, SR, aks, flatten=0.0)
    assert rep["max_shift_st"] < 0.05 and np.allclose(out, y.astype(np.float32))


def test_strength_and_clamp(pw):
    _, aks = V.with_sargam("राम राम", "S S' S S")
    for a in aks:
        a.weight = 1.0
    y = _voice([0.0] * 4)
    _, rep = V.repitch(y, SR, aks, sa_hz=170.0, verify=True)
    assert rep["clamped"] == 1 and abs(aks[1].result_st - 7.0) < 0.4     # octave clamped to max_shift
    _, aks = V.with_sargam("राम राम", "S G S S")
    for a in aks:
        a.weight = 1.0
    V.repitch(y, SR, aks, sa_hz=170.0, strength=0.5, verify=True)
    assert abs(aks[1].result_st - 2.0) < 0.3                             # half-way to Ga


def test_render_with_svara_strips_marks_before_the_tts(pw):
    seen = {}

    class Fake:
        def render_one(self, text, meter, seed=60):
            seen.update(text=text, meter=meter, seed=seed)
            return SR, _voice([0.0] * 8).astype(np.float32)

    sr, out, rep = V.render_with_svara(Fake(), "अ॒ग्निमी॑ळे पु॒रोहि॑तं", "gadya", seed=7)
    assert seen == dict(text="अग्निमीळे पुरोहितं", meter="gadya", seed=7)
    assert sr == SR and len(rep["aksharas"]) == 8 and "Sa =" in V.format_report(rep)


def test_real_recording(pw):
    """One of the bank's chanted references: impose an alternating three-tone pattern and check the
    voiced akṣaras move onto it. Boundaries here are estimated, so the bar is looser."""
    sf = pytest.importorskip("soundfile")
    import json
    bank = json.load(open(os.path.join(ROOT, "src", "reference_bank", "bank.json"), encoding="utf-8"))
    e = bank["anuṣṭubh"]
    y, sr = sf.read(os.path.join(ROOT, "src", "reference_bank", e["wav"]))
    _, aks = V.with_sargam(e["ref_text"], " ".join(["n,", "S", "r", "S"] * 4))
    out, rep = V.repitch(y, sr, aks, verify=True)
    assert len(out) == len(y) and np.isfinite(out).all()
    err = [abs(a.result_st - a.target[0]) for a in aks if a.result_st is not None]
    assert len(err) >= 14 and np.median(err) < 0.35 and np.mean(np.array(err) < 1.0) >= 0.85, err


# ---------------------------------------------------------------- note-based mode
def _spread_mid(y, aks, sa, frac=0.6):
    """p90-p10 of the pitch (semitones) over the middle frac of each akṣara."""
    f0, _ = V.analyse_f0(y, SR)
    out = []
    for a in aks:
        i0, i1 = int(a.t0 / V.FRAME_S), int(a.t1 / V.FRAME_S)
        m = int((i1 - i0) * (1 - frac) / 2)
        seg = f0[i0 + m:i1 - m]
        seg = 12 * np.log2(seg[seg > 0] / sa)
        out.append(float(np.percentile(seg, 90) - np.percentile(seg, 10)))
    return out


def test_notes_hit_written_notes_and_hold_level(pw):
    sung = [0.3, -0.4, 0.2, 0.5, -0.3, 0.1, -0.2, 0.4]
    want = "S R G m G R S n,"
    _, aks = V.with_sargam("कमलनयन हरे", want)
    for a in aks:
        a.weight = 1.0
    y = _voice(sung, vib=0.4)
    out, rep = V.repitch_notes(y, SR, aks, sa_hz=170.0, verify=True)
    target = [t[0] for t in V.parse_sargam(want)]
    got = [a.result_st for a in aks]
    assert len(out) == len(y) and rep["clamped"] == 0
    assert np.max(np.abs(np.array(got) - target)) < 0.20, got
    # with keep_drift=0 the slow in-syllable wobble is removed: level notes, unlike the shift mode
    _, aks2 = V.with_sargam("कमलनयन हरे", want)
    _, aks3 = V.with_sargam("कमलनयन हरे", want)
    for a in aks2 + aks3:
        a.weight = 1.0
    shifted, _ = V.repitch(y, SR, aks2, sa_hz=170.0)
    level, _ = V.repitch_notes(y, SR, aks3, sa_hz=170.0, keep_drift=0.0, keep_detail=0.25)
    assert np.median(_spread_mid(level, aks3, 170.0)) < 0.5 * np.median(_spread_mid(shifted, aks2, 170.0))
    # the default keeps some of the voice's own movement, but still less than the shift mode
    assert np.median(_spread_mid(out, aks, 170.0)) < np.median(_spread_mid(shifted, aks2, 170.0))


def test_notes_change_on_the_join_not_after_it(pw):
    _, aks = V.with_sargam("राम", "S G")                      # Sa then 4 semitones up
    for a in aks:
        a.weight = 1.0
    y = _voice([0.0, 0.0], vib=0.0)
    out, _ = V.repitch_notes(y, SR, aks, sa_hz=170.0, transition_ms=50.0, keep_detail=0.0)
    f0, _ = V.analyse_f0(out, SR)
    st = lambda t: 12 * np.log2(np.median([f for f in f0[int(t / V.FRAME_S) - 1:int(t / V.FRAME_S) + 2] if f > 0]) / 170.0)
    j = aks[1].t0
    assert 1.0 < st(j) < 3.0                                  # mid-way at the join (centred S-curve)
    assert abs(st(j + 0.04) - 4.0) < 0.3                      # on the new note 40 ms later
    assert abs(st(j - 0.04)) < 0.3                            # still on the old note 40 ms before


def test_refine_boundaries_finds_the_consonant(pw):
    _, aks = V.with_sargam("राम", "S S")
    aks[0].weight, aks[1].weight = 1.0, 1.4                   # proportional split lands ~40 ms early
    y = _voice([0.0, 0.0], vib=0.0)
    V.place_aksharas(y, SR, aks, snap=False)
    assert abs(aks[1].t0 - 0.40) > 0.03
    V.refine_boundaries(y, SR, aks)
    assert abs(aks[1].t0 - 0.40) < 0.015 and aks[0].t1 == aks[1].t0
    assert all(a.t1 > a.t0 for a in aks)
