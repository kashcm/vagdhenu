"""The shared onset gate keeps soft pāda onsets (same gate as #21). Synthetic audio, no weights:
pytest tests/test_onset_gate.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import chant_text as C  # noqa: E402

SR = C.SR


def _clip(attack_s):
    """0.3 s of silence, a vowel-like tone whose level rises from -60 dB over attack_s, 0.6 s held."""
    rng = np.random.default_rng(0)
    sil = 1e-5 * rng.standard_normal(int(0.3 * SR))
    n_a, n_h = int(attack_s * SR), int(0.6 * SR)
    t = np.arange(n_a + n_h) / SR
    env = np.concatenate([10 ** (np.linspace(-60, 0, n_a) / 20), np.ones(n_h)])
    tone = 0.3 * env * np.sin(2 * np.pi * 180 * t)
    return np.concatenate([sil, tone, sil]).astype(np.float32), len(sil)


def test_slow_attack_is_not_cut():
    au, onset = _clip(attack_s=0.06)
    n_tone = len(au) - 2 * onset                                  # attack + hold
    s = C._onset(au, soft=True)
    start = max(0, s - int(C.GATE_LEAD_SOFT * SR))
    assert start <= onset                                         # the cut is before the attack starts
    out = C.gate(au, soft=True)
    assert len(out) >= n_tone                                     # so the whole tone is kept
    assert 20 * np.log10(np.sqrt((out[:int(0.02 * SR)] ** 2).mean()) + 1e-12) < -70   # and it starts quiet


def test_lead_and_offset():
    au, onset = _clip(attack_s=0.01)
    s = C._onset(au)
    assert abs(s - onset) < int(0.03 * SR)
    out = C.gate(au)
    assert len(out) < len(au)                                     # leading and trailing silence trimmed
    assert len(out) >= len(au) - 2 * onset                        # but not the tone


def test_fric_and_halant_still_accepted():
    au, _ = _clip(attack_s=0.03)
    assert np.array_equal(C.gate(au, fric=True), C.gate(au, soft=True))
    assert len(C.gate(au, halant=True)) >= len(C.gate(au))       # halant keeps more of the tail


def test_stitch_keeps_total_length():
    """_stitch in the MLX renderer (render_core has the same body): the longer lead comes out of the gap."""
    pytest.importorskip("mlx.core")
    from vagdhenu_mlx.renderer import Renderer
    a, _ = _clip(attack_s=0.03)
    gaps = [np.zeros(int(0.55 * SR), dtype=np.float32)] * 2
    one = Renderer._stitch(None, [a], gaps, [True])
    assert np.array_equal(one, C.gate(a, soft=True))              # one pāda: just the gate
    three = Renderer._stitch(None, [a, a, a], gaps, [True, False, True])
    g_soft, g_hard = len(C.gate(a, soft=True)), len(C.gate(a))
    trimmed = 2 * len(gaps[0]) - int((C.GATE_LEAD - 0.03) * SR) - int((C.GATE_LEAD_SOFT - 0.03) * SR)
    assert len(three) == 2 * g_soft + g_hard + trimmed
    short = [np.zeros(int(0.10 * SR), dtype=np.float32)]          # a gap under the 150 ms floor is kept whole
    two = Renderer._stitch(None, [a, a], short, [False, False])
    assert len(two) == 2 * len(C.gate(a)) + len(short[0])


def test_soft_onset_classification():
    assert C.soft_onset("उत्तिष्ठत जाग्रत")              # vowel
    assert C.soft_onset("सत्यमेव जयते")                  # sibilant
    assert C.soft_onset("मातृदेवो भव")                   # nasal
    assert not C.soft_onset("कृष्णं वन्दे")              # voiceless stop
