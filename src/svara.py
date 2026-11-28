"""Svara notation for Vāgdhenu: parse a notated verse, then re-pitch a finished render to it.

The DiT has no pitch input (a text-side svara conditioner is inert, TECH_REPORT §14), so a written
svara cannot be given to the model. This module applies it AFTER synthesis instead:

    1. parse   notated text -> clean text + one pitch target per akṣara (semitones from Sa)
    2. render  the clean text exactly as today (render_core / vagdhenu_mlx, untouched)
    3. time    place the akṣaras on the audio (mātrā-proportional over the voiced spans)
    4. shift   move each akṣara's measured pitch onto its target (WORLD analysis/resynthesis),
               gliding between akṣaras; spectral envelope and timing are kept

Two notations:
  * Vedic accents written in the text:  ॒ anudātta   ॑ svarita   ᳚ dīrgha svarita, unmarked =
    udātta/pracaya.  "अ॒ग्निमी॑ळे पु॒रोहि॑तं"
  * sargam, one token per akṣara, alongside plain text:  "S R G m P d N S'"  (see parse_sargam)

Use from Python:
    from svara import render_with_svara
    sr, audio, report = render_with_svara(renderer, "अ॒ग्निमी॑ळे पु॒रोहि॑तं ...", meter="gadya")
or on an existing wav:
    python src/svara.py --wav in.wav --text "अ॒ग्निमी॑ळे ..." --out out.wav

Needs numpy + pyworld (pip install pyworld); soundfile for the CLI. No torch, no GPU.
"""
import math
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ── notation ────────────────────────────────────────────────────────────────────────────
ANUDATTA, SVARITA, DIRGHA_SVARITA = "॒", "॑", "᳚"
_MARK_NAME = {ANUDATTA: "anudatta", SVARITA: "svarita", DIRGHA_SVARITA: "dirgha_svarita"}
# every combining Vedic tone sign we may meet: the three we interpret plus the rest of the
# Devanagari (0951-0954) and Vedic Extensions (1CD0-1CFF) blocks, which are stripped and ignored
_VEDIC_RE = re.compile("[॑-॔᳐-᳿꣠-꣱]")

# Semitones from Sa (the udātta level). The three-tone recitation is commonly transcribed as a
# whole tone below and a semitone above the middle tone; schools differ, so this is a setting.
DEFAULT_LEVELS = {"anudatta": -2.0, "udatta": 0.0, "svarita": 1.0}

_VIRAMA = "्"
_INDEP_VOWEL = re.compile("[ऄ-औॠॡॲ-ॷ]")
_CONSONANT = re.compile("[क-हक़-य़ॸ-ॿ]")
_NUKTA = "़"
_OM = "ॐ"

# guru:laghu duration ratio of the production voice's chant (TECH_REPORT §8c, MFA d_gt median)
GURU_WEIGHT, LAGHU_WEIGHT = 1.75, 1.0

_SARGAM = {"S": 0, "r": 1, "R": 2, "g": 3, "G": 4, "m": 5, "M": 6, "P": 7, "d": 8, "D": 9, "n": 10, "N": 11}


@dataclass
class Akshara:
    """One syllable of the verse with its pitch target.

    target is None (leave the rendered pitch alone) or (start, end) in semitones from Sa; start
    != end is a glide across the akṣara."""
    text: str
    weight: float = LAGHU_WEIGHT
    pada: int = 0
    svara: str = "udatta"
    target: tuple | None = None
    t0: float = 0.0
    t1: float = 0.0
    measured_st: float | None = None      # median pitch before shifting, semitones from Sa
    result_st: float | None = None        # median pitch after shifting (filled by verify=True)


def strip_svara(text: str) -> str:
    """Remove every Vedic tone mark; what is left is what the TTS front end should see."""
    return _VEDIC_RE.sub("", text)


def _to_deva(text: str) -> str:
    """Any Indic script -> Devanagari, keeping the tone marks (which are script-independent
    code points that a transliterator may drop or misplace)."""
    import prep_text as PT
    if PT.detect_script(text) == PT.sanscript.DEVANAGARI:
        return text
    out = []
    for part in re.split("(%s)" % _VEDIC_RE.pattern, text):
        out.append(part if _VEDIC_RE.fullmatch(part or "") else PT.to_deva(part) if part else "")
    return "".join(out)


def _nuclei(deva: str):
    """Walk Devanagari text and yield (akṣara text, [tone marks]) per vowel nucleus.

    A nucleus is an independent vowel, ॐ, or a consonant that carries a vowel (i.e. is not
    followed by virāma). Consonants with virāma lead into the next nucleus; a verse-final halant
    consonant, modifiers (ं ः ँ) and tone marks attach to the nucleus before them."""
    out, pending = [], ""
    n = len(deva)
    i = 0
    while i < n:
        c = deva[i]
        if _VEDIC_RE.fullmatch(c):
            if out:
                out[-1][1].append(c)
        elif _CONSONANT.fullmatch(c):
            j = i + 1
            if j < n and deva[j] == _NUKTA:
                j += 1
            k = j
            while k < n and _VEDIC_RE.fullmatch(deva[k]):   # a mark typed before the virāma
                k += 1
            if k < n and deva[k] == _VIRAMA:
                pending += deva[i:j] + _VIRAMA
                if out:
                    out[-1][1].extend(deva[j:k])
                i = k + 1
                continue
            out.append([pending + deva[i:j], []])
            pending = ""
            i = j
            continue
        elif _INDEP_VOWEL.fullmatch(c) or c == _OM:
            out.append([pending + c, []])
            pending = ""
        elif c.isspace() or c in "।॥|":
            if pending and out:                              # word/verse-final halant = coda
                out[-1][0] += pending
                pending = ""
        elif out and not pending:
            out[-1][0] += c                                  # mātrā, anusvāra, visarga, avagraha…
        else:
            pending += c
        i += 1
    if pending and out:
        out[-1][0] += pending
    return [(t, m) for t, m in out]


def _split_padas_keep(deva: str):
    """Pieces of the verse separated by newline or daṇḍa, as the renderer's split_padas does."""
    pieces = []
    for line in deva.replace("॥", "।").replace("|", "।").splitlines():
        for seg in line.split("।"):
            if strip_svara(seg).strip():
                pieces.append(seg.strip())
    return pieces


def _weights(clean_deva: str, n: int):
    """Laghu/guru duration weight per akṣara from the existing chandas tools; uniform if the
    syllabifier disagrees with the nucleus count (unusual text) or the tools are unavailable."""
    try:
        from indic_transliteration import sanscript
        from tts_syllabify import syllabify
        from tts_weight import tag_weights
        d = "".join(c for c in clean_deva if not (c.isdigit() or ("०" <= c <= "९")) and c not in "\"'“”‘’()।॥|")
        syls = syllabify(re.sub(r"\s+", " ", sanscript.transliterate(d, sanscript.DEVANAGARI, sanscript.SLP1)).strip())
        tag_weights(syls)
        if len(syls) == n:
            return [GURU_WEIGHT if s.get("weight") == "G" else LAGHU_WEIGHT for s in syls]
    except Exception:
        pass
    return [LAGHU_WEIGHT] * n


def parse_svara(text: str, levels: dict | None = None):
    """Vedic-accented verse (any Indic script) -> (clean text for the TTS, [Akshara]).

    Unmarked akṣaras are udātta/pracaya at Sa. A dīrgha svarita (᳚) starts at Sa and rises to the
    svarita level across the akṣara."""
    lv = dict(DEFAULT_LEVELS, **(levels or {}))
    deva = _to_deva(text)
    aks = []
    for p, piece in enumerate(_split_padas_keep(deva)):
        nuc = _nuclei(piece)
        w = _weights(strip_svara(piece), len(nuc))
        for (t, marks), wt in zip(nuc, w):
            names = [_MARK_NAME[m] for m in marks if m in _MARK_NAME]
            name = names[-1] if names else "udatta"
            if name == "dirgha_svarita":
                tgt = (lv["udatta"], lv["svarita"])
            else:
                tgt = (lv[name], lv[name])
            aks.append(Akshara(text=t, weight=wt, pada=p, svara=name, target=tgt))
    return strip_svara(text), aks


def parse_sargam(notes: str):
    """Sargam string -> list of targets, one per akṣara.

    Tokens are separated by spaces: S r R g G m M P d D n N (lower-case komal, M = tīvra Ma),
    with ' for the upper and , for the lower octave (S'  N,). A signed number (+2, -1.5) is
    semitones from Sa. "-" holds the previous note, "_" leaves that akṣara's pitch as rendered.
    A glide is written from>to, e.g. S>R."""
    def one(tok):
        m = re.fullmatch(r"([SrRgGmMPdDnN])([',]*)", tok)
        if m:
            return float(_SARGAM[m.group(1)] + 12 * m.group(2).count("'") - 12 * m.group(2).count(","))
        if re.fullmatch(r"[+-]?\d+(\.\d+)?", tok):
            return float(tok)
        raise ValueError(f"unknown sargam token '{tok}'")

    out, prev = [], None
    for tok in notes.replace("|", " ").split():
        if tok == "_":
            out.append(None)
            continue
        if tok == "-":
            if prev is None:
                raise ValueError("'-' (hold) has no previous note")
            out.append((prev, prev))
            continue
        a, _, b = tok.partition(">")
        tgt = (one(a), one(b) if b else one(a))
        out.append(tgt)
        prev = tgt[1]
    return out


def with_sargam(text: str, notes: str):
    """Plain (unaccented) verse + sargam string -> (clean text, [Akshara])."""
    clean, aks = parse_svara(strip_svara(text))
    tg = parse_sargam(notes)
    if len(tg) != len(aks):
        raise ValueError(f"{len(tg)} notes for {len(aks)} akṣaras: " + " ".join(a.text for a in aks))
    for a, t in zip(aks, tg):
        a.target, a.svara = t, "sargam"
    return clean, aks


# ── timing ──────────────────────────────────────────────────────────────────────────────
FRAME_S = 0.005


def _frame_rms(y, sr, win_s=0.020):
    hop, win = int(round(FRAME_S * sr)), int(round(win_s * sr))
    n = 1 + len(y) // hop
    pad = np.concatenate([np.zeros(win // 2), y.astype(np.float64), np.zeros(win)])
    cs = np.concatenate([[0.0], np.cumsum(pad ** 2)])
    idx = np.arange(n) * hop
    return np.sqrt((cs[idx + win] - cs[idx]) / win)


def _runs(mask):
    """[(start, end)) index runs where mask is True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _phrases(rms, min_gap_s=0.25, bridge_s=0.12, rel=0.06):
    """Sounding spans of the clip as frame runs. Dips shorter than bridge_s (stop closures) are
    part of a span; silences of min_gap_s or more separate two phrases (the renderer's pāda gap)."""
    act = rms > max(rel * float(rms.max()), 1e-4)
    for a, b in _runs(~act):
        if a > 0 and b < len(act) and (b - a) * FRAME_S < bridge_s:
            act[a:b] = True
    spans = _runs(act)
    merged = []
    for a, b in spans:
        if merged and (a - merged[-1][1]) * FRAME_S < min_gap_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if (b - a) * FRAME_S >= 0.05]


def _snap(bounds, rms, frac=0.35, max_s=0.06):
    """Move each interior boundary to the nearest energy minimum (the consonant between two
    vowels), no further than max_s or frac of the shorter neighbouring akṣara."""
    out = list(bounds)
    for i in range(1, len(out) - 1):
        lim = int(min(max_s / FRAME_S, frac * (out[i] - out[i - 1]), frac * (bounds[i + 1] - bounds[i])))
        if lim < 1:
            continue
        lo, hi = max(out[i] - lim, out[i - 1] + 1), min(out[i] + lim, len(rms) - 1)
        if hi > lo:
            out[i] = lo + int(np.argmin(rms[lo:hi + 1]))
    return out


def place_aksharas(y, sr, aks, snap=True):
    """Fill t0/t1 (seconds) for each akṣara. Durations are proportional to laghu/guru weight
    inside the sounding spans of the clip; when the number of spans equals the number of pādas,
    each pāda is confined to its own span. Returns the akṣaras (mutated)."""
    rms = _frame_rms(y, sr)
    spans = _phrases(rms)
    if not spans:
        raise ValueError("no audible signal to place the akṣaras on")
    padas = sorted({a.pada for a in aks})
    groups = [[a for a in aks if a.pada == p] for p in padas] if len(spans) == len(padas) else None
    if groups is None:                       # pool: treat all sounding frames as one timeline
        groups, frames = [aks], [np.concatenate([np.arange(a, b) for a, b in spans])]
    else:
        frames = [np.arange(a, b) for a, b in spans]
    for g, fr in zip(groups, frames):
        w = np.array([a.weight for a in g], dtype=np.float64)
        cut = np.concatenate([[0.0], np.cumsum(w) / w.sum()]) * (len(fr) - 1)
        b = [int(fr[int(round(c))]) for c in cut]
        b[-1] = int(fr[-1]) + 1
        if snap:
            b = _snap(b, rms)
        for a, f0, f1 in zip(g, b[:-1], b[1:]):
            a.t0, a.t1 = f0 * FRAME_S, max(f1, f0 + 1) * FRAME_S
    return aks


# ── pitch ───────────────────────────────────────────────────────────────────────────────
def _world():
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pyworld
        return pyworld
    except ImportError as e:
        raise ImportError("svara re-pitching needs pyworld:  pip install pyworld") from e


def analyse_f0(y, sr, fmin=65.0, fmax=500.0):
    """(f0 Hz per 5 ms frame, frame times); 0 where unvoiced."""
    pw = _world()
    x = np.ascontiguousarray(y, dtype=np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=fmin, f0_ceil=fmax, frame_period=FRAME_S * 1000)
    return pw.stonemask(x, f0, t, sr), t


def _akshara_median(f0, a):
    seg = f0[int(round(a.t0 / FRAME_S)):int(round(a.t1 / FRAME_S))]
    seg = seg[seg > 0]
    return float(np.median(seg)) if len(seg) >= 3 else None


def _smooth(x, n):
    if n < 3:
        return x
    k = np.hanning(n | 1)
    k /= k.sum()
    return np.convolve(np.pad(x, (len(k) // 2,) * 2, mode="edge"), k, mode="valid")


def repitch(y, sr, aks, sa_hz=None, strength=1.0, flatten=0.5, glide_ms=60.0, max_shift=7.0,
            snap=True, placed=False, verify=False):
    """Shift each akṣara of a rendered clip onto its svara target.

    y, sr      mono float audio (the renderer's output)
    aks        from parse_svara / with_sargam (set placed=True if t0/t1 are already filled, e.g.
               from a forced aligner)
    sa_hz      the tonic. None = the clip's own median pitch, so an all-udātta verse is unchanged
    strength   0..1, how far to move from the rendered pitch towards the target
    flatten    0..1, how much of the pitch movement inside an akṣara to remove (0 keeps the
               render's own inflection riding on the new note, 1 gives a dead-level note)
    glide_ms   length of the pitch glide across an akṣara boundary
    max_shift  shifts beyond this many semitones are clamped (large shifts sound processed)

    Returns (audio float32 of the same length, report dict)."""
    pw = _world()
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("mono audio expected")
    if not placed:
        place_aksharas(y, sr, aks, snap=snap)
    f0, t = analyse_f0(y, sr)
    voiced = f0 > 0
    if not voiced.any():
        raise ValueError("no pitch found in the clip")
    sa = float(sa_hz) if sa_hz else float(np.median(f0[voiced]))
    st = np.where(voiced, 12 * np.log2(np.where(voiced, f0, sa) / sa), 0.0)

    n = len(f0)
    shift = np.zeros(n)
    centre = np.zeros(n)                     # per-frame akṣara median, for flatten
    known = np.zeros(n, dtype=bool)
    clamped = 0
    for a in aks:
        i0, i1 = int(round(a.t0 / FRAME_S)), min(int(round(a.t1 / FRAME_S)), n)
        med = _akshara_median(f0, a)
        a.measured_st = None if med is None else 12 * math.log2(med / sa)
        if a.target is None or a.measured_st is None or i1 <= i0:
            continue
        tgt = np.linspace(a.target[0], a.target[1], i1 - i0) if a.target[0] != a.target[1] \
            else np.full(i1 - i0, a.target[0])
        if a.target[0] != a.target[1]:       # a glide replaces the akṣara's own contour
            s = tgt - st[i0:i1]
            s[~voiced[i0:i1]] = tgt[~voiced[i0:i1]] - a.measured_st
            centre[i0:i1] = st[i0:i1]
        else:
            s = tgt - a.measured_st
            centre[i0:i1] = a.measured_st
        s = strength * s
        if np.abs(s).max() > max_shift:
            clamped += 1
            s = np.clip(s, -max_shift, max_shift)
        shift[i0:i1] = s
        known[i0:i1] = True
    if known.any():                          # carry shifts through gaps so glides start from the note
        idx = np.flatnonzero(known)
        shift = np.where(known, shift, np.interp(np.arange(n), idx, shift[idx]))
        hold = np.zeros(n, dtype=bool)       # ...but only across pauses, not across "_" akṣaras
        for a in aks:
            if a.target is None:
                hold[int(round(a.t0 / FRAME_S)):int(round(a.t1 / FRAME_S))] = True
        shift[hold] = 0.0
    shift = _smooth(shift, int(round(glide_ms / 1000 / FRAME_S)))
    new_st = np.where(known, centre + (st - centre) * (1 - flatten * strength), st) + shift
    f0_new = np.where(voiced, sa * 2 ** (new_st / 12), 0.0)

    report = dict(sa_hz=round(sa, 2), clamped=clamped, max_shift_st=round(float(np.abs(shift).max()), 2),
                  aksharas=aks)
    if float(np.abs(shift).max()) < 0.05 and flatten * strength == 0:
        out = y.copy()                       # nothing to do: return the render bit-for-bit
    else:
        sp = pw.cheaptrick(y, f0, t, sr)
        ap = pw.d4c(y, f0, t, sr)
        out = pw.synthesize(np.ascontiguousarray(f0_new), sp, ap, sr, frame_period=FRAME_S * 1000)
        out = out[:len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))
        pk, pk0 = float(np.abs(out).max()), float(np.abs(y).max())
        if pk > pk0 > 0:
            out *= pk0 / pk
    if verify:
        f1, _ = analyse_f0(out, sr)
        for a in aks:
            m = _akshara_median(f1, a)
            a.result_st = None if m is None else 12 * math.log2(m / sa)
    return out.astype(np.float32), report


# ── note-based re-pitching (pitch-correction style) ─────────────────────────────────────
def _vowel_band_db(y, sr, lo_hz=300.0, hi_hz=2500.0, win_s=0.025):
    """Energy in the vowel band per FRAME_S frame, in dB. Consonants (closures, fricatives,
    nasals) dip here more sharply than in broadband RMS, so it marks akṣara joins better."""
    hop, win = int(round(FRAME_S * sr)), int(round(win_s * sr))
    n = 1 + len(y) // hop
    x = np.concatenate([np.zeros(win // 2), np.asarray(y, dtype=np.float64), np.zeros(win)])
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(win), axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1.0 / sr)
    band = spec[:, (f >= lo_hz) & (f <= hi_hz)].sum(1)
    return _smooth(10 * np.log10(band + 1e-10), 5)


def refine_boundaries(y, sr, aks, search_s=0.08, penalty_db=4.0, min_s=0.04):
    """Move each join between two touching akṣaras to the deepest vowel-band energy dip within
    search_s, with a penalty of penalty_db per search_s of movement. Keeps order and a minimum
    akṣara length. Joins across a pause are left alone. Mutates and returns aks."""
    e = _vowel_band_db(y, sr)
    w, m = int(round(search_s / FRAME_S)), int(round(min_s / FRAME_S))
    for i in range(1, len(aks)):
        a, b = aks[i - 1], aks[i]
        if abs(a.t1 - b.t0) > 1e-6:
            continue
        c = int(round(b.t0 / FRAME_S))
        lo = max(c - w, int(round(a.t0 / FRAME_S)) + m)
        hi = min(c + w, int(round(b.t1 / FRAME_S)) - m, len(e) - 1)
        if hi <= lo:
            continue
        k = np.arange(lo, hi + 1)
        best = int(k[np.argmin(e[k] + penalty_db * np.abs(k - c) / w)])
        a.t1 = b.t0 = best * FRAME_S
    return aks


def fix_octaves(f0, win_s=0.15, jump_st=6.0):
    """Fold octave (and sub-harmonic) errors of the pitch tracker back onto the local pitch.
    A voiced frame more than jump_st from the running median of its neighbourhood is moved by
    whole octaves towards it. Unvoiced frames (0) are left alone. Returns a new array."""
    f0 = np.asarray(f0, dtype=np.float64).copy()
    v = f0 > 0
    if v.sum() < 3:
        return f0
    st = np.full(len(f0), np.nan)
    st[v] = 12 * np.log2(f0[v])
    idx = np.flatnonzero(v)
    filled = np.interp(np.arange(len(f0)), idx, st[idx])
    w = max(int(round(win_s / FRAME_S)) | 1, 3)
    pad = np.pad(filled, w // 2, mode="edge")
    ref = np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)
    d = st - ref
    bad = v & (np.abs(d) > jump_st)
    f0[bad] = f0[bad] * 2.0 ** (-np.round(d[bad] / 12))
    return f0


def _masked_lowpass(x, mask, n):
    """Hann low-pass of x over frames where mask is True (others do not leak in)."""
    k = np.hanning(n | 1)
    num = np.convolve(np.where(mask, x, 0.0), k, mode="same")
    den = np.convolve(mask.astype(np.float64), k, mode="same")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def repitch_notes(y, sr, aks, sa_hz=None, transition_ms=90.0, keep_drift=0.3, keep_detail=0.7,
                  detail_clip=0.4, drift_ms=120.0, overshoot=0.0, max_shift=7.0, refine=True,
                  snap=True, placed=False, verify=False, min_rms=0.12):
    """Note-based re-pitching, after the way vocal pitch correctors treat a sung line.

    Each akṣara becomes a note on its svara target. The render's own pitch is split into a slow
    part (drift: the speech-like rise and fall inside a syllable) and a fast part (detail: the
    small natural fluctuation that keeps a voice alive); drift is removed and some detail is put
    back on the note (pitch-drift / pitch-modulation in Melodyne, "humanize" in Auto-Tune).

    transition_ms  length of the S-curve between two notes ("retune speed"), centred on the
                   akṣara join so the new note is reached by the vowel, with no lag
    keep_drift     0..1 of the slow in-syllable movement to keep (0 = level notes)
    keep_detail    0..1 of the fast fluctuation to keep; detail_clip caps it in semitones
    drift_ms       the split between drift and detail (a Hann low-pass of this length)
    overshoot      fraction of each note change to overshoot by and settle back (Saitou et al.
                   singing F0 model). 0 = off; whether Vedic recitation has it is for a
                   reference recording to show
    refine         move joins onto the consonant (vowel-band energy dip) before shifting

    Same return value as repitch()."""
    pw = _world()
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("mono audio expected")
    if not placed:
        place_aksharas(y, sr, aks, snap=snap)
        if refine:
            refine_boundaries(y, sr, aks)
    f0, t = analyse_f0(y, sr)
    voiced = f0 > 0
    if not voiced.any():
        raise ValueError("no pitch found in the clip")
    f0 = fix_octaves(f0)                     # before the spectral analysis too, not only the target
    sa = float(sa_hz) if sa_hz else float(np.median(f0[voiced]))
    st = np.where(voiced, 12 * np.log2(np.where(voiced, f0, sa) / sa), 0.0)
    n = len(f0)

    tgt = np.full(n, np.nan)                 # the note line, per frame
    free = np.zeros(n, dtype=bool)           # "_" akṣaras: leave as rendered
    owner = np.full(n, -1)
    joins = []
    for j, a in enumerate(aks):
        i0, i1 = int(round(a.t0 / FRAME_S)), min(int(round(a.t1 / FRAME_S)), n)
        if i1 <= i0:
            continue
        owner[i0:i1] = j
        med = _akshara_median(f0, a)
        a.measured_st = None if med is None else 12 * math.log2(med / sa)
        if a.target is None:
            free[i0:i1] = True
            continue
        tgt[i0:i1] = np.linspace(a.target[0], a.target[1], i1 - i0)
        joins.append(i0)
    known = ~np.isnan(tgt)
    if not known.any():
        return y.astype(np.float32), dict(sa_hz=round(sa, 2), clamped=0, max_shift_st=0.0, aksharas=aks)
    idx = np.flatnonzero(known)
    line = np.interp(np.arange(n), idx, tgt[idx])          # hold across pauses
    line_s = _smooth(line, int(round(transition_ms / 1000 / FRAME_S)))   # centred S-curves

    if overshoot > 0:                       # a damped hump past the new note, after the change
        L = int(round(0.08 / FRAME_S))
        hump = np.sin(np.pi * np.arange(L) / L) * np.exp(-np.arange(L) / (0.4 * L))
        start_off = int(round(transition_ms / 2000 / FRAME_S))
        for i0 in joins:
            if i0 < 2 or np.isnan(tgt[i0]) or np.isnan(tgt[i0 - 1]):
                continue
            d = tgt[i0] - tgt[i0 - 1]
            s = i0 + start_off
            e = min(s + L, n)
            if s < n:
                line_s[s:e] += overshoot * d * hump[:e - s]

    # Only frames whose pitch reading can be trusted are put on the note: loud enough, and the
    # second tracker (DIO) agrees. Harvest calls almost every frame voiced, so quiet consonants
    # and decays carry wild readings; forcing those onto the note buzzes the consonants. They
    # take the shift of their reliable neighbours instead (pitch correctors' tracking threshold).
    x = np.ascontiguousarray(y)
    f0d, td = pw.dio(x, sr, f0_floor=65.0, f0_ceil=500.0, frame_period=FRAME_S * 1000)
    f0d = pw.stonemask(x, f0d, td, sr)[:n]
    f0d = np.pad(f0d, (0, n - len(f0d)))
    rms = _frame_rms(y, sr)[:n]
    rms = np.pad(rms, (0, n - len(rms))) / max(float(rms.max()), 1e-9)
    agree = (f0d > 0) & (np.abs(12 * np.log2(np.where(f0d > 0, f0d, 1.0) / np.where(voiced, f0, 1.0))) < 1.0)
    reliable = voiced & ~free & agree & (rms > min_rms)
    if reliable.sum() < 3:
        reliable = voiced & ~free

    slow = _masked_lowpass(st, reliable, int(round(drift_ms / 1000 / FRAME_S)))
    detail = np.clip(np.where(reliable, st - slow, 0.0), -detail_clip, detail_clip)
    near_join = np.zeros(n)                 # the render's own syllable-to-syllable moves are not detail
    half = max(int(round(transition_ms / 2000 / FRAME_S)), 1)
    for i0 in joins:
        near_join[max(i0 - half, 0):i0 + half] = 1.0
    detail *= 1.0 - _smooth(near_join, 2 * half + 1)
    drift = np.zeros(n)
    for j, a in enumerate(aks):
        sel = (owner == j) & reliable
        if a.target is not None and sel.sum() >= 3:
            drift[sel] = slow[sel] - np.median(slow[sel])

    want = line_s + keep_drift * drift + keep_detail * detail
    anchor = reliable | (free & voiced)
    anchor_shift = np.where(free, 0.0, want - st)
    ai = np.flatnonzero(anchor)
    shift = np.interp(np.arange(n), ai, anchor_shift[ai])  # unreliable frames follow their neighbours
    clamped = 0
    for j, a in enumerate(aks):
        sel = (owner == j) & reliable
        if sel.any() and np.abs(shift[sel]).max() > max_shift:
            clamped += 1
    shift = np.clip(shift, -max_shift, max_shift)
    new_st = st + shift
    f0_new = np.where(voiced, sa * 2 ** (new_st / 12), 0.0)

    report = dict(sa_hz=round(sa, 2), clamped=clamped,
                  max_shift_st=round(float(np.abs(shift[voiced]).max()), 2), aksharas=aks)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    out = pw.synthesize(np.ascontiguousarray(f0_new), sp, ap, sr, frame_period=FRAME_S * 1000)
    out = out[:len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))
    pk, pk0 = float(np.abs(out).max()), float(np.abs(y).max())
    if pk > pk0 > 0:
        out *= pk0 / pk
    if verify:
        f1, _ = analyse_f0(out, sr)
        for a in aks:
            m = _akshara_median(f1, a)
            a.result_st = None if m is None else 12 * math.log2(m / sa)
    return out.astype(np.float32), report


def render_with_svara(renderer, text, meter, notes=None, levels=None, sa_hz=None, repitch_kw=None, **render_kw):
    """Render a notated verse with either backend's Renderer and re-pitch it.

    text is Vedic-accented, or plain with notes= a sargam string. Extra keyword arguments go to
    renderer.render_one (seed, no_sandhi, speed, sps). Returns (sr, audio, report)."""
    clean, aks = with_sargam(text, notes) if notes else parse_svara(text, levels)
    sr, audio = renderer.render_one(clean, meter, **render_kw)
    out, report = repitch(np.asarray(audio, dtype=np.float64), sr, aks, sa_hz=sa_hz, **(repitch_kw or {}))
    return sr, out, report


def format_report(report):
    rows = ["akṣara      svara            t0     t1   before  target   after"]
    for a in report["aksharas"]:
        f = lambda v: "   –  " if v is None else f"{v:+6.2f}"
        tg = "   –  " if a.target is None else (f"{a.target[0]:+.1f}" if a.target[0] == a.target[1]
                                                else f"{a.target[0]:+.0f}>{a.target[1]:+.0f}")
        rows.append(f"{a.text:<10}  {a.svara:<14} {a.t0:6.2f} {a.t1:6.2f}  {f(a.measured_st)}  {tg:>6}  {f(a.result_st)}")
    rows.append(f"Sa = {report['sa_hz']} Hz · largest shift {report['max_shift_st']} st · clamped akṣaras {report['clamped']}")
    return "\n".join(rows)


def main(argv=None):
    import argparse
    import soundfile as sf
    ap = argparse.ArgumentParser(description="Re-pitch a rendered chant to a notated svara.")
    ap.add_argument("--wav", required=True, help="the render (mono wav) of exactly this text")
    ap.add_argument("--text", required=True, help="the verse: Vedic-accented, or plain with --notes")
    ap.add_argument("--notes", help="sargam, one token per akṣara, e.g. \"S R G m\"")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sa", type=float, default=None, help="tonic in Hz (default: the clip's median pitch)")
    ap.add_argument("--anudatta", type=float, default=DEFAULT_LEVELS["anudatta"], help="semitones from Sa")
    ap.add_argument("--svarita", type=float, default=DEFAULT_LEVELS["svarita"], help="semitones from Sa")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--flatten", type=float, default=0.5)
    ap.add_argument("--glide_ms", type=float, default=60.0)
    ap.add_argument("--max_shift", type=float, default=7.0)
    ap.add_argument("--no_snap", action="store_true", help="keep the purely proportional akṣara boundaries")
    ap.add_argument("--mode", choices=["shift", "notes"], default="shift",
                    help="shift: the original per-akṣara shift; notes: note-based (see repitch_notes)")
    ap.add_argument("--transition_ms", type=float, default=90.0, help="notes: S-curve length between notes")
    ap.add_argument("--keep_drift", type=float, default=0.3, help="notes: 0..1 of the slow in-syllable movement kept")
    ap.add_argument("--keep_detail", type=float, default=0.7, help="notes: 0..1 of the fast fluctuation kept")
    ap.add_argument("--overshoot", type=float, default=0.0, help="notes: fraction of each note change to overshoot")
    ap.add_argument("--no_refine", action="store_true", help="notes: do not move joins onto consonant dips")
    a = ap.parse_args(argv)
    y, sr = sf.read(a.wav)
    if y.ndim > 1:
        y = y.mean(1)
    _, aks = with_sargam(a.text, a.notes) if a.notes else \
        parse_svara(a.text, dict(anudatta=a.anudatta, svarita=a.svarita))
    if a.mode == "notes":
        out, rep = repitch_notes(y, sr, aks, sa_hz=a.sa, transition_ms=a.transition_ms, keep_drift=a.keep_drift,
                                 keep_detail=a.keep_detail, overshoot=a.overshoot, max_shift=a.max_shift,
                                 refine=not a.no_refine, snap=not a.no_snap, verify=True)
    else:
        out, rep = repitch(y, sr, aks, sa_hz=a.sa, strength=a.strength, flatten=a.flatten, glide_ms=a.glide_ms,
                           max_shift=a.max_shift, snap=not a.no_snap, verify=True)
    sf.write(a.out, out, sr)
    print(format_report(rep))
    print("->", a.out)


if __name__ == "__main__":
    main()
