"""Text-side helpers of the Vāgdhenu render pipeline (no torch): akṣara counting, repeat
depth, the Kannada-script respelling fixes (daṇḍa-final visarga/anusvāra, satva, jihvāmūlīya
before kṣa, hna metathesis, vocalic l), the post-render gate, pāda splitting and meter detection.

These were the module-level helpers of render_core.py (copied verbatim from render.py); they
live here so the MLX backend (vagdhenu_mlx) can share them without importing torch.
render_core re-exports them, so existing imports keep working.
"""
import os, sys, re, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_text as PT  # noqa: E402

SR = 24000
# Unknown/unmatched vṛtta -> render against this meter's reference rather than erroring. An
# unrecognized verse is almost always a real metered vṛtta we failed to classify, so a flowing
# 14-syllable triṣṭubh-class reference generalizes better than crashing (or the flat gadya prose
# template). Resolves via the wav-stem alias in the bank LUT.
FALLBACK_METER = "vasantatilaka"

# ── helpers (verbatim from render.py) ───────────────────────────────────────────────
def n_aksharas(s):
    n = 0; L = len(s)
    for i, c in enumerate(s):
        o = ord(c)
        indep = (0x0905 <= o <= 0x0914) or (0x0C85 <= o <= 0x0C94)
        cons  = (0x0915 <= o <= 0x0939) or (0x0C95 <= o <= 0x0CB9)
        if indep:
            n += 1
        elif cons:
            nxt = s[i+1] if i+1 < L else ""
            if nxt not in ("्", "್"):
                n += 1
    return n

def _aksharas(s):
    out=[]; cur=""
    for i,c in enumerate(s):
        o=ord(c); base=(0x0C85<=o<=0x0C94) or (0x0905<=o<=0x0914) or (0x0C95<=o<=0x0CB9) or (0x0915<=o<=0x0939)
        prev=s[i-1] if i>0 else ""
        if base and prev not in ("್","्"):
            if cur: out.append(cur)
            cur=c
        else: cur+=c
    if cur: out.append(cur)
    return out

def _rep_depths(aks):
    n=len(aks); mono=1; i=0
    while i<n:
        j=i+1
        while j<n and aks[j]==aks[i]: j+=1
        mono=max(mono,j-i); i=j if j>i+1 else i+1
    di=1; i=0
    while i+1<n:
        if aks[i]!=aks[i+1]:
            cnt=1; j=i+2
            while j+1<n and aks[j]==aks[i] and aks[j+1]==aks[i+1]: cnt+=1; j+=2
            di=max(di,cnt); i=j if cnt>1 else i+1
        else: i+=1
    return mono, di

_VMATRA = set("ಾಿೀುೂೃೄೆೇೈೊೋೌ")
_VECHO_SHORT = {"ಿ": "ಹಿ", "ು": "ಹು", "ೃ": "ಹೃ"}
_VLONG = set("ಾೀೂೄೆೇೈೊೋೌ")
def _danda_fix(s):
    s = s.rstrip()
    if not s: return s
    if s.endswith("ಃ"):
        core = s[:-1]; pv = core[-1] if core else ""
        if pv in _VECHO_SHORT:      s = core + _VECHO_SHORT[pv]
        elif pv in _VLONG:          pass
        else:                        s = core + "ಹ"
    elif s.endswith("ಂ"):
        s = s[:-1] + "ಮ್"
    return s

_AN_KA=set("ಕಖಗಘಙ"); _AN_CA=set("ಚಛಜಝಞ"); _AN_TTA=set("ಟಠಡಢಣ"); _AN_TA=set("ತಥದಧನ")
def _anusvara_m(s):
    res=[]; n=len(s)
    for i,c in enumerate(s):
        if c=="ಂ":
            j=i+1
            while j<n and s[j]==" ": j+=1
            nxt=s[j] if j<n else ""
            if   not nxt:        res.append("ಂ")
            elif nxt in _AN_KA:  res.append("ಙ್")
            elif nxt in _AN_CA:  res.append("ಞ್")
            elif nxt in _AN_TTA: res.append("ಣ್")
            elif nxt in _AN_TA:  res.append("ನ್")
            else:                res.append("ಮ್")
        else: res.append(c)
    return "".join(res)

_SATVA = {"ಚ": "ಶ್", "ಛ": "ಶ್", "ಟ": "ಷ್", "ಠ": "ಷ್", "ತ": "ಸ್", "ಥ": "ಸ್"}
def _satva(s):
    out = []; n = len(s); i = 0
    while i < n:
        c = s[i]
        if c == "ಃ":
            j = i + 1
            while j < n and s[j] == " ": j += 1
            nxt = s[j] if j < n else ""
            if nxt in _SATVA:
                out.append(_SATVA[nxt]); i = j; continue
        out.append(c); i += 1
    return "".join(out)

_KSHA = "ಕ್ಷ"
def _visarga_ksha(s):
    """Visarga before क्ष (ಕ್ಷ) → jihvāmūlīya vowel-echo. F5 swallows the visarga before the heavy
    kṣa conjunct, so respell it as the ह-echo of the preceding vowel — same map as _danda_fix, but
    mid-clip and ONLY before ಕ್ಷ (e.g. आहुः क्षेत्रं → आहुहु क्षेत्रं, "āhuhu kṣetraṃ").
    Short i/u/ṛ → hi/hu/hṛ · long vowel → leave the visarga · bare 'a' → ha."""
    out = []; n = len(s); i = 0
    while i < n:
        c = s[i]
        if c == "ಃ":
            j = i + 1
            while j < n and s[j] == " ": j += 1
            if s[j:j + 3] == _KSHA:
                pv = out[-1] if out else ""
                if pv in _VECHO_SHORT:   out.append(_VECHO_SHORT[pv]); i += 1; continue
                elif pv in _VLONG:       out.append("ಃ");             i += 1; continue
                else:                     out.append("ಹ");             i += 1; continue
        out.append(c); i += 1
    return "".join(out)

def _hna_metathesis(s):
    return s.replace("ಹ್ಣ", "ಣ್ಹ").replace("ಹ್ನ", "ನ್ಹ")

def _vocalic_l(s):
    return s.replace("ೢ", "್ಲೃ").replace("ೣ", "್ಲೄ").replace("ಌ", "ಲೃ").replace("ೡ", "ಲೄ")

# The onset gate below is the one #21 proposes for render.py, applied here so the MLX backend and
# render_core (the demo) get it too. Soft onsets: vowels, nasals, semivowels, sibilants/h, voiced
# and aspirated stops (low-energy or slow attack); plain voiceless stops (k c ṭ t p) start with a
# sharp burst. SLP1 first character of the pāda.
SOFT_FIRST = set("aAiIuUfFxXeEoO" "NYRnmM" "yrlv" "Szsh" "KGCJWQTDPB" "gjqdb")
GATE_LEAD, GATE_LEAD_SOFT = 0.07, 0.08   # lead kept before the detected onset (was 0.03)

def _onset(au, soft=False):
    """Sample index of the speech onset, with thresholds relative to this segment's own level: onset = first run
    of >= 3 of 4 10 ms windows (5 ms hop) above p95 - 30 dB; walk back while above max(noise floor + 6 dB,
    p95 - 50 dB) (soft: floor + 4 dB, p95 - 55 dB), stepping over dips of up to 2 windows (soft: 4) so a stop
    closure inside the first syllable does not end the walk."""
    win, hop = int(0.010*SR), int(0.005*SR)
    if len(au) < win + 4*hop: return 0
    fr = np.lib.stride_tricks.sliding_window_view(np.asarray(au, dtype=np.float64), win)[::hop]
    db = 20*np.log10(np.sqrt((fr**2).mean(1)) + 1e-9); n = len(db)
    p95 = float(np.percentile(db, 95)); floor = float(np.percentile(db, 5)); on_thr = p95 - 30.0
    walk = min(max(floor + (4.0 if soft else 6.0), p95 - (55.0 if soft else 50.0)), on_thr - 6.0)
    above = db > on_thr
    s = next((i for i in range(n-3) if above[i] and above[i:i+4].sum() >= 3), int(np.argmax(db)))
    dip = 4 if soft else 2
    while s > 0:
        if db[s-1] > walk: s -= 1; continue
        k = next((k for k in range(2, dip+2) if s-k >= 0 and db[s-k] > walk), None)
        if k is None: break
        s -= k
    return s*hop

def gate(au, fin=0.008, fout=0.040, lead=None, keep=0.06, fade=True, fric=False, halant=False, soft=None):
    """Trim F5 padding-silence/edge-artifacts to tight speech bounds (+ click-fades). Onset: relative to the
    segment's level (see _onset), with a 70 ms lead (80 ms for soft onsets) and a short raised-cosine fade-in that
    ends before the onset. soft=True (or fric=True, kept for callers) marks a pāda that starts soft (SOFT_FIRST).
    halant=True (clip ENDS in a pure consonant त्/क्/प्): the final unvoiced stop is a weak burst after a closure,
    so the standard 0.035 offset detector cuts it -> low trailing floor + more keep + short fade-out. The offset
    rule is unchanged."""
    soft = bool(fric) if soft is None else (soft or bool(fric))
    if lead is None: lead = GATE_LEAD_SOFT if soft else GATE_LEAD
    win = int(0.02*SR); r = [float(np.sqrt((au[i:i+win]**2).mean())) for i in range(0, len(au)-win, win)]; n = len(r)
    if n == 0: return au
    s = _onset(au, soft=soft)
    ve_thr = 0.012 if halant else 0.035            # halant: catch the weak final stop burst after the closure
    ve = max((i for i in range(n) if r[i] > ve_thr), default=s//win)
    keep_s = 0.12 if halant else keep
    start = max(0, s - int(lead*SR))
    end = min(len(au), max(ve*win + int(keep_s*SR), s + win)); out = np.array(au[start:end], dtype=np.float32)
    if fade:
        fi = min(int(fin*SR), s - start); fo = int((0.018 if halant else fout)*SR)   # fade-in ends before the onset
        if fi > 1 and len(out) > fi: out[:fi] *= (0.5 - 0.5*np.cos(np.linspace(0, np.pi, fi))).astype(np.float32)
        if fo and len(out) > fo: out[-fo:] *= (np.cos(np.linspace(0, np.pi, fo))*0.5 + 0.5).astype(np.float32)
    return out

def soft_onset(pada):
    """True when the pāda starts with a soft phoneme (SOFT_FIRST), from its SLP1 form."""
    t = (PT.align_slp1(pada) or "").lstrip(" '|.")
    return bool(t) and t[0] in SOFT_FIRST

_VIRAMA = "्್"
def _ends_halant(txt):
    t = txt.rstrip(" ।॥|.,;:!?‌‍")
    return len(t) > 0 and t[-1] in _VIRAMA

_DANDAS = "।॥|"
def split_padas(text):
    """Split a free-text shloka into hemistich/pada pieces: newlines first, then dandas. Empty drop."""
    pieces = []
    for line in text.replace("॥", "।").replace("|", "।").splitlines():
        for seg in line.split("।"):
            seg = seg.strip()
            if seg: pieces.append(seg)
    return pieces or ([text.strip()] if text.strip() else [])


def detect_meter_key(text):
    """Best-effort chandas (meter) detection from raw text in ANY Indic script, so a non-technical
    user need not name the meter. Returns the detected meter name (e.g. 'anushtubh', 'vasantatilaka')
    which the bank LUT resolves via its wav-stem aliases; 'anushtubh_half' is normalized to
    'anushtubh'. Returns "" when the verse is partial/unrecognized — the caller then picks the
    graceful FALLBACK_METER itself and can tell the user it was a guess. Pure text — no GPU. Needs a
    COMPLETE verse (4 pādas, or 32 syllables for anuṣṭubh) for a confident vṛtta match."""
    try:
        from indic_transliteration import sanscript
        from tts_syllabify import syllabify
        from tts_weight import tag_weights
        from tts_meter import detect_meter
    except Exception:
        return ""
    try:
        d = PT.to_deva(text).replace("॥", "|").replace("।", "|").replace("\n", " | ")
        d = "".join(c for c in d if not (c.isdigit() or ("०" <= c <= "९")) and c not in "\"'“”‘’()")
        slp = re.sub(r"\s+", " ", sanscript.transliterate(d, sanscript.DEVANAGARI, sanscript.SLP1)).strip()
        syls = syllabify(slp)
        tag_weights(syls)
        name = detect_meter(syls).get("name", "unknown")
    except Exception:
        return ""
    if name in ("anushtubh_half", "anushtubh"):
        return "anushtubh"
    if name in ("unknown", None, ""):
        return ""
    return name


